"""BMTT chatbot API.

POST /api/chat   {"messages": [{"role": "user"|"assistant", "content": "..."}]}  ->  text/event-stream
GET  /health     mode, model, data stats

SSE events (one JSON object per `data:` line):
  {"type":"status","text":...}  {"type":"tool","name":...,"summary":...}  {"type":"text","text":...}
  {"type":"error","text":...}   {"type":"done","ms":...,"first_text_ms":...,"model":...,"usage":{...}}
"""
import hmac
import json
import logging
import os
import time
from collections import Counter
from contextlib import asynccontextmanager
from typing import Literal

import anthropic
import httpx2
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from google.genai import errors as gemini_errors
from pydantic import BaseModel, Field

from .data import meta, row_counts, text_words
from .demo import demo_chat
from .llm import MODEL, claude_chat
from .llm_gemini import GEMINI_MODEL, gemini_chat
from .tense import PlainPast
from . import complaints
from .privacy import LeakError, Restorer, load_name_list, mask_messages, restore
from .prompts import system_prompt

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("bmtt-chatbot")

_auto = "claude" if (os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN")) else "demo"
MODE = os.getenv("LLM_MODE", "auto")
MODE = _auto if MODE == "auto" else MODE
CHATS = {"claude": claude_chat, "gemini": gemini_chat, "demo": demo_chat}
if MODE not in CHATS:
    raise RuntimeError(f"LLM_MODE={MODE!r} is unknown, use one of {list(CHATS)}")
ACTIVE_MODEL = {"claude": MODEL, "gemini": GEMINI_MODEL}.get(MODE)

# Personal data is masked on this server before any text reaches the LLM, and the answer is restored on the way
# back. MASK_PII=0 turns it off (local debugging only). NAMES_PATH: optional given-name list, one per line,
# kept on the server only (never commit it).
MASK_PII = os.getenv("MASK_PII", "1") != "0"
GIVEN_NAMES = load_name_list(os.getenv("NAMES_PATH"))

@asynccontextmanager
async def lifespan(_app):
    m = meta()                                     # fails fast if data/bmtt.duckdb is missing
    system_prompt()                                # build once: identical bytes keep the prompt cache warm
    keep = text_words() if MASK_PII else ()
    log.info("db=%s source=%s rows=%s mode=%s model=%s mask_pii=%s keep_words=%s given_names=%s", m["path"],
             m["source_file"], row_counts(), MODE, ACTIVE_MODEL or "-", MASK_PII, len(keep),
             len(GIVEN_NAMES))
    yield


app = FastAPI(title="BMTT Chatbot API", version="0.1.0", lifespan=lifespan)
origins = [o for o in os.getenv("CORS_ORIGINS", "").split(",") if o]
if origins:  # only needed when the browser calls the API directly; the Next.js proxy needs none
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["*"], allow_headers=["*"])


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


# Shared secret between the web proxy and this API. Set API_SECRET on both sides; the browser never sees it.
# Unset = open (local development only).
API_SECRET = os.getenv("API_SECRET", "")


def require_secret(x_api_secret: str = Header(default="")):
    if API_SECRET and not hmac.compare_digest(x_api_secret.encode(), API_SECRET.encode()):
        raise HTTPException(status_code=401, detail="unauthorized")


class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1, max_length=40)


@app.get("/health")
def health():
    m = meta()
    return {"status": "ok", "mode": MODE, "model": ACTIVE_MODEL,
            "current_year": m["current_year"], "rows": row_counts(),
            **complaints.welcome(m["profile"])}


BLOCKED_TEXT = ("Таны мессежид хувийн мэдээлэл (нэр, утас, регистр г.м.) үлдсэн тул илгээсэнгүй. "
                "Хувийн мэдээллийг хасаад дахин асууна уу.")


def sse(obj) -> str:
    return f"data: {json.dumps(obj, ensure_ascii=False, default=str)}\n\n"


@app.post("/api/chat", dependencies=[Depends(require_secret)])
async def chat(req: ChatRequest, x_user: str = Header(default="")):
    history = [m.model_dump() for m in req.messages]
    full_text = complaints.can_read_text(x_user)       # X-User comes from the web proxy (behind API_SECRET)
    if history[-1]["role"] != "user":
        history.append({"role": "user", "content": "..."})

    q_len = len(history[-1]["content"])
    masked_counts: dict = {}
    if MASK_PII:
        try:
            history, masker = mask_messages(history, GIVEN_NAMES, text_words())
        except LeakError as e:
            log.warning("chat blocked: personal data left after masking kinds=%s q_len=%s", e.kinds, q_len)
            return StreamingResponse(iter([sse({"type": "error", "text": BLOCKED_TEXT}), sse({"type": "done"})]),
                                     media_type="text/event-stream", headers={"Cache-Control": "no-cache"})
        mapping = masker.mapping
        masked_counts = dict(Counter(p[1:].split("_")[0] for p in mapping))
    else:
        mapping = {}

    if hint := complaints.count_hint(history[-1]["content"]):
        history[-1] = {**history[-1], "content": history[-1]["content"] + hint}

    async def gen():
        t0 = time.perf_counter()
        first_text = None
        tools, usage, model = [], {}, None
        restorer = Restorer(mapping)                   # the user sees real values; the LLM only saw placeholders
        tense = PlainPast()                            # "-жээ" -> "-сан/-сэн", on masked text before names come back
        complaints.FULL_TEXT.set(full_text)            # read by the complaint tools and the system prompt
        yield sse({"type": "status", "text": "Асуултыг ойлгож байна…"})
        try:
            async for ev in CHATS[MODE](history):
                if ev["type"] == "usage":
                    usage, model = ev["usage"], ev["model"]
                    continue
                if ev["type"] == "text":
                    ev = {**ev, "text": restorer.feed(tense.feed(ev["text"]))}
                    if not ev["text"]:
                        continue
                    if first_text is None:
                        first_text = time.perf_counter()
                if ev["type"] == "tool":
                    tools.append({"name": ev["name"], "input": ev["input"]})   # masked values only
                    yield sse({"type": "status", "text": "Өгөгдөл шүүж байна…"})
                    ev = {**ev, "summary": restore(ev["summary"], mapping)}
                yield sse(ev)
            if tail := restorer.feed(tense.flush()) + restorer.flush():
                yield sse({"type": "text", "text": tail})
        except anthropic.AuthenticationError:
            yield sse({"type": "error", "text": "API key буруу эсвэл хүчингүй байна."})
        except anthropic.RateLimitError:
            yield sse({"type": "error", "text": "Хүсэлт хэт олон байна. Түр хүлээгээд дахин оролдоно уу."})
        except anthropic.APIStatusError as e:
            log.exception("anthropic status error")
            yield sse({"type": "error", "text": f"Claude API алдаа ({e.status_code}). Дахин оролдоно уу."})
        except anthropic.APIConnectionError:
            yield sse({"type": "error", "text": "Claude API-тай холбогдож чадсангүй. Интернэт холболтоо шалгана уу."})
        except gemini_errors.APIError as e:
            log.error("gemini api error code=%s status=%s", e.code, e.status)
            text = {401: "API key буруу эсвэл хүчингүй байна.", 403: "API key буруу эсвэл хүчингүй байна.",
                    429: "Хүсэлт хэт олон байна. Түр хүлээгээд дахин оролдоно уу."}.get(
                        e.code, f"Gemini API алдаа ({e.code}). Дахин оролдоно уу.")
            yield sse({"type": "error", "text": text})
        except httpx2.TransportError:
            yield sse({"type": "error", "text": "Gemini API-тай холбогдож чадсангүй. Интернэт холболтоо шалгана уу."})
        except Exception:
            log.exception("chat failed")
            yield sse({"type": "error", "text": "Дотоод алдаа гарлаа."})

        ms = round((time.perf_counter() - t0) * 1000)
        first_ms = round((first_text - t0) * 1000) if first_text else None
        # never log the question text: only its length and what was masked
        log.info("chat q_len=%s masked=%s mode=%s ms=%s first_text_ms=%s tools=%s usage=%s",
                 q_len, masked_counts, MODE, ms, first_ms, tools, usage)
        yield sse({"type": "done", "ms": ms, "first_text_ms": first_ms, "mode": MODE, "model": model, "usage": usage})

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
