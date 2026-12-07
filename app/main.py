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
from contextlib import asynccontextmanager
from typing import Literal

import anthropic
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .data import meta, row_counts
from .demo import demo_chat
from .llm import MODEL, claude_chat
from .prompts import system_prompt

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("bmtt-chatbot")

_auto = "claude" if (os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN")) else "demo"
MODE = os.getenv("LLM_MODE", "auto")
MODE = _auto if MODE == "auto" else MODE

@asynccontextmanager
async def lifespan(_app):
    m = meta()                                     # fails fast if data/bmtt.duckdb is missing
    system_prompt()                                # build once: identical bytes keep the prompt cache warm
    log.info("db=%s source=%s rows=%s mode=%s model=%s", m["path"], m["source_file"],
             row_counts(), MODE, MODEL if MODE == "claude" else "-")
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
    return {"status": "ok", "mode": MODE, "model": MODEL if MODE == "claude" else None,
            "current_year": m["current_year"], "rows": row_counts(),
            **{k: m["profile"][k] for k in ("examples", "intro", "welcome_note") if k in m["profile"]}}


def sse(obj) -> str:
    return f"data: {json.dumps(obj, ensure_ascii=False, default=str)}\n\n"


@app.post("/api/chat", dependencies=[Depends(require_secret)])
async def chat(req: ChatRequest):
    history = [m.model_dump() for m in req.messages]
    if history[-1]["role"] != "user":
        history.append({"role": "user", "content": "..."})

    async def gen():
        t0 = time.perf_counter()
        first_text = None
        tools, usage, model = [], {}, None
        yield sse({"type": "status", "text": "Асуултыг ойлгож байна…"})
        try:
            source = claude_chat(history) if MODE == "claude" else demo_chat(history)
            async for ev in source:
                if ev["type"] == "usage":
                    usage, model = ev["usage"], ev["model"]
                    continue
                if ev["type"] == "text" and first_text is None:
                    first_text = time.perf_counter()
                if ev["type"] == "tool":
                    tools.append({"name": ev["name"], "input": ev["input"]})
                    yield sse({"type": "status", "text": "Өгөгдөл шүүж байна…"})
                yield sse(ev)
        except anthropic.AuthenticationError:
            yield sse({"type": "error", "text": "API key буруу эсвэл хүчингүй байна."})
        except anthropic.RateLimitError:
            yield sse({"type": "error", "text": "Хүсэлт хэт олон байна. Түр хүлээгээд дахин оролдоно уу."})
        except anthropic.APIStatusError as e:
            log.exception("anthropic status error")
            yield sse({"type": "error", "text": f"Claude API алдаа ({e.status_code}). Дахин оролдоно уу."})
        except anthropic.APIConnectionError:
            yield sse({"type": "error", "text": "Claude API-тай холбогдож чадсангүй. Интернэт холболтоо шалгана уу."})
        except Exception:
            log.exception("chat failed")
            yield sse({"type": "error", "text": "Дотоод алдаа гарлаа."})

        ms = round((time.perf_counter() - t0) * 1000)
        first_ms = round((first_text - t0) * 1000) if first_text else None
        log.info("chat q=%r mode=%s ms=%s first_text_ms=%s tools=%s usage=%s",
                 history[-1]["content"][:200], MODE, ms, first_ms, tools, usage)
        yield sse({"type": "done", "ms": ms, "first_text_ms": first_ms, "mode": MODE, "model": model, "usage": usage})

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
