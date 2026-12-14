"""Claude tool loop, streamed as small event dicts the API layer turns into SSE."""
import json
import os

import anthropic

from . import complaints
from .prompts import COUNTS_ONLY, system_prompt
from .tools import TOOL_DEFS, run_tool

MODEL = os.getenv("CLAUDE_MODEL", "claude-opus-5-5")
EFFORT = os.getenv("CLAUDE_EFFORT", "low")          # low = fast chat; raise per route after measuring
MAX_TOOL_TURNS = int(os.getenv("MAX_TOOL_TURNS", "8"))

_client: anthropic.AsyncAnthropic | None = None


def client() -> anthropic.AsyncAnthropic:
    global _client
    if _client is None:
        _client = anthropic.AsyncAnthropic()        # reads ANTHROPIC_API_KEY
    return _client


def _summary(name, out):
    if "error" in out:
        return f"алдаа: {out['error']}"
    if name == "aggregate":
        return f"{out['measure']} = {out['total']} ({out['group_count']} бүлэг)"
    if name == "calculate":
        return f"{out['expression']} = {out['result']}"
    if name == "complaint_stats":
        return f"{out['total']} өргөдөл, гомдол"
    if name == "search_complaints":
        return f"{out['matched']} тохиолдол олдсон"
    return f"{len(out.get('matches', out.get('values', [])))} утга"


async def claude_chat(history: list[dict]):
    messages = list(history)
    usage = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}

    for _ in range(MAX_TOOL_TURNS):
        async with client().beta.messages.stream(
            model=MODEL,
            max_tokens=16000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",                       # if a request is declined, the API re-runs it on a fallback model
            output_config={"effort": EFFORT},
            cache_control={"type": "ephemeral"},       # caches the growing conversation
            system=[{"type": "text", "text": system_prompt(), "cache_control": {"type": "ephemeral"}}]
                   + ([] if complaints.FULL_TEXT.get() or not complaints.available() else [{"type": "text", "text": COUNTS_ONLY}]),
            tools=TOOL_DEFS,
            messages=messages,
        ) as stream:
            async for event in stream:
                if event.type == "text":
                    yield {"type": "text", "text": event.text}
            resp = await stream.get_final_message()

        for k in usage:
            usage[k] += getattr(resp.usage, k, 0) or 0
        messages.append({"role": "assistant", "content": resp.content})

        if resp.stop_reason == "refusal":
            yield {"type": "text", "text": "\n\nУучлаарай, энэ асуултад хариулах боломжгүй байна."}
            break
        if resp.stop_reason == "max_tokens":
            yield {"type": "text", "text": "\n\n_(Хариулт хэт урт болж тасарлаа. Асуултаа нарийсгана уу.)_"}
            break
        if resp.stop_reason != "tool_use":
            break

        results = []
        for block in resp.content:
            if block.type != "tool_use":
                continue
            out = run_tool(block.name, block.input)
            yield {"type": "tool", "name": block.name, "input": block.input, "summary": _summary(block.name, out)}
            results.append({"type": "tool_result", "tool_use_id": block.id,
                            "content": json.dumps(out, ensure_ascii=False, default=str),
                            "is_error": "error" in out})
        messages.append({"role": "user", "content": results})   # all results in one message
    else:
        yield {"type": "text", "text": "\n\n_(Хэт олон алхам шаардлаа. Асуултаа жаахан тодруулна уу.)_"}

    yield {"type": "usage", "model": MODEL, "usage": usage}
