"""Gemini tool loop. Yields the same event dicts as claude_chat in llm.py, so main.py does not care which one runs."""
import json
import os

from google import genai
from google.genai import types

from . import complaints
from .llm import MAX_TOOL_TURNS, _summary
from .prompts import COUNTS_ONLY, system_prompt
from .tools import TOOL_DEFS, run_tool

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
THINKING = os.getenv("GEMINI_THINKING", "low")      # minimal | low | medium | high

REFUSED = {"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "RECITATION"}

_client: genai.Client | None = None


def client() -> genai.Client:
    global _client
    if _client is None:
        _client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    return _client


def _clean(schema):
    """Claude-only schema keys, removed at every level."""
    if isinstance(schema, dict):
        return {k: _clean(v) for k, v in schema.items() if k not in ("strict", "additionalProperties")}
    if isinstance(schema, list):
        return [_clean(v) for v in schema]
    return schema


def _tools():
    return [types.Tool(function_declarations=[
        types.FunctionDeclaration(name=t["name"], description=t["description"],
                                  parameters_json_schema=_clean(t["input_schema"]))
        for t in TOOL_DEFS])]


def _system():
    text = system_prompt()
    if not complaints.FULL_TEXT.get() and complaints.available():     # same rule as claude_chat
        text += "\n\n" + COUNTS_ONLY
    return text


async def gemini_chat(history: list[dict]):
    contents = [types.Content(role="model" if m["role"] == "assistant" else "user",
                              parts=[types.Part(text=m["content"])]) for m in history]
    config = types.GenerateContentConfig(
        system_instruction=_system(),
        tools=_tools(),
        max_output_tokens=16000,
        thinking_config=types.ThinkingConfig(thinking_level=THINKING),
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),   # we run the tools ourselves
    )
    usage = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}

    for _ in range(MAX_TOOL_TURNS):
        parts, finish, meta, blocked = [], None, None, False
        stream = await client().aio.models.generate_content_stream(model=GEMINI_MODEL, contents=contents, config=config)
        async for chunk in stream:
            meta = chunk.usage_metadata or meta              # the last chunk holds the totals
            if chunk.prompt_feedback and chunk.prompt_feedback.block_reason:
                blocked = True
            if not chunk.candidates:
                continue
            cand = chunk.candidates[0]
            finish = cand.finish_reason or finish
            for part in (cand.content.parts if cand.content else None) or []:
                parts.append(part)                           # keep untouched: it may carry a thought signature
                if part.text and not part.thought:
                    yield {"type": "text", "text": part.text}

        if meta:
            cached = meta.cached_content_token_count or 0
            usage["input_tokens"] += (meta.prompt_token_count or 0) - cached
            usage["cache_read_input_tokens"] += cached
            usage["output_tokens"] += (meta.candidates_token_count or 0) + (meta.thoughts_token_count or 0)

        reason = finish.value if finish else None
        if blocked or reason in REFUSED:
            yield {"type": "text", "text": "\n\nУучлаарай, энэ асуултад хариулах боломжгүй байна."}
            break
        if reason == "MAX_TOKENS":
            yield {"type": "text", "text": "\n\n_(Хариулт хэт урт болж тасарлаа. Асуултаа нарийсгана уу.)_"}
            break
        calls = [p.function_call for p in parts if p.function_call]
        if not calls:
            if not any(p.text and not p.thought for p in parts):     # e.g. MALFORMED_FUNCTION_CALL
                yield {"type": "text", "text": "\n\nХариулт үүсгэж чадсангүй. Дахин асууна уу."}
            break

        contents.append(types.Content(role="model", parts=parts))    # the model's turn goes back unchanged
        results = []
        for call in calls:
            args = dict(call.args or {})
            out = run_tool(call.name, args)
            yield {"type": "tool", "name": call.name, "input": args, "summary": _summary(call.name, out)}
            safe = json.loads(json.dumps(out, ensure_ascii=False, default=str))
            results.append(types.Part(function_response=types.FunctionResponse(
                id=call.id, name=call.name, response={"error" if "error" in out else "result": safe})))
        contents.append(types.Content(role="user", parts=results))   # all results in one message
    else:
        yield {"type": "text", "text": "\n\n_(Хэт олон алхам шаардлаа. Асуултаа жаахан тодруулна уу.)_"}

    yield {"type": "usage", "model": GEMINI_MODEL, "usage": usage}
