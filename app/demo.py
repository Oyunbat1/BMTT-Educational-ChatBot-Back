"""Demo mode: runs without an API key so the UI, streaming and data tools can be tested end to end.

A crude keyword parser picks a table and filters, then calls the real `aggregate` tool.
It is NOT the chatbot: it only shows that the pipe works. Claude replaces it when a key is set.
"""
import asyncio

from .data import METRIC, distinct, meta, query
from .tools import _norm, aggregate


def _has(q, *words):
    return any(_norm(w) in q for w in words)


def parse(question: str):
    if "students" not in METRIC:
        return None
    q = _norm(question)
    current = meta()["current_year"]

    if _has(q, "багш"):
        table = "teachers"
    elif _has(q, "завсард"):
        table = "dropouts"
    elif _has(q, "хэдэн", "хэд") and _has(q, "сургууль", "цэцэрлэг", "байгууллага", "коллеж") \
            and not _has(q, "сурагч", "хүүхэд", "суралцагч"):
        table = "schools"
    else:
        table = "students"

    filters = []
    if table != "schools":
        year = next((y for y in meta()["years"] if _norm(y) in q), current)
        filters.append({"column": "academic_year", "op": "in", "values": [year]})
    if _has(q, "цэцэрлэг", "сөб"):
        filters.append({"column": "school_type", "op": "in", "values": ["СӨБ"]})
    elif _has(q, "мсүт", "коллеж"):
        filters.append({"column": "school_type", "op": "in", "values": ["МСҮТ"]})
    elif _has(q, "ебс", "сургууль", "сурагч"):
        filters.append({"column": "school_type", "op": "in", "values": ["ЕБС"]})
    if _has(q, "хувийн"):
        filters.append({"column": "ownership", "op": "in", "values": ["Хувийн"]})

    districts = [r["soum_district"] for r in query(
        "SELECT DISTINCT soum_district FROM schools WHERE aimag_name = ? ORDER BY 1", ["Улаанбаатар"])]
    district = next((d for d in districts if _norm(d) in q), None)
    aimag = next((a for a in distinct("schools", "aimag_name") if _norm(a) in q), None)
    if district and (_has(q, "дүүрэг") or aimag in (None, "Улаанбаатар")):
        filters.append({"column": "aimag_name", "op": "in", "values": ["Улаанбаатар"]})
        filters.append({"column": "soum_district", "op": "in", "values": [district]})
    elif aimag:
        filters.append({"column": "aimag_name", "op": "in", "values": [aimag]})
    elif _has(q, "нийслэл"):
        filters.append({"column": "aimag_name", "op": "in", "values": ["Улаанбаатар"]})

    if table != "schools":
        if _has(q, "эмэгтэй", "охин"):
            filters.append({"column": "gender", "op": "in", "values": ["Эмэгтэй"]})
        elif _has(q, "эрэгтэй", "хүү"):
            filters.append({"column": "gender", "op": "in", "values": ["Эрэгтэй"]})
    return table, filters


async def demo_chat(history: list[dict]):
    question = history[-1]["content"]
    parsed = parse(question)
    if parsed is None:
        text = "Демо горим энэ өгөгдлийн бүтцийг ойлгохгүй. Асуултад хариулахын тулд Claude-ийн түлхүүр (API key) тохируулна уу."
        yield {"type": "text", "text": text}
        yield {"type": "usage", "model": "demo", "usage": {}}
        return
    table, filters = parsed
    args = {"table": table, "filters": filters, "group_by": [], "sort": "value_desc", "limit": 1}
    out = aggregate(**args)
    await asyncio.sleep(0.3)
    yield {"type": "tool", "name": "aggregate", "input": args,
           "summary": f"{out.get('measure')} = {out.get('total')}"}

    shown = ", ".join(f"{f['column']} = {', '.join(f['values'])}" for f in filters) or "шүүлтгүй"
    total = f"{out['total']:,}".replace(",", " ") if "total" in out else "—"
    text = (
        f"**Үр дүн: {total}**\n\n"
        f"Хүснэгт: `{table}` · Шүүлт: {shown}\n\n"
        "> ⚙️ **Демо горим.** Claude холбогдоогүй (`ANTHROPIC_API_KEY` тохируулаагүй) тул асуултыг "
        "энгийн түлхүүр үгээр л ойлгосон. API key тохируулсны дараа асуултыг бүрэн ойлгож, "
        "тодруулга асууж, хүснэгт, харьцуулалт гаргана."
    )
    for i in range(0, len(text), 12):              # imitate token streaming
        yield {"type": "text", "text": text[i:i + 12]}
        await asyncio.sleep(0.015)
    yield {"type": "usage", "model": "demo", "usage": {}}
