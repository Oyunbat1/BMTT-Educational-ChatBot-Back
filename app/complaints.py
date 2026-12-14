"""Complaint tools over the masked `complaints` table (copied from ESIS VW_CMP_CASES by
scripts/ingest_complaints.py). The text is already masked; nothing here can see real names.

complaint_stats    - counts by type / year / month
search_complaints  - keyword search, or "similar cases" when given a whole complaint text (BM25 on word stems)

Placeholders inside stored complaints are shown as [ИРГЭН-1] (hyphen), so they never collide with the
[ИРГЭН_1] placeholders of the current chat, which are restored to the user's own words.
"""
import math
import os
import re
from contextvars import ContextVar
from collections import Counter
from functools import lru_cache

from . import data
from .privacy.mask import KINDS, stem

PH_RE = re.compile(rf"\[({'|'.join(KINDS)})_(\d+)\]")
ANY_PH_RE = re.compile(rf"\[(?:{'|'.join(KINDS)})[_-]\d+\]")
WORD_RE = re.compile(r"[а-яёөүa-z]{3,}")
STOP = set("""тухай талаар байна байгаа байсан болон юм гэж гэх гэсэн бол нь ба эсвэл энэ тэр миний манай
бид түүний зэрэг хүсэлт гомдол санал өргөдөл мэдээлэл асуудал хэдэн хэд ямар""".split())
GROUPS = {"type": "type_name", "year": "year", "month": "month"}

# Who may read complaint text: the usernames the web proxy sends in X-User, comma-separated; "*" = everyone.
# Everyone else gets counts only (a complaint's wording can point to its author). Unset = nobody.
HANDLERS_ENV = "COMPLAINT_HANDLERS"
FULL_TEXT: ContextVar[bool] = ContextVar("complaint_full_text", default=False)


def can_read_text(user: str) -> bool:
    allowed = {u.strip() for u in os.getenv(HANDLERS_ENV, "").split(",") if u.strip()}
    return "*" in allowed or (bool(user) and user in allowed)


@lru_cache
def available() -> bool:
    return bool(data.query("SELECT 1 FROM information_schema.tables WHERE table_name = 'complaints'"))


def key(word: str) -> str:
    """Word stem for matching: 'цалингийн' -> 'цалин', 'сургуулийн' / 'сургууль' -> 'сургуу'."""
    return stem(word)[:6]


def terms(text: str) -> list[str]:
    text = ANY_PH_RE.sub(" ", text).lower()
    return [key(w) for w in WORD_RE.findall(text) if w not in STOP]


def shown(text: str) -> str:
    return PH_RE.sub(r"[\1-\2]", text or "")


@lru_cache
def _index():
    rows = data.query("SELECT * FROM complaints ORDER BY case_id")
    docs = [Counter(terms(r["subject_masked"])) + Counter({t: 0.5 for t in terms(r["note_masked"])})
            for r in rows]
    df = Counter(t for d in docs for t in d)
    avg = sum(sum(d.values()) for d in docs) / max(len(docs), 1)
    return rows, docs, df, avg


@lru_cache
def info() -> dict:
    """For the system prompt: size, years, type names."""
    rows = data.query("SELECT type_name, COUNT(*) n FROM complaints GROUP BY 1 ORDER BY 2 DESC, 1")
    years = [r["year"] for r in data.query("SELECT DISTINCT year FROM complaints WHERE year IS NOT NULL ORDER BY 1")]
    return {"total": sum(r["n"] for r in rows), "types": [r["type_name"] for r in rows], "years": years}


def _where(types, years):
    sql, params = [], []
    if types:
        sql.append(f"type_name IN ({', '.join('?' for _ in types)})")
        params += types
    if years:
        sql.append(f"year IN ({', '.join('?' for _ in years)})")
        params += [int(y) for y in years]
    return (" AND ".join(sql) or "TRUE"), params


def complaint_stats(group_by, types, years):
    bad = [g for g in group_by if g not in GROUPS]
    if bad:
        return {"error": f"group_by must be from {list(GROUPS)}"}
    unknown = [t for t in types if t not in info()["types"]]
    if unknown:
        return {"error": f"unknown type {unknown}", "types": info()["types"]}
    where, params = _where(types, years)
    total = data.query(f"SELECT COUNT(*) AS n FROM complaints WHERE {where}", params)[0]["n"]
    out = {"total": total, "filters": {"types": types, "years": years}}
    if group_by:
        cols = ", ".join(GROUPS[g] for g in group_by)
        out["groups"] = data.query(f"SELECT {cols}, COUNT(*) AS count FROM complaints WHERE {where} "
                              f"GROUP BY {cols} ORDER BY {cols}", params)
    return out


# Each match goes to the model in full, so results are kept short: a long tool result is most of the latency and cost.
DEFAULT_LIMIT, MAX_LIMIT = 10, 20
CLIP = 400                # characters of subject / note per match (90% of notes are shorter)


def clip(text, n=CLIP):
    """Cut at a word boundary; placeholders have no spaces, so they are never split."""
    text = text or ""
    if len(text) <= n:
        return text
    return text[:n].rsplit(" ", 1)[0] + " …"


def search_complaints(query, types, years, limit):
    rows, docs, df, avg = _index()
    want = Counter(terms(query))
    types, years = set(types), {int(y) for y in years}
    n, k1, b = len(rows), 1.2, 0.75
    scored = []
    for r, d in zip(rows, docs):
        if (types and r["type_name"] not in types) or (years and r["year"] not in years):
            continue
        if not want:
            scored.append((0.0, r))
            continue
        length = sum(d.values()) or 1
        s = 0.0
        for t, qf in want.items():
            f = d.get(t, 0)
            if f:
                idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                s += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * length / avg)) * min(qf, 3)
        if s > 0:
            scored.append((s, r))
    scored.sort(key=lambda x: -x[0])
    if not FULL_TEXT.get():
        return {"query_terms": list(want)[:30], "matched": len(scored),
                "by_type": dict(Counter(r["type_name"] for _, r in scored).most_common()),
                "by_year": dict(sorted(Counter(r["year"] for _, r in scored).items())),
                "text_hidden": "This user may see counts only, not complaint text."}
    limit = max(1, min(int(limit or DEFAULT_LIMIT), MAX_LIMIT))
    return {"query_terms": list(want)[:30], "matched": len(scored),
            "matches": [{"case_id": r["case_id"], "type": r["type_name"], "year": r["year"], "month": r["month"],
                         "subject": clip(shown(r["subject_masked"])), "note": clip(shown(r["note_masked"])),
                         "score": round(s, 2)} for s, r in scored[:limit]]}


HANDLERS = {"complaint_stats": complaint_stats, "search_complaints": search_complaints}


def tool_defs() -> list[dict]:
    if not available():
        return []
    types = info()["types"]
    return [
        {
            "name": "complaint_stats",
            "description": ("Count complaints / petitions / requests / suggestions / reports (өргөдөл, гомдол, "
                            "хүсэлт, санал, мэдээлэл), optionally grouped by type, year or month. Use for EVERY "
                            "number about complaints. group_by=[] returns one total."),
            "strict": True,
            "input_schema": {
                "type": "object", "additionalProperties": False,
                "required": ["group_by", "types", "years"],
                "properties": {
                    "group_by": {"type": "array", "items": {"type": "string", "enum": list(GROUPS)}},
                    "types": {"type": "array", "items": {"type": "string", "enum": types},
                              "description": ("[] = all types. The phrase 'өргөдөл, гомдол' means ALL letters, "
                                              "not just those two types; filter only when one type is named alone")},
                    "years": {"type": "array", "items": {"type": "integer"}},
                },
            },
        },
        {
            "name": "search_complaints",
            "description": ("Find complaints by topic (query='цалингийн нэмэгдэл') or find past cases SIMILAR to a "
                            "new complaint (query = the whole complaint text). Returns masked summaries with the "
                            "officer's note on how each was handled, best matches first. types/years may be []."),
            "strict": True,
            "input_schema": {
                "type": "object", "additionalProperties": False,
                "required": ["query", "types", "years", "limit"],
                "properties": {
                    "query": {"type": "string"},
                    "types": {"type": "array", "items": {"type": "string", "enum": types}},
                    "years": {"type": "array", "items": {"type": "integer"}},
                    "limit": {"type": "integer", "description": "1-20. 10 is usually enough; more only if asked"},
                },
            },
        },
    ]


def welcome(profile: dict) -> dict:
    """Welcome screen fields with complaints mentioned, when the complaints table is loaded.
    The frontend shows the first 4 examples, so two complaint questions go in places 2 and 4."""
    out = {k: profile[k] for k in ("examples", "intro", "welcome_note") if k in profile}
    if not available():
        return out
    i = info()
    y0, y1 = min(i["years"]), max(i["years"])
    asks = [f"{y1} онд төрлөөр нь хэдэн өргөдөл, гомдол ирсэн бэ?",
            "Цалингийн талаар ямар гомдол ирж, яаж шийдсэн бэ?"]
    ex = list(out.get("examples", []))
    out["examples"] = ex[:1] + asks[:1] + ex[1:2] + asks[1:] + ex[2:] if ex else asks
    out["intro"] = ("Сургууль, цэцэрлэг, багш, ажилтан болон иргэдийн өргөдөл, гомдлын талаарх "
                    "асуултаа монголоор бичээрэй.")
    if out.get("welcome_note"):           # no note = mock data; the frontend then shows its mock warning
        years = f"{y0}–{y1}" if y0 != y1 else str(y0)
        total = f"{i['total']:,}".replace(",", " ")          # 6 154
        part = f"{years} оны {total} өргөдөл, гомдол (хувийн мэдээллийг нууцалсан)"
        note = out["welcome_note"]
        if "бүртгэл." in note:               # "...ажилтны бүртгэл." -> "...ажилтны бүртгэл, 2023–2026 оны ..."
            out["welcome_note"] = note.replace("бүртгэл.", f"бүртгэл, {part}.", 1)
        else:
            out["welcome_note"] = f"{note} Мөн {part}."
    return out

