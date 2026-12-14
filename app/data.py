"""Read-only access to data/bmtt.duckdb. The API never opens Excel; scripts/ingest_to_duckdb.py builds the file.

Tables (school columns are already joined into the fact tables at ingest time):
  schools, students, teachers, dropouts  (fact tables: `METRIC` gives the column to sum)
  aimags, dictionary, _meta
"""
import json
import os
import re
from functools import lru_cache
from pathlib import Path

import duckdb

# Default location: backend/data/bmtt.duckdb (the backend repo is deployed on its own, e.g. on Vercel, so the
# demo database lives inside it); falls back to <project>/data/bmtt.duckdb when run from the monorepo.
_HERE = Path(__file__).resolve()
_CANDIDATES = [_HERE.parents[1] / "data" / "bmtt.duckdb", _HERE.parents[2] / "data" / "bmtt.duckdb"]
DEFAULT_PATH = next((p for p in _CANDIDATES if p.exists()), _CANDIDATES[0])
DB_PATH = Path(os.getenv("DUCKDB_PATH", DEFAULT_PATH))

# table -> column to sum (None = count rows). Default for the mock/BA layout; a database can override it with a
# `profile` row in _meta (see scripts/ingest_agent_org.py), so the same API serves differently shaped data.
DEFAULT_METRIC = {"students": "student_count", "teachers": "teacher_count", "dropouts": "dropout_count", "schools": None}

_con: duckdb.DuckDBPyConnection | None = None


def _connection() -> duckdb.DuckDBPyConnection:
    global _con
    if _con is None:
        if not DB_PATH.exists():
            raise RuntimeError(
                f"{DB_PATH} not found. Build it first: "
                "backend/.venv/bin/python scripts/ingest_to_duckdb.py data/mock/mock_esis_2026.xlsx")
        _con = duckdb.connect(str(DB_PATH), read_only=True)
    return _con


def query(sql: str, params: list | tuple = ()) -> list[dict]:
    """Run a parameterized query on a private cursor (safe across request threads)."""
    cur = _connection().cursor()
    try:
        res = cur.execute(sql, list(params))
        names = [d[0] for d in res.description]
        return [dict(zip(names, row)) for row in res.fetchall()]
    finally:
        cur.close()


def ident(name: str, allowed) -> str:
    """Quote an identifier only if it is in the allowlist. Values never go through this."""
    if name not in allowed:
        raise ValueError(f"unknown identifier {name!r}")
    return f'"{name}"'


def _load_profile() -> dict:
    rows = query("SELECT value FROM _meta WHERE key = 'profile'")
    return json.loads(rows[0]["value"]) if rows else {}


PROFILE = _load_profile()
METRIC = {t: (c or None) for t, c in PROFILE["metrics"].items()} if PROFILE.get("metrics") else DEFAULT_METRIC


@lru_cache
def columns(table: str) -> list[str]:
    """Column names of a table in table order, without the metric column."""
    if table not in METRIC:
        raise ValueError(f"unknown table {table!r}")
    rows = query(
        "SELECT column_name FROM information_schema.columns WHERE table_name = ? ORDER BY ordinal_position",
        [table])
    return [r["column_name"] for r in rows if r["column_name"] != METRIC[table]]


@lru_cache
def distinct(table: str, column: str) -> list[str]:
    """Distinct values of a column as text, sorted. Cached: the database is read-only."""
    col = ident(column, columns(table))
    tbl = ident(table, METRIC)
    rows = query(f"SELECT DISTINCT CAST({col} AS VARCHAR) AS v FROM {tbl} WHERE {col} IS NOT NULL ORDER BY v")
    return [r["v"] for r in rows]


@lru_cache
def meta() -> dict:
    year_table = next((t for t in METRIC if "academic_year" in columns(t)), None)
    years = [r["academic_year"] for r in query(
        f"SELECT DISTINCT academic_year FROM {ident(year_table, METRIC)} ORDER BY 1")] if year_table else []
    return {
        "path": str(DB_PATH),
        "years": years,
        "current_year": years[-1] if years else None,
        "profile": PROFILE,
        "columns": {t: columns(t) for t in METRIC},
        "dictionary": query('SELECT "table", "column", type, description_mn, example FROM dictionary ORDER BY 1, 2'),
        "source_file": next((r["value"] for r in query("SELECT value FROM _meta WHERE key = 'source_file'")), None),
    }


@lru_cache
def text_words(max_distinct: int = 20000) -> frozenset[str]:
    """Lower-case words of every text column (aimag, soum, school names...). The chat masker never treats
    these as person names on its weak rules, so "Дарханы Шарын гол" is not masked."""
    words: set[str] = set()
    for t in METRIC:
        for c in columns(t):
            vals = distinct(t, c)
            if len(vals) > max_distinct or (vals and vals[0].lstrip("-").isdigit()):
                continue
            for v in vals:
                words.update(w for w in re.split(r"[^\wёөүЁӨҮ]+", v.lower()) if len(w) >= 3 and not w.isdigit())
    return frozenset(words)


def row_counts() -> dict:
    return {t: query(f"SELECT COUNT(*) AS n FROM {ident(t, METRIC)}")[0]["n"] for t in METRIC}
