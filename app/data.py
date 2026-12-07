"""Read-only access to data/bmtt.duckdb. The API never opens Excel; scripts/ingest_to_duckdb.py builds the file.

Tables (school columns are already joined into the fact tables at ingest time):
  schools, students, teachers, dropouts  (fact tables: `METRIC` gives the column to sum)
  aimags, dictionary, _meta
"""
import os
from functools import lru_cache
from pathlib import Path

import duckdb

# Default location: backend/data/bmtt.duckdb (the backend repo is deployed on its own, e.g. on Vercel, so the
# demo database lives inside it); falls back to <project>/data/bmtt.duckdb when run from the monorepo.
_HERE = Path(__file__).resolve()
_CANDIDATES = [_HERE.parents[1] / "data" / "bmtt.duckdb", _HERE.parents[2] / "data" / "bmtt.duckdb"]
DEFAULT_PATH = next((p for p in _CANDIDATES if p.exists()), _CANDIDATES[0])
DB_PATH = Path(os.getenv("DUCKDB_PATH", DEFAULT_PATH))

# table -> column to sum (None = count rows, i.e. count schools)
METRIC = {"students": "student_count", "teachers": "teacher_count", "dropouts": "dropout_count", "schools": None}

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
    years = [r["academic_year"] for r in query("SELECT DISTINCT academic_year FROM students ORDER BY 1")]
    return {
        "path": str(DB_PATH),
        "years": years,
        "current_year": years[-1],
        "columns": {t: columns(t) for t in METRIC},
        "dictionary": query('SELECT "table", "column", type, description_mn, example FROM dictionary ORDER BY 1, 2'),
        "source_file": next((r["value"] for r in query("SELECT value FROM _meta WHERE key = 'source_file'")), None),
    }


def row_counts() -> dict:
    return {t: query(f"SELECT COUNT(*) AS n FROM {ident(t, METRIC)}")[0]["n"] for t in METRIC}
