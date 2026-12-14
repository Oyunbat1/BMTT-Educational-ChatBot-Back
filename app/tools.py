"""Data tools the model can call. Numbers in answers must come from these, never from the model.

aggregate    - filter + group + sum over one table (the workhorse, replaces SQL for now)
find_values  - list / fuzzy-match the real values of a column (place names, school names...)
calculate    - exact arithmetic for percentages, ratios, differences
complaint_stats, search_complaints - see complaints.py
"""
import ast
import difflib
import operator
from collections import defaultdict

from . import complaints
from .data import METRIC, columns, distinct, ident, meta, query  # noqa: F401 (query/ident used by aggregate)

TABLES = list(METRIC)
ALL_COLUMNS = sorted({c for t in TABLES for c in columns(t)})


_LATIN2 = {"kh": "х", "ts": "ц", "ch": "ч", "sh": "ш", "ya": "я", "yo": "ё", "yu": "ю", "ye": "е"}
_LATIN1 = dict(zip("abvgdejziyklmnoprstufhcwqx", "абвгдэжзиӣклмнопрстуфхцвкх".replace("ӣ", "й")))
_FOLD = str.maketrans({"ү": "у", "ө": "о", "е": "э", "ё": "о", "й": "и", "ь": None, "ъ": None})


def _translit(s: str) -> str:
    out, i = [], 0
    while i < len(s):
        if s[i:i + 2] in _LATIN2:
            out.append(_LATIN2[s[i:i + 2]])
            i += 2
        else:
            out.append(_LATIN1.get(s[i], s[i]))
            i += 1
    return "".join(out)


def _norm(v) -> str:
    """Loose key so 'Баянзурх', 'баянзүрх ', 'Баян-Зүрх', 'bayanzurkh' all meet."""
    s = _translit(str(v).casefold().strip()).translate(_FOLD)
    return "".join(ch for ch in s if ch.isalnum())


def _close(query, real, n=5):
    """Fuzzy suggestions compared on normalized keys (works for Latin-typed Mongolian too)."""
    keys = {}
    for v in real:
        keys.setdefault(_norm(v), v)
    return [keys[k] for k in difflib.get_close_matches(_norm(query), list(keys), n=n, cutoff=0.6)]


def _resolve(table, column, values):
    """Map user-supplied values onto real column values. Returns (resolved, problems)."""
    real = distinct(table, column)
    exact = {v.casefold(): v for v in real}
    loose = defaultdict(list)
    for v in real:
        loose[_norm(v)].append(v)
    out, problems = [], []
    for v in values:
        if str(v).casefold().strip() in exact:
            out.append(exact[str(v).casefold().strip()])
        elif len(loose.get(_norm(v), [])) == 1:
            out.append(loose[_norm(v)][0])
        else:
            problems.append({"column": column, "value": v, "not_found": True, "did_you_mean": _close(v, real)})
    return out, problems


def aggregate(table, filters, group_by, sort, limit):
    """Parameterized SQL. Table and column names come from allowlists; filter values are bound parameters."""
    if table not in METRIC:
        return {"error": f"unknown table {table}. Use one of {TABLES}"}
    cols = columns(table)
    bad = [c for c in [f["column"] for f in filters] + group_by if c not in cols]
    if bad:
        return {"error": f"columns {bad} do not exist in {table}", "available_columns": cols}

    where, params, applied = [], [], []
    for f in filters:
        values, problems = _resolve(table, f["column"], f["values"])
        if problems:
            return {"error": "filter value not found", "details": problems}
        op = f.get("op", "in")
        col = ident(f["column"], cols)
        if not values:  # "IN ()" is invalid SQL: an empty include matches nothing, an empty exclude everything
            where.append("FALSE" if op == "in" else "TRUE")
        else:
            not_ = "NOT " if op == "not_in" else ""
            where.append(f"CAST({col} AS VARCHAR) {not_}IN ({', '.join('?' for _ in values)})")
            params.extend(values)
        applied.append({"column": f["column"], "op": op, "values": values})

    where_sql = " AND ".join(where) or "TRUE"
    metric = METRIC[table]
    agg = f"SUM({ident(metric, cols + [metric])})" if metric else "COUNT(*)"
    tbl = ident(table, METRIC)
    group_cols = [ident(c, cols) for c in group_by]
    gsql = ", ".join(group_cols)
    limit = max(1, min(limit or 50, 200))

    total = query(f"SELECT COALESCE({agg}, 0) AS total FROM {tbl} WHERE {where_sql}", params)[0]["total"]

    if group_by:
        order = {"value_desc": "value DESC", "value_asc": "value ASC", "key": gsql}.get(sort, "value DESC")
        group_count = query(
            f"SELECT COUNT(*) AS n FROM (SELECT 1 FROM {tbl} WHERE {where_sql} GROUP BY {gsql})", params)[0]["n"]
        items = query(
            f"SELECT {gsql}, {agg} AS value FROM {tbl} WHERE {where_sql} GROUP BY {gsql} "
            f"ORDER BY {order}, {gsql} LIMIT {limit}", params)
    else:
        group_count, items = 1, [{"value": total}]

    return {
        "table": table,
        "measure": f"sum({metric})" if metric else "count(rows)",
        "filters": applied,
        "group_by": group_by,
        "total": total,
        "group_count": group_count,
        "rows": items,
        "truncated": group_count > limit,
    }


def find_values(table, column, query):
    if table not in METRIC or column not in columns(table):
        return {"error": f"unknown table/column {table}.{column}"}
    real = distinct(table, column)
    if not query:
        return {"column": column, "count": len(real), "values": real[:100], "truncated": len(real) > 100}
    q = _norm(query)
    hits = [v for v in real if q and q in _norm(v)]
    hits += [v for v in _close(query, real, n=10) if v not in hits]
    return {"column": column, "query": query, "matches": hits[:20]}


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos, ast.Mod: operator.mod}
_FUNCS = {"round": round, "abs": abs, "min": min, "max": max}


def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
        return _FUNCS[node.func.id](*[_eval(a) for a in node.args])
    raise ValueError("only numbers, + - * / ** %, round/abs/min/max are allowed")


def calculate(expression):
    try:
        return {"expression": expression, "result": _eval(ast.parse(expression, mode="eval").body)}
    except (ValueError, SyntaxError, ZeroDivisionError, TypeError) as e:
        return {"error": str(e)}


HANDLERS = {"aggregate": aggregate, "find_values": find_values, "calculate": calculate}
HANDLERS.update(complaints.HANDLERS)


def run_tool(name, args):
    if name not in HANDLERS:
        return {"error": f"unknown tool {name}"}
    try:
        return HANDLERS[name](**args)
    except (TypeError, KeyError) as e:
        return {"error": f"bad arguments: {e}"}


_YEARS = bool(meta()["years"])
_AGGREGATE_DESC = (
    "Filter one table and count or sum it, optionally grouped. Use for EVERY number in an answer. "
    + ", ".join(f"{t} -> sum({m})" if m else f"{t} -> number of rows" for t, m in METRIC.items()) + ". "
    "Fact tables already include the organization/school columns, so no joins are needed. "
    + ("Always filter academic_year on tables that have it unless the user wants all years. " if _YEARS else "")
    + "group_by=[] returns one total. If a filter value is not found you get did_you_mean suggestions."
)

TOOL_DEFS = [
    {
        "name": "aggregate",
        "description": _AGGREGATE_DESC,
        "strict": True,
        "input_schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["table", "filters", "group_by", "sort", "limit"],
            "properties": {
                "table": {"type": "string", "enum": TABLES},
                "filters": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["column", "op", "values"],
                        "properties": {
                            "column": {"type": "string", "enum": ALL_COLUMNS},
                            "op": {"type": "string", "enum": ["in", "not_in"]},
                            "values": {"type": "array", "items": {"type": "string"}},
                        },
                    },
                },
                "group_by": {"type": "array", "items": {"type": "string", "enum": ALL_COLUMNS}},
                "sort": {"type": "string", "enum": ["value_desc", "value_asc", "key"]},
                "limit": {"type": "integer", "description": "max groups returned, 1-200"},
            },
        },
    },
    {
        "name": "find_values",
        "description": (
            "Look up the real values of a column, e.g. to resolve a misspelled or Latin-typed place or school name "
            "(query='bayanzurh'), or list all values (query=''). Use before filtering when unsure of the exact spelling."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["table", "column", "query"],
            "properties": {
                "table": {"type": "string", "enum": TABLES},
                "column": {"type": "string", "enum": ALL_COLUMNS},
                "query": {"type": "string"},
            },
        },
    },
    {
        "name": "calculate",
        "description": "Exact arithmetic. Use for every percentage, ratio, difference or average, e.g. 'round((285096-282011)/282011*100, 1)'.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["expression"],
            "properties": {"expression": {"type": "string"}},
        },
    },
]
TOOL_DEFS += complaints.tool_defs()      # only when the DuckDB file has a `complaints` table
