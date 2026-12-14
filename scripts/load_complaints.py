"""Load the yearly complaint Excel (one sheet per year) into Oracle, masked.

  # 1. ALWAYS first: dry run, nothing is written. Prints masked rows + words to check, on THIS screen only.
  .venv/bin/python scripts/load_complaints.py ~/secure/gomdol.xlsx --dry-run 50
  # 2. Write into the DBA's ESIS.CMP_* tables (loader account with INSERT on them):
  ORACLE_USER=... ORACLE_PASSWORD=... ORACLE_DSN=... \\
  .venv/bin/python scripts/load_complaints.py ~/secure/gomdol.xlsx --commit

Expected sheet layout (2023 sheet): a header row with "Тэргүүн, товч утга" | "Бичгийн төрөл" | "Тэмдэглэл".
Blank / coloured separator rows, junk rows and exact duplicates are skipped and counted.

Rules: the Excel file stays outside the repo; real text never goes to logs, git or any external service.
Tables (DBA design, schema ESIS by default, --schema to change):
  masked, chatbot-safe : CMP_CASES (subject/note masked), CMP_CASE_CHUNKS (search pieces), CMP_CASE_LABELS
  real, restricted     : CMP_RAW_IMPORTS (original row as JSON), CMP_CASE_TEXTS (original text), CMP_MASK_MAPS
  run log              : CMP_JOB_LOGS job 'LOAD_EXCEL' (shows in VW_CMP_LOAD_STATUS)
Already-loaded rows (same ROW_HASH) are skipped, so the same file can be loaded again safely.
Embeddings (CMP_CHUNK_EMBEDDINGS, bge-m3) are a separate step.
Needs: pip install -r requirements-ingest.txt (openpyxl, oracledb).
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.privacy.mask import (MASKER_VERSION, Masker, clean_name_list, find_leaks,  # noqa: E402
                              load_name_list, suspicious_words)

REPO = Path(__file__).resolve().parents[1]                    # the backend git repo
HEAD = {"subject": "тэргүү",   # header is written "Тэргүү, товч утга"
        "type": "төрөл", "note": "тэмдэглэл",
        "date": "огноо", "number": "дугаар"}            # date / number are optional (not in the 2023 sheet)
# lookup_code -> meaning, as in the DBA's CMP_LOOKUP_VALUES (CMP_LETTER_TYPE). Unknown types go to OTHER ("Бусад");
# CMP_ADD_LETTER_TYPE + CMP_RETYPE_OTHER move them later.
TYPES = {"GOMDOL": "Гомдол", "ORGODOL": "Өргөдөл", "HUSELT": "Хүсэлт", "SANAL": "Санал", "MEDEELEL": "Мэдээлэл",
         "OTHER": "Бусад"}
MIN_SUBJECT = 10          # shorter subject with no type = junk ("гарт нь" ...)
# the summary table at the bottom of each sheet: "Хугацаа | Шийдвэрлэлт", "хэтэрсэн | -ийн хувь", then numbers
STATS_ROW = re.compile(r"^\s*(?:[\d.,%\s]+|шийдвэрлэлт|-ийн хувь)\s*$", re.I)
CHUNK_CHARS = 1200        # CMP_CASE_CHUNKS.TEXT_MASKED is VARCHAR2(4000 bytes); Cyrillic = 2 bytes a letter


def type_code(raw: str, lookup: dict[str, str] | None = None) -> str:
    """Excel 'Бичгийн төрөл' -> lookup code. lookup = {lower meaning or tag: code} from the DB."""
    r = (raw or "").strip().lower()
    table = lookup or {v.lower(): k for k, v in TYPES.items() if k != "OTHER"}
    return table.get(r, "OTHER")


def row_hash(sheet: str, subject: str, type_raw: str, note: str) -> str:
    """Same complaint row = same hash (CMP_RAW_IMPORTS.ROW_HASH / CMP_CASES.DEDUPE_HASH are unique)."""
    return hashlib.sha256("\x1f".join((sheet, subject, type_raw, note)).encode("utf-8")).hexdigest()


def chunks(text: str, size: int = CHUNK_CHARS) -> list[str]:
    """Split masked text into pieces at sentence ends, each under `size` letters."""
    out, cur = [], ""
    for sent in re.split(r"(?<=[.!?\n])\s+", text.strip()):
        while len(sent) > size:
            out.append(sent[:size]); sent = sent[size:]
        if len(cur) + len(sent) + 1 > size and cur:
            out.append(cur); cur = ""
        cur = f"{cur} {sent}".strip()
    if cur:
        out.append(cur)
    return out


def find_header(ws, scan=15, depth=3):
    """(last header row, column indexes) or None. The header may span up to `depth` rows
    ("Бичгийн" over "төрөл", "Тэмдэглэл" a row lower), so the rows are joined column by column."""
    top = [[str(c or "").strip().lower() for c in row]
           for row in ws.iter_rows(min_row=1, max_row=scan, values_only=True)]
    for r in range(len(top)):
        if not any(word in c for c in top[r] for word in HEAD.values()):
            continue                                   # start the window on a row that has a header word
        window = top[r:r + depth]
        width = max(map(len, window))
        cells = [" ".join(row[i] for row in window if i < len(row)) for i in range(width)]
        cols = {k: next((i for i, c in enumerate(cells) if word in c), None) for k, word in HEAD.items()}
        if cols["subject"] is not None and cols["type"] is not None:
            last = max(r + j for j, row in enumerate(window)
                       if any(word in c for c in row for word in HEAD.values()))
            return last + 1, cols
    return None


def parse_date(v) -> dt.date | None:
    """Excel date cell or text like 2023-01-05 / 2023.01.05 / 2023/1/5."""
    if isinstance(v, dt.datetime):
        return v.date()
    if isinstance(v, dt.date):
        return v
    m = re.search(r"(20\d\d)[.\-/](\d{1,2})[.\-/](\d{1,2})", str(v or ""))
    if m:
        try:
            return dt.date(*map(int, m.groups()))
        except ValueError:
            return None
    return None


def read_rows(path: Path):
    """Yield (sheet, row_no, year, subject, type_raw, note, date, number) for every data row."""
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    for ws in wb.worksheets:
        h = find_header(ws)
        if not h:
            print(f"  sheet {ws.title!r}: no header with 'Тэргүүн' and 'Бичгийн төрөл', skipped")
            continue
        hr, cols = h
        year = int(m.group()) if (m := re.search(r"20\d\d", ws.title)) else None
        for r, row in enumerate(ws.iter_rows(min_row=hr + 1, values_only=True), start=hr + 1):
            get = lambda k: str(row[cols[k]]).strip() if cols[k] is not None and cols[k] < len(row) and row[cols[k]] is not None else ""
            date = parse_date(row[cols["date"]]) if cols["date"] is not None and cols["date"] < len(row) else None
            yield ws.title, r, year, get("subject"), get("type"), get("note"), date, get("number")[:120]


def prepare(path: Path, given_names: set[str]):
    rows, skipped = [], Counter()
    seen = set()
    raw = list(read_rows(path))
    names = clean_name_list(given_names, [r[3] + " " + r[5] for r in raw])
    for sheet, row_no, year, subject, type_raw, note, date, number in raw:
        if not subject and not note:
            skipped["blank"] += 1
            continue
        if len(subject) < MIN_SUBJECT and not type_raw:
            skipped["junk"] += 1
            continue
        if STATS_ROW.match(type_raw) or STATS_ROW.match(subject):   # summary table under each sheet
            skipped["stats"] += 1
            continue
        key = (sheet, subject, type_raw, note)
        if key in seen:
            skipped["duplicate"] += 1
            continue
        seen.add(key)
        m = Masker(names)                         # one Masker per complaint: subject + note share placeholders
        subj, nt = m.mask(subject).text, m.mask(note).text
        leaks = sorted(set(find_leaks(subj, names) + find_leaks(nt, names)))
        rows.append({"sheet": sheet, "row_no": row_no, "year": year or (date.year if date else None),
                     "date": date, "number": m.mask(number).text or None, "type": type_code(type_raw),
                     "type_raw": type_raw[:200], "subject": subj, "note": nt, "mapping": m.mapping,
                     "hash": row_hash(sheet, subject, type_raw, note),
                     "orig": {"subject": subject, "type": type_raw, "note": note},
                     "counts": dict(Counter(p[1:].split("_")[0] for p in m.mapping)), "leaks": leaks})
    return rows, skipped, len(raw)


def report(rows, skipped, n_read, show: int):
    ok = [r for r in rows if not r["leaks"]]
    print(f"\nread {n_read} rows | to load {len(ok)} | blocked (leak re-check) {len(rows) - len(ok)} | "
          f"skipped {dict(skipped)}")
    print("types:", {TYPES[k]: n for k, n in Counter(r["type"] for r in rows).items()})
    print("masked:", dict(sum((Counter(r["counts"]) for r in rows), Counter())))
    print("types not in the list (go to Бусад):", Counter(r["type_raw"] for r in rows if r["type"] == "OTHER").most_common(10))
    sus = Counter(w for r in rows for w in suspicious_words(r["subject"] + "\n" + r["note"]))
    print("\nCHECK BY HAND: capitalised mid-sentence words NOT masked (names among them = add a rule):")
    print("  ", ", ".join(f"{w}×{n}" for w, n in sus.most_common(60)) or "-")
    for r in rows[:show]:
        print(f"\n--- {r['sheet']} row {r['row_no']} [{TYPES[r['type']]}] {r['counts']}{' LEAK ' + str(r['leaks']) if r['leaks'] else ''}")
        print("   ", r["subject"])
        if r["note"]:
            print("    note:", r["note"])


def connect():
    import oracledb
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[1] / ".env.oracle")   # gitignored; real env vars win
    missing = [v for v in ("ORACLE_USER", "ORACLE_PASSWORD", "ORACLE_DSN") if not os.getenv(v)]
    if missing:
        raise SystemExit(f"set environment variables: {missing}")
    return oracledb.connect(user=os.environ["ORACLE_USER"], password=os.environ["ORACLE_PASSWORD"],
                            dsn=os.environ["ORACLE_DSN"])


TABLES = ("CMP_CASES", "CMP_CASE_TEXTS", "CMP_RAW_IMPORTS", "CMP_MASK_MAPS", "CMP_CASE_CHUNKS", "CMP_CASE_LABELS",
          "CMP_JOB_LOGS", "CMP_LOOKUP_VALUES")

SQL = {
    "exists": "SELECT 1 FROM {s}.VW_CMP_RAW_IMPORT_HASHES WHERE row_hash = :h",   # loader cannot read real rows
    "case": """INSERT INTO {s}.CMP_CASES (letter_type_id, raw_letter_type, letter_number, received_date,
               subject_masked, note_masked, extra_masked, source_file_name, dedupe_hash, mask_version)
               VALUES (:tid, :traw, :num, :rdate, :subj, :note, :extra, :src, :h, :ver) RETURNING case_id INTO :id""",
    # the id comes from the sequence first: RETURNING would need SELECT on this real-value table
    "raw_id": "SELECT {s}.row_id_s.NEXTVAL FROM dual",
    "raw": """INSERT INTO {s}.CMP_RAW_IMPORTS (raw_import_id, source_file_name, sheet_name, source_row_number,
              row_hash, raw_json, import_status, error_message, case_id)
              VALUES (:rid, :src, :sheet, :row_no, :h, :js, :st, :err, :cid)""",
    "text": """INSERT INTO {s}.CMP_CASE_TEXTS (case_id, raw_import_id, subject_text, note_text)
               VALUES (:cid, :rid, :subj, :note)""",
    "map": "INSERT INTO {s}.CMP_MASK_MAPS (case_id, placeholder, real_value) VALUES (:1, :2, :3)",
    "chunk": "INSERT INTO {s}.CMP_CASE_CHUNKS (case_id, field_code, chunk_number, text_masked) VALUES (:1, :2, :3, :4)",
    # same row as CMP_SET_LABEL would write; that procedure COMMITs inside, so the loader cannot call it
    "label": """INSERT INTO {s}.CMP_CASE_LABELS (case_id, lookup_value_id, lookup_type, label_source)
                VALUES (:1, :2, 'CMP_LETTER_TYPE', 'EXCEL')""",
    "log_start": "INSERT INTO {s}.CMP_JOB_LOGS (job_name) VALUES ('LOAD_EXCEL') RETURNING log_id INTO :id",
    "log_end": """UPDATE {s}.CMP_JOB_LOGS SET end_date = SYSTIMESTAMP, rows_read = :rd, rows_loaded = :ld,
                  rows_error = :er, message = :msg WHERE log_id = :id""",
}


def letter_types(cur, schema: str) -> tuple[dict[str, int], dict[str, str]]:
    """code -> lookup_value_id, and {lower meaning or tag: code} for matching the Excel spelling."""
    ids, match = {}, {}
    for vid, code, meaning, tag in cur.execute(
            f"""SELECT lookup_value_id, lookup_code, meaning, tag FROM {schema}.CMP_LOOKUP_VALUES
                WHERE lookup_type = 'CMP_LETTER_TYPE' AND status = 'A'
                  AND TRUNC(SYSDATE) BETWEEN effective_start_date AND effective_end_date"""):
        ids[code] = vid
        for w in [meaning or ""] + (tag or "").split(";"):
            if w.strip() and code != "OTHER":
                match[w.strip().lower()] = code
    if "OTHER" not in ids:
        raise SystemExit("CMP_LOOKUP_VALUES has no active OTHER letter type")
    return ids, match


def check_tables(cur, schema: str):
    have = {t for (t,) in cur.execute(
        f"SELECT table_name FROM all_tables WHERE owner = :o AND table_name IN ({','.join("'" + t + "'" for t in TABLES)})",
        [schema])}
    if set(TABLES) - have:
        raise SystemExit(f"tables missing or not granted to {os.environ['ORACLE_USER']}: "
                         f"{sorted(set(TABLES) - have)} in schema {schema}")


def validate(schema: str):
    """Parse every statement on the server without running it: catches wrong column names, no writes."""
    con = connect()
    cur = con.cursor()
    check_tables(cur, schema)
    bad = 0
    for name, sql in SQL.items():
        try:
            cur.parse(sql.format(s=schema))
            print(f"  ok    {name}")
        except Exception as e:
            bad += 1
            print(f"  FAIL  {name}: {str(e).splitlines()[0]}")
    print("nothing written;", "all loader statements parse" if not bad else f"{bad} statement(s) fail")
    raise SystemExit(1 if bad else 0)


def commit(path: Path, rows, skipped, n_read, schema: str):
    import oracledb
    con = connect()
    cur = con.cursor()
    check_tables(cur, schema)
    ids, match = letter_types(cur, schema)
    q = {k: v.format(s=schema) for k, v in SQL.items()}
    new_id = cur.var(oracledb.NUMBER)
    cur.execute(q["log_start"], id=new_id)
    log_id = int(new_id.getvalue()[0])
    con.commit()                                   # the run shows in VW_CMP_LOAD_STATUS even if it fails

    src = path.name
    loaded = blocked = already = 0
    try:
        for r in rows:
            if cur.execute(q["exists"], h=r["hash"]).fetchone():
                already += 1
                continue
            js = json.dumps({"sheet": r["sheet"], "row": r["row_no"], **r["orig"]}, ensure_ascii=False)
            if r["leaks"]:                         # keep the original (restricted table) for a person to fix
                cur.execute(q["raw"], rid=cur.execute(q["raw_id"]).fetchone()[0], src=src, sheet=r["sheet"],
                            row_no=r["row_no"], h=r["hash"], js=js, st="ERROR",
                            err="mask re-check found: " + ",".join(r["leaks"]), cid=None)
                blocked += 1
                continue
            code = match.get(r["orig"]["type"].strip().lower(), "OTHER")
            extra = json.dumps({"sheet_year": r["year"]}) if r["year"] else None   # year of the sheet, no PII
            cur.execute(q["case"], tid=ids[code], traw=r["type_raw"] or None, num=r["number"], rdate=r["date"],
                        subj=r["subject"], note=r["note"] or None, extra=extra, src=src, h=r["hash"],
                        ver=MASKER_VERSION, id=new_id)
            cid = int(new_id.getvalue()[0])
            rid = int(cur.execute(q["raw_id"]).fetchone()[0])
            cur.execute(q["raw"], rid=rid, src=src, sheet=r["sheet"], row_no=r["row_no"], h=r["hash"], js=js,
                        st="DONE", err=None, cid=cid)
            cur.execute(q["text"], cid=cid, rid=rid, subj=r["orig"]["subject"], note=r["orig"]["note"] or None)
            if r["mapping"]:
                cur.executemany(q["map"], [[cid, ph, real[:400]] for ph, real in r["mapping"].items()])
            pieces = [[cid, "SUBJECT", i, c] for i, c in enumerate(chunks(r["subject"]), start=1)]
            pieces += [[cid, "NOTE", i, c] for i, c in enumerate(chunks(r["note"]), start=1)]
            if pieces:
                cur.executemany(q["chunk"], pieces)
            cur.execute(q["label"], [cid, ids[code]])
            loaded += 1
        cur.execute(q["log_end"], rd=n_read, ld=loaded, er=blocked, id=log_id,
                    msg=f"file={src} loaded={loaded} already={already} blocked={blocked} "
                        f"skipped={sum(skipped.values())} mask={MASKER_VERSION}")
        con.commit()                               # one transaction: all rows of the file or none
    except Exception as e:
        con.rollback()
        cur.execute(q["log_end"], rd=n_read, ld=0, er=1, id=log_id, msg=f"ERROR {type(e).__name__}"[:4000])
        con.commit()
        raise
    print(f"\ncommitted: {loaded} new, {already} already loaded, {blocked} blocked (see CMP_RAW_IMPORTS ERROR), "
          f"masker {MASKER_VERSION}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("xlsx", type=Path, nargs="?")
    p.add_argument("--dry-run", type=int, metavar="N", default=None, help="print N masked rows, write nothing")
    p.add_argument("--commit", action="store_true", help="write to Oracle (run a dry run first)")
    p.add_argument("--names", type=Path, help="optional given-name list, one per line (server only)")
    p.add_argument("--schema", default=os.getenv("CMP_SCHEMA", "ESIS"), help="owner of the CMP_* tables")
    p.add_argument("--check-sql", action="store_true", help="parse the loader SQL on the server, write nothing")
    a = p.parse_args()
    if a.check_sql:
        return validate(a.schema.upper())
    path = a.xlsx.expanduser().resolve()
    if REPO in path.parents:
        raise SystemExit("keep the real Excel outside the repo (it must never be committed)")
    rows, skipped, n_read = prepare(path, load_name_list(a.names))
    report(rows, skipped, n_read, a.dry_run if a.dry_run is not None else (0 if a.commit else 20))
    if a.commit:
        commit(path, rows, skipped, n_read, a.schema.upper())
    else:
        print("\ndry run: nothing written. Add --commit to load.")


if __name__ == "__main__":
    main()
