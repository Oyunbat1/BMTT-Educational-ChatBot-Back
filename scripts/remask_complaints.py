"""Mask the loaded complaints again, from the original texts, with a given-name list.

The first load masked names only after a cue word ("н.", "багш", "би" ...). A bare name ("төлөөлөл Батхүү утас ...")
stayed. This re-masks every active case from CMP_CASE_TEXTS with:
  - a given-name list (one name per line, e.g. distinct ESIS staff first names; kept OUTSIDE the repo), cleaned of
    names that are also ordinary lower-case words in the complaints,
  - keep words (place / school / job words from the chatbot DuckDB), never masked by the weak rules.

Needs an Oracle login that can READ CMP_CASE_TEXTS (the schema owner), via ORACLE_USER / ORACLE_PASSWORD / ORACLE_DSN.

  # dry run: counts only on screen; newly masked words go to a review file outside the repo
  .venv/bin/python scripts/remask_complaints.py --names ../data/given_names.txt \\
      --keep-duckdb ../data/bmtt_real.duckdb --review ../docs/remask_review.txt
  # write: one transaction; CMP_CASES masked columns, CMP_MASK_MAPS and CMP_CASE_CHUNKS are replaced per case
  ... --commit
Afterwards copy to the chatbot again: scripts/ingest_complaints.py ../data/bmtt_real.duckdb --from-oracle
"""
import argparse
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from app.privacy.mask import (LOWER_WORD_RE, MASKER_VERSION, ORG_KINDS, Masker, OrgMatcher,  # noqa: E402
                              clean_name_list, find_leaks, load_name_list, suspicious_words)
from load_complaints import REPO, chunks, connect  # noqa: E402

VERSION = f"{MASKER_VERSION}+names"          # CMP_CASES.MASK_VERSION is VARCHAR2(20)


ORG_TYPES = ("Цэцэрлэг", "Ерөнхий боловсролын сургууль", "Их, дээд сургууль", "Албан бус боловсролын байгууллага")


def keep_words(duckdb_path: Path) -> frozenset[str]:
    os.environ["DUCKDB_PATH"] = str(duckdb_path)
    from app.data import text_words
    return text_words()


def org_matcher(corpus: list[str]) -> OrgMatcher:
    """Institution names from the chatbot DuckDB (ESIS AGENT_ORG); words written lower-case 3+ times in the
    complaints are ordinary words, never an institution's name ("Тэгээд сургууль")."""
    from app.data import query
    orgs = [(r["org_name"], r["org_type_name"]) for r in
            query("SELECT org_name, org_type_name FROM orgs WHERE org_type_name IN (?, ?, ?, ?)", list(ORG_TYPES))]
    lower = Counter(w for t in corpus for w in LOWER_WORD_RE.findall(t))
    return OrgMatcher(orgs, {w for w, n in lower.items() if n >= 3})


def read_cases(cur, s: str):
    return cur.execute(f"""SELECT c.case_id, t.subject_text, t.note_text, c.subject_masked, c.note_masked
                             FROM {s}.CMP_CASES c JOIN {s}.CMP_CASE_TEXTS t ON t.case_id = c.case_id
                            WHERE c.status = 'A' ORDER BY c.case_id""").fetchall()


def remask(cases, names, keep, orgs=None):
    out = []
    for cid, subj, note, old_s, old_n in cases:
        m = Masker(names, keep, orgs)
        new_s, new_n = m.mask_all([subj or "", note or ""])
        leaks = sorted(set(find_leaks(new_s, names, keep, orgs) + find_leaks(new_n, names, keep, orgs)))
        out.append({"cid": int(cid), "subject": new_s, "note": new_n, "mapping": m.mapping, "leaks": leaks,
                    "old": f"{old_s or ''} {old_n or ''}", "changed": (new_s, new_n) != (old_s or "", old_n or "")})
    return out


def report(rows, keep, review: Path | None):
    kinds = lambda text: Counter(p.split("_")[0][1:] for p in __import__("re").findall(r"\[[А-ЯӨҮ]+_\d+\]", text))
    before = sum((kinds(r["old"]) for r in rows), Counter())
    after = sum((kinds(r["subject"] + " " + r["note"]) for r in rows), Counter())
    new_people = Counter()
    for r in rows:                              # names masked now that were plain text before
        for ph, real in r["mapping"].items():
            if ph.startswith("[ИРГЭН") and real.split(".")[-1] in r["old"]:
                new_people[real.split(".")[-1]] += 1
    left = Counter(w.lower() for r in rows for w in suspicious_words(r["subject"] + " " + r["note"], keep))
    print(f"cases {len(rows)} | changed {sum(r['changed'] for r in rows)} | leak re-check flags "
          f"{sum(1 for r in rows if r['leaks'])}")
    print(f"placeholders before {dict(before)}")
    print(f"placeholders after  {dict(after)}")
    print(f"newly masked person words: {len(new_people)} distinct, {sum(new_people.values())} times")
    print(f"capitalised mid-sentence words still plain: {len(left)} distinct, {sum(left.values())} times")
    orgs = Counter(real for r in rows for ph, real in r["mapping"].items() if ph[1:].split("_")[0] in ORG_KINDS)
    print(f"institutions masked: {len(orgs)} distinct, {sum(orgs.values())} times, in "
          f"{sum(1 for r in rows if any(ph[1:].split('_')[0] in ORG_KINDS for ph in r['mapping']))} cases")
    if review:
        review.write_text("NEWLY MASKED (should all be people; a place or office here = over-masking):\n"
                          + "\n".join(f"  {w} ×{n}" for w, n in new_people.most_common())
                          + "\n\nSTILL PLAIN (capitalised mid-sentence; a person here = still leaking):\n"
                          + "\n".join(f"  {w} ×{n}" for w, n in left.most_common())
                          + "\n\nINSTITUTIONS MASKED (an ordinary phrase here = over-masking):\n"
                          + "\n".join(f"  {w} ×{n}" for w, n in orgs.most_common()) + "\n", encoding="utf-8")
        review.chmod(0o600)
        print(f"review lists (real words, read locally only): {review}")


def commit(con, rows, s: str):
    cur = con.cursor()
    log_id = cur.var(int)
    cur.execute(f"INSERT INTO {s}.CMP_JOB_LOGS (job_name) VALUES ('REMASK') RETURNING log_id INTO :id", id=log_id)
    log_id = int(log_id.getvalue()[0])
    con.commit()
    try:
        todo = [r for r in rows if r["changed"]]
        ids = [[r["cid"]] for r in todo]
        cur.executemany(f"""UPDATE {s}.CMP_CASES SET subject_masked = :1, note_masked = :2, mask_version = :3,
                                   last_update_date = SYSTIMESTAMP WHERE case_id = :4""",
                        [[r["subject"], r["note"] or None, VERSION, r["cid"]] for r in todo])
        cur.executemany(f"DELETE FROM {s}.CMP_MASK_MAPS WHERE case_id = :1", ids)
        cur.executemany(f"DELETE FROM {s}.CMP_CASE_CHUNKS WHERE case_id = :1", ids)
        maps = [[r["cid"], ph, real[:400]] for r in todo for ph, real in r["mapping"].items()]
        if maps:
            cur.executemany(f"INSERT INTO {s}.CMP_MASK_MAPS (case_id, placeholder, real_value) VALUES (:1, :2, :3)", maps)
        pieces = []
        for r in todo:
            pieces += [[r["cid"], "SUBJECT", i, c] for i, c in enumerate(chunks(r["subject"]), start=1)]
            pieces += [[r["cid"], "NOTE", i, c] for i, c in enumerate(chunks(r["note"]), start=1)]
        cur.executemany(f"""INSERT INTO {s}.CMP_CASE_CHUNKS (case_id, field_code, chunk_number, text_masked)
                            VALUES (:1, :2, :3, :4)""", pieces)
        cur.execute(f"""UPDATE {s}.CMP_JOB_LOGS SET end_date = SYSTIMESTAMP, rows_read = :rd, rows_loaded = :ld,
                        message = :msg WHERE log_id = :id""",
                    rd=len(rows), ld=len(todo), msg=f"remask {VERSION}: {len(todo)} cases, {len(maps)} maps, "
                    f"{len(pieces)} chunks", id=log_id)
        con.commit()
        print(f"committed: {len(todo)} cases updated, {len(maps)} mask maps, {len(pieces)} chunks ({VERSION})")
    except Exception as e:
        con.rollback()
        cur.execute(f"UPDATE {s}.CMP_JOB_LOGS SET end_date = SYSTIMESTAMP, message = :m WHERE log_id = :id",
                    m=f"ERROR {str(e)[:3900]}", id=log_id)
        con.commit()
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--names", type=Path, required=True, help="given-name list, one per line (outside the repo)")
    p.add_argument("--keep-duckdb", type=Path, required=True, help="chatbot DuckDB with the org/place data")
    p.add_argument("--review", type=Path, help="write the newly-masked / still-plain word lists here")
    p.add_argument("--no-institutions", action="store_true", help="mask people only (the 2026-12-14 run)")
    p.add_argument("--commit", action="store_true")
    p.add_argument("--schema", default=os.getenv("CMP_SCHEMA", "ESIS"))
    a = p.parse_args()
    for path in (a.names, a.review):
        if path and REPO in path.expanduser().resolve().parents:
            raise SystemExit(f"{path} holds real names: keep it outside the repo")
    s = a.schema.upper()
    keep = keep_words(a.keep_duckdb.expanduser().resolve())
    import oracledb
    oracledb.defaults.fetch_lobs = False                 # CLOBs as str
    con = connect()
    cases = read_cases(con.cursor(), s)
    names = clean_name_list(load_name_list(a.names), [f"{c[1] or ''} {c[2] or ''}" for c in cases])
    orgs = None if a.no_institutions else org_matcher([f"{c[1] or ''} {c[2] or ''}" for c in cases])
    print(f"names {len(names)} (after removing ordinary words) | keep words {len(keep)} | "
          f"institution names {len(orgs.kind) if orgs else 'off'}")
    rows = remask(cases, names, keep, orgs)
    report(rows, keep, a.review.expanduser().resolve() if a.review else None)
    if a.commit:
        commit(con, rows, s)
    else:
        print("dry run: nothing written. Add --commit to write.")


if __name__ == "__main__":
    main()
