"""Copy the masked complaints into the chatbot's DuckDB file (table `complaints`).

The chatbot never connects to Oracle while chatting: like the staff/school data, complaints are copied into
DuckDB on each deploy. Only MASKED columns of CMP_CASES are copied; every row is checked again with
the masker and rows that still look personal are dropped.

Oracle login: ORACLE_USER / ORACLE_PASSWORD / ORACLE_DSN from the environment or the gitignored .env.oracle.
The chatbot account has SELECT on CMP_CASES + CMP_LOOKUP_VALUES (not on the view), so the query below is the
view's own SELECT (status 'A' only). It cannot read CMP_CASE_TEXTS / CMP_MASK_MAPS / CMP_RAW_IMPORTS.

  # real data (masked columns only) into the real DuckDB file, which lives OUTSIDE the repo:
  .venv/bin/python scripts/ingest_complaints.py ../data/bmtt_real.duckdb --from-oracle

  # made-up complaints for development and tests (safe to commit):
  .venv/bin/python scripts/ingest_complaints.py data/bmtt.duckdb --fake
"""
import argparse
import json
import os
import random
import sys
from pathlib import Path

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.privacy.mask import Masker, find_leaks  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
COLUMNS = ("case_id BIGINT PRIMARY KEY, type_code VARCHAR, type_name VARCHAR, year INTEGER, month VARCHAR, "
           "letter_number VARCHAR, subject_masked VARCHAR, note_masked VARCHAR")


def from_oracle(schema: str) -> list[tuple]:
    import oracledb
    from dotenv import load_dotenv
    load_dotenv(REPO / ".env.oracle")                    # gitignored; real env vars win
    missing = [v for v in ("ORACLE_USER", "ORACLE_PASSWORD", "ORACLE_DSN") if not os.getenv(v)]
    if missing:
        raise SystemExit(f"set environment variables: {missing}")
    oracledb.defaults.fetch_lobs = False                 # CLOBs come back as str
    con = oracledb.connect(user=os.environ["ORACLE_USER"], password=os.environ["ORACLE_PASSWORD"],
                           dsn=os.environ["ORACLE_DSN"])
    rows = []
    for cid, code, name, rdate, number, subj, note, extra in con.cursor().execute(
            f"""SELECT c.case_id, t.lookup_code, NVL(t.meaning, c.raw_letter_type), c.received_date,
                       c.letter_number, c.subject_masked, c.note_masked, c.extra_masked
                  FROM {schema}.CMP_CASES c
                  LEFT JOIN {schema}.CMP_LOOKUP_VALUES t ON t.lookup_value_id = c.letter_type_id
                 WHERE c.status = 'A'"""):    # = VW_CMP_CASES
        year = rdate.year if rdate else ((extra if isinstance(extra, dict) else json.loads(extra)).get("sheet_year") if extra else None)
        rows.append((int(cid), code or "OTHER", name or "Бусад", year,
                     rdate.strftime("%Y-%m") if rdate else None, number, subj or "", note or ""))
    return rows


# Made-up complaints: (type_code, text, note). Names, phones and numbers are invented, then masked like real data.
FAKE = [
    ("GOMDOL", "Багш Энхжин хүүхдийн дүнг андуурч бичсэн тухай. Миний утас 99112233.", "Сургуульд шилжүүлж, дүнг зассан."),
    ("GOMDOL", "Сургуулийн захирал Б.Ганзориг элсэлтийн үед 300 000 төгрөг нэхсэн тухай гомдол.", "Хяналтын газарт шилжүүлсэн."),
    ("GOMDOL", "Цэцэрлэгийн хоолны чанар муу, хүүхэд хордсон тухай.", "Эрүүл мэндийн байцаагч шалгаж, акт тавьсан."),
    ("GOMDOL", "Багш хүүхдийг ангиас гаргаж хичээлд суулгаагүй тухай гомдол.", "Сургуулийн удирдлагад сануулга өгсөн."),
    ("GOMDOL", "Дотуур байрны халаалт ажиллахгүй, хүйтэн байгаа тухай.", "Засвар хийгдсэн."),
    ("GOMDOL", "Ангийн багш н.Сараа хурлын мөнгө хураасан тухай гомдол.", "Шалгахад үндэслэлгүй."),
    ("GOMDOL", "Цалингийн нэмэгдэл олгоогүй тухай багшийн гомдол.", "Санхүүд шилжүүлж, нэмэгдлийг олгосон."),
    ("GOMDOL", "Сурагчийн дүнг ESIS-д оруулаагүй тул тэтгэлэгт хамрагдаагүй тухай.", "Дүнг оруулж, тэтгэлгийг олгосон."),
    ("ORGODOL", "Иргэн Дорж овогтой Нарангэрэл хүүгээ 5-р сургуульд шилжүүлэх тухай өргөдөл.", "Шилжүүлсэн."),
    ("ORGODOL", "Хөгжлийн бэрхшээлтэй хүүхдийн сургалтын төлбөрөөс чөлөөлөх тухай өргөдөл.", "Журмын дагуу чөлөөлсөн."),
    ("ORGODOL", "Багш Батбаяр ажлаас чөлөөлөгдсөн тул ажилд эгүүлэн авах тухай өргөдөл.", "Хуулийн хэлтэст шилжүүлсэн."),
    ("ORGODOL", "Оюутны тэтгэлэг дахин олгох тухай өргөдөл, утас 8811-4455.", "Тэтгэлгийн журмыг тайлбарлаж хариу өгсөн."),
    ("ORGODOL", "Дипломын хуулбар баталгаажуулж өгөх тухай өргөдөл.", "Баталгаажуулж өгсөн."),
    ("HUSELT", "Сумын сургуулийн спорт заалны засварт төсөв тусгах хүсэлт.", "Дараа оны төсөвт тусгахаар санал болгосон."),
    ("HUSELT", "Цэцэрлэгт нэмэлт бүлэг нээх хүсэлт, хүүхдийн тоо 60 давсан.", "Судалж байна."),
    ("HUSELT", "Багшийн сургалтын хөтөлбөрт хамруулах хүсэлт.", "Дараагийн сургалтад бүртгэсэн."),
    ("HUSELT", "Дотуур байрны орны тоог нэмэх хүсэлт.", "Төсөв хүлээгдэж байна."),
    ("HUSELT", "Сурах бичиг хүрэлцэхгүй байгаа тул нэмж нийлүүлэх хүсэлт.", "Нэмэлт сурах бичиг хүргүүлсэн."),
    ("SANAL", "Ерөнхий боловсролын сургуулийн хичээлийн хуваарийг 5 өдөр болгох санал.", "Бодлогын газарт уламжилсан."),
    ("SANAL", "Багш нарын ачааллыг бууруулах, нэг ангийн хүүхдийн тоог 30 болгох санал.", "Хүлээн авсан."),
    ("SANAL", "Сургуулийн автобусны үйлчилгээг сумдад нэмэх санал.", "Хүлээн авсан."),
    ("SANAL", "Тэтгэлгийн журамд хөдөөгийн оюутныг тусгах санал.", "Журмын төсөлд тусгасан."),
    ("MEDEELEL", "Сургуулийн байранд гал гарсан тухай мэдээлэл.", "Онцгой байдлын газарт мэдэгдсэн."),
    ("MEDEELEL", "Цэцэрлэгт улаанбурхан өвчин гарсан тухай мэдээлэл.", "Эрүүл мэндийн газартай хамтран арга хэмжээ авсан."),
    ("MEDEELEL", "Багш хүүхдийг зодсон тухай мэдээлэл, нэр нь Тулгаа гэдэг.", "Цагдаад шилжүүлсэн."),
    ("MEDEELEL", "Сургуулийн ойролцоо архи зардаг дэлгүүр байгаа тухай мэдээлэл.", "Нутгийн захиргаанд уламжилсан."),
    ("OTHER", "Хуучин сурах бичгийг хандивлах боломжийн талаар.", "Тайлбар өгсөн."),
    ("OTHER", "Яамны вэб сайтын холбоос ажиллахгүй байна.", "Засварласан."),
]
TYPE_NAMES = {"GOMDOL": "Гомдол", "ORGODOL": "Өргөдөл", "HUSELT": "Хүсэлт", "SANAL": "Санал", "MEDEELEL": "Мэдээлэл",
              "OTHER": "Бусад"}


def fake() -> list[tuple]:
    rnd = random.Random(7)
    rows = []
    for i, (code, text, note) in enumerate(FAKE * 2, start=1):   # each twice, in different years
        year = 2022 + i % 3
        m = Masker()
        rows.append((900000 + i, code, TYPE_NAMES[code], year, f"{year}-{rnd.randint(1, 12):02d}", f"{rnd.randint(1, 9)}/{i:03d}",
                     m.mask(text).text, m.mask(note).text))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("duckdb", type=Path, help="DuckDB file to add the `complaints` table to")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--from-oracle", action="store_true", help="copy masked rows (status A) from CMP_CASES")
    src.add_argument("--fake", action="store_true", help="made-up complaints (development and tests)")
    p.add_argument("--schema", default=os.getenv("CMP_SCHEMA", "ESIS"))
    a = p.parse_args()
    out = a.duckdb.expanduser().resolve()
    if a.from_oracle and REPO in out.parents:
        raise SystemExit("real complaints must go to a DuckDB file outside the repo (e.g. ../data/bmtt_real.duckdb)")
    if not out.exists():
        raise SystemExit(f"{out} not found: build the main data file first")

    rows = from_oracle(a.schema.upper()) if a.from_oracle else fake()
    # same place / school / job words the chat masker uses (from the org data in this DuckDB file), so a
    # place after a cue word ("багш Дархан аймгийн") is not taken for a leaked name
    os.environ["DUCKDB_PATH"] = str(out)
    from app import data
    keep = data.text_words()
    if data._con is not None:                           # read-only handle; the write below needs the file
        data._con.close()
        data._con = None
    clean = [r for r in rows if not find_leaks(r[6], None, keep) and not find_leaks(r[7], None, keep)]
    if not clean:                                        # never wipe the old copy with an empty load
        raise SystemExit(f"no complaints to copy ({len(rows)} read); {out} left unchanged")
    con = duckdb.connect(str(out))
    con.execute("DROP TABLE IF EXISTS complaints")
    con.execute(f"CREATE TABLE complaints ({COLUMNS})")
    con.executemany("INSERT INTO complaints VALUES (?, ?, ?, ?, ?, ?, ?, ?)", clean)
    con.close()
    print(f"complaints: {len(clean)} copied, {len(rows) - len(clean)} dropped by the leak re-check -> {out}")


if __name__ == "__main__":
    main()
