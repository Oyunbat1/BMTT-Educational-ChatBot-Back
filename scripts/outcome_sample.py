"""Print a random sample of officer notes with their outcome label, to check the labelling rules by eye.

Run (from backend/), on your own machine only; the notes are printed to your terminal and nowhere else:
  DUCKDB_PATH=../data/bmtt_real.duckdb .venv/bin/python scripts/outcome_sample.py 50
  DUCKDB_PATH=../data/bmtt_real.duckdb .venv/bin/python scripts/outcome_sample.py 30 --label Тодорхойгүй

Mark each line right or wrong; a label that is wrong more than about 1 time in 10 needs a rule change in
app/complaints.py (_RULES).
"""
import argparse
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import complaints  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("n", type=int, nargs="?", default=50)
    p.add_argument("--label", choices=complaints.OUTCOMES, help="only notes with this label")
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()
    rows, *_ = complaints._index()
    print({k: v for k, v in Counter(r["outcome"] for r in rows).most_common()})
    pool = [r for r in rows if not a.label or r["outcome"] == a.label]
    for r in random.Random(a.seed).sample(pool, min(a.n, len(pool))):
        print(f"\n#{r['case_id']}  {r['outcome']}\n  {complaints.shown(r['note_masked'])[:300]}")


if __name__ == "__main__":
    main()
