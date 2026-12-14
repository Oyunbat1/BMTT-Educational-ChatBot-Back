"""Measure the masker on hand-labelled complaints: the "leak = 0" check before production.

Labelled file (JSONL, kept OUTSIDE the repo, never shared), one complaint per line:
  {"text": "…full complaint text…", "pii": ["Болд", "99112233"], "keep": ["Дархан"]}
    pii  = every personal value a person found in the text (names as written, phones, RD …)
    keep = optional words that must NOT be masked (places, organisations)

  .venv/bin/python scripts/mask_eval.py ~/secure/labelled_200.jsonl          # numbers only
  .venv/bin/python scripts/mask_eval.py ~/secure/labelled_200.jsonl --show   # + the misses, on this screen only

Goal from the plan: 0 leaked values on 200 real complaints, over-masking low enough to keep text readable.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.privacy.mask import mask_text  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("jsonl", type=Path)
    p.add_argument("--show", action="store_true", help="print missed values (local screen only)")
    a = p.parse_args()
    total = leaked = keep_total = over = 0
    rows_leaking = 0
    for i, line in enumerate(a.jsonl.expanduser().read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        item = json.loads(line)
        masked = mask_text(item["text"]).text
        miss = [v for v in item.get("pii", []) if v and v in masked]
        kept_bad = [w for w in item.get("keep", []) if w and w not in masked]
        total += len(item.get("pii", []))
        leaked += len(miss)
        keep_total += len(item.get("keep", []))
        over += len(kept_bad)
        rows_leaking += bool(miss)
        if a.show and (miss or kept_bad):
            print(f"row {i}: leaked {miss} over-masked {kept_bad}\n    {masked}")
    print(f"\npersonal values: {total} | leaked: {leaked} | recall: {(1 - leaked / total) * 100 if total else 100:.1f}% "
          f"| complaints with a leak: {rows_leaking}")
    print(f"keep words: {keep_total} | wrongly masked: {over}")
    sys.exit(1 if leaked else 0)


if __name__ == "__main__":
    main()
