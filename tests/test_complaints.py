"""Complaint tools on the made-up complaints in data/bmtt.duckdb (scripts/ingest_complaints.py --fake).

Run (from backend/):  .venv/bin/python -m unittest discover -s tests -v
"""
import json
import os
import unittest

from app import complaints
from app.privacy import Restorer
from app.tools import TOOL_DEFS, run_tool


@unittest.skipUnless(complaints.available(), "no complaints table: run scripts/ingest_complaints.py --fake")
class ComplaintToolTest(unittest.TestCase):
    def setUp(self):                                    # a complaint handler: may read the (masked) text
        self.token = complaints.FULL_TEXT.set(True)

    def tearDown(self):
        complaints.FULL_TEXT.reset(self.token)

    def test_tools_registered(self):
        names = [t["name"] for t in TOOL_DEFS]
        self.assertIn("complaint_stats", names)
        self.assertIn("search_complaints", names)

    def test_stats_total_matches_groups(self):
        out = run_tool("complaint_stats", {"group_by": ["type"], "types": [], "years": []})
        self.assertEqual(out["total"], sum(g["count"] for g in out["groups"]))
        self.assertEqual(out["total"], complaints.info()["total"])

    def test_stats_filters(self):
        out = run_tool("complaint_stats", {"group_by": ["year"], "types": ["Гомдол"], "years": []})
        self.assertTrue(all(g["count"] > 0 for g in out["groups"]))
        self.assertIn("error", run_tool("complaint_stats", {"group_by": ["school"], "types": [], "years": []}))

    def test_search_finds_topic_through_case_endings(self):
        out = run_tool("search_complaints", {"query": "цалин нэмэгдэл", "types": [], "years": [], "limit": 5})
        self.assertIn("Цалингийн", out["matches"][0]["subject"])

    def test_similar_case_for_a_whole_new_complaint(self):
        new = "Манай хүүгийн ангийн багш [ИРГЭН_1] дүнг буруу тавьсан, засуулмаар байна."
        out = run_tool("search_complaints", {"query": new, "types": [], "years": [], "limit": 3})
        self.assertIn("дүнг", out["matches"][0]["subject"])

    def test_clip_keeps_placeholders_whole(self):
        from app.complaints import clip
        text = "үг " * 150 + "[ИРГЭН-1] төгсгөл"
        out = clip(text, 400)
        self.assertLessEqual(len(out), 402)
        self.assertTrue(out.endswith(" …"))
        self.assertNotIn("[ИРГЭН-1", out.replace("[ИРГЭН-1]", ""))   # whole or not at all
        self.assertEqual(clip("богино"), "богино")

    def test_limit_capped(self):
        out = run_tool("search_complaints", {"query": "", "types": [], "years": [], "limit": 99})
        self.assertEqual(len(out["matches"]), 20)

    def test_welcome_mentions_complaints(self):
        w = complaints.welcome({"examples": ["a", "b", "c"], "welcome_note": "Бодит өгөгдөл: ажилтны бүртгэл. Өөр зүйл."})
        self.assertIn("гомдол", w["examples"][1])
        self.assertIn("гомдол", w["examples"][3])
        self.assertIn("ажилтны бүртгэл, ", w["welcome_note"])
        self.assertNotIn("welcome_note", complaints.welcome({"examples": []}))   # mock: frontend keeps its warning

    def test_filters_and_limit(self):
        out = run_tool("search_complaints", {"query": "", "types": ["Санал"], "years": [2023], "limit": 2})
        self.assertLessEqual(len(out["matches"]), 2)
        self.assertTrue(all(m["type"] == "Санал" and m["year"] == 2023 for m in out["matches"]))

    def test_stored_placeholders_never_restored_as_chat_names(self):
        out = run_tool("search_complaints", {"query": "багш дүн", "types": [], "years": [], "limit": 10})
        text = " ".join(m["subject"] for m in out["matches"])
        self.assertNotIn("[ИРГЭН_", text)
        self.assertIn("[ИРГЭН-", text)
        r = Restorer({"[ИРГЭН_1]": "Батсүх"})
        self.assertNotIn("Батсүх", r.feed(text) + r.flush())


class TermsTest(unittest.TestCase):
    def test_stems_meet(self):
        self.assertEqual(complaints.terms("цалингийн"), complaints.terms("цалин"))
        self.assertEqual(complaints.terms("сургуулийн"), complaints.terms("сургууль"))
        self.assertEqual(complaints.terms("тухай [ИРГЭН_1] гомдол"), [])


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(complaints.available(), "no complaints table: run scripts/ingest_complaints.py --fake")
class AccessTest(unittest.TestCase):
    def test_other_users_get_counts_only(self):
        out = run_tool("search_complaints", {"query": "багш дүн", "types": [], "years": [], "limit": 10})
        self.assertNotIn("matches", out)
        self.assertEqual(sum(out["by_type"].values()), out["matched"])
        self.assertNotIn("subject", json.dumps(out, ensure_ascii=False))

    def test_handlers_from_env(self):
        old = os.environ.get(complaints.HANDLERS_ENV)
        try:
            os.environ[complaints.HANDLERS_ENV] = "gomdol1, gomdol2"
            self.assertTrue(complaints.can_read_text("gomdol2"))
            self.assertFalse(complaints.can_read_text("bmtt"))
            self.assertFalse(complaints.can_read_text(""))
            os.environ[complaints.HANDLERS_ENV] = "*"
            self.assertTrue(complaints.can_read_text("anyone"))
            del os.environ[complaints.HANDLERS_ENV]
            self.assertFalse(complaints.can_read_text("gomdol1"))
        finally:
            if old is not None:
                os.environ[complaints.HANDLERS_ENV] = old
