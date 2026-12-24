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


class OutcomeTest(unittest.TestCase):
    """Made-up officer notes -> outcome label. No real note is used here."""
    CASES = [
        ("Сургуульд шилжүүлж, дүнг зассан.", complaints.RESOLVED),       # fixed beats forwarded
        ("Хяналтын газарт шилжүүлсэн.", complaints.FORWARDED),
        ("Шалгахад үндэслэлгүй.", complaints.DECLINED),
        ("Тэтгэлэг олгох боломжгүй тул тайлбар өгсөн.", complaints.DECLINED),   # declined beats explained
        ("Дараа оны төсөвт тусгахаар санал болгосон.", complaints.ACCEPTED),  # "болгосон" is not "олгосон"
        ("Судалж байна.", complaints.PENDING),
        ("Сургуулийн удирдлагад сануулга өгсөн.", complaints.ACTION),
        ("Иргэнтэй утсаар холбогдож тайлбар өгсөн.", complaints.EXPLAINED),
        ("Албан бичгээр хариу хүргүүлэв.", complaints.EXPLAINED),
        ("Онцгой байдлын газарт мэдэгдсэн.", complaints.FORWARDED),
        ("Нэмэлт сурах бичиг хүргүүлсэн.", complaints.RESOLVED),
        ("", complaints.UNKNOWN),
        ("-", complaints.UNKNOWN),
    ]

    def test_labels(self):
        for note, want in self.CASES:
            with self.subTest(note=note):
                self.assertEqual(complaints.outcome(note), want)

    def test_every_label_has_an_action_except_unknown(self):
        self.assertEqual(set(complaints.ACTIONS), set(complaints.OUTCOMES) - {complaints.UNKNOWN})

    def test_decision_counts_close_matches_only(self):
        F, R = complaints.FORWARDED, complaints.RESOLVED
        case = lambda i, o, score, shared=3: {"case_id": i, "outcome": o, "score": score, "terms_shared": shared}
        cases = [case(1, F, 8.0), case(2, F, 7.5), case(3, R, 1.0), case(4, R, 1.0), case(5, R, 0.9)]
        d = complaints.decision(cases, n_terms=4)
        self.assertEqual((d["outcome"], d["count"], d["of"], d["cases"]), (F, 2, 2, [1, 2]))
        self.assertEqual(d["action"], complaints.ACTIONS[F])
        self.assertEqual(d["basis"], "Өмнө ирсэн ижил төстэй бичиг 2, үүнээс 2 нь «Шилжүүлсэн».")

    def test_one_shared_word_is_not_a_similar_case(self):
        cases = [{"case_id": 1, "outcome": complaints.ACTION, "score": 5.0, "terms_shared": 1}]
        self.assertIsNone(complaints.decision(cases, n_terms=3))
        self.assertIsNotNone(complaints.decision(cases, n_terms=1))     # a one-word question needs one word

    def test_decision_tie_goes_to_the_better_match(self):
        cases = [{"case_id": 1, "outcome": complaints.DECLINED, "score": 5.0, "terms_shared": 2},
                 {"case_id": 2, "outcome": complaints.RESOLVED, "score": 4.0, "terms_shared": 2}]
        self.assertEqual(complaints.decision(cases, n_terms=2)["outcome"], complaints.DECLINED)

    def test_no_decision_without_known_outcomes(self):
        self.assertIsNone(complaints.decision([], n_terms=2))
        unknown = {"case_id": 1, "outcome": complaints.UNKNOWN, "score": 3.0, "terms_shared": 2}
        self.assertIsNone(complaints.decision([unknown], n_terms=2))


@unittest.skipUnless(complaints.available(), "no complaints table: run scripts/ingest_complaints.py --fake")
class SearchDecisionTest(unittest.TestCase):
    def setUp(self):
        self.token = complaints.FULL_TEXT.set(True)

    def tearDown(self):
        complaints.FULL_TEXT.reset(self.token)

    def test_search_returns_outcomes_and_decision(self):
        out = run_tool("search_complaints", {"query": "Элсэлтийн үед захирал мөнгө нэхсэн", "types": [],
                                             "years": [], "limit": 10})
        self.assertTrue(all(m["outcome"] in complaints.OUTCOMES for m in out["matches"]))
        self.assertEqual(out["decision"]["outcome"], complaints.FORWARDED)

    def test_no_decision_when_only_one_word_matches(self):
        out = run_tool("search_complaints", {"query": "Утаа ихтэй тул хичээлээ эрт амраах", "types": [],
                                             "years": [], "limit": 10})
        self.assertIsNone(out["decision"])
        self.assertEqual(out["no_decision"], complaints.NO_DECISION)

    def test_topic_count_is_letters_sharing_most_words(self):
        out = complaints.search_complaints("дүнг буруу бичсэн", [], [], 10)
        self.assertLess(out["similar"], out["matched"])
        self.assertTrue(all(m["terms_shared"] >= 2 for m in out["matches"][:out["similar"]]))
        self.assertNotIn("#", out["decision"]["basis"])

    def test_count_questions_get_the_count_hint(self):
        for q in ["Ойрын өдрүүдэд их хүйтэн болж байна. Өвлийн амралт наашлуулах хүсэлттэй холбоотой хэдэн гомдол байна вэ?",
                  "Oiriin odruuded ih huiten bolj baina. owliin amraltiig naashluulah huseltei holbootoi heden goldol baina we",
                  "Цалингийн талаар хэд өргөдөл ирсэн бэ"]:
            self.assertEqual(complaints.count_hint(q), complaints.COUNT_HINT, q)
        for q in ["Хэдэн багш байна вэ?", "Миний хүүгийн дүнг засуулж өгнө үү", "Хэдэрхийлэл гомдол"]:
            self.assertEqual(complaints.count_hint(q), "", q)

    def test_no_decision_for_a_plain_listing(self):
        out = run_tool("search_complaints", {"query": "", "types": [], "years": [], "limit": 3})
        self.assertIsNone(out["decision"])

    def test_counts_only_user_gets_outcome_counts_not_cases(self):
        complaints.FULL_TEXT.set(False)
        out = run_tool("search_complaints", {"query": "багш дүн", "types": [], "years": [], "limit": 10})
        self.assertIn("by_outcome", out)
        self.assertNotIn("matches", out)
        self.assertNotIn("decision", out)


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(complaints.available(), "no complaints table: run scripts/ingest_complaints.py --fake")
class AccessTest(unittest.TestCase):
    def test_other_users_get_counts_only(self):
        out = run_tool("search_complaints", {"query": "багш дүн", "types": [], "years": [], "limit": 10})
        self.assertNotIn("matches", out)
        self.assertEqual(sum(out["by_type"].values()), out["similar"])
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
