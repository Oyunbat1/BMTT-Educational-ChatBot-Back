"""Masking tests. All names, numbers and texts are made up; never put real complaint rows here.

Run (from backend/):  .venv/bin/python -m unittest discover -s tests -v
"""
import time
import unittest

from app.privacy import (LeakError, Masker, Restorer, clean_name_list, find_leaks, guard_for_llm, mask_messages,
                         mask_text, restore, suspicious_words)

# (text, values that must NOT survive masking)
FAKE = [
    ("Сургалтын албаны менежер Б.Ганзориг надаас 800 000 төгрөг нэхсэн. Миний утас 99112233, и-мэйл "
     "saraa.test@example.mn.", ["Ганзориг", "99112233", "saraa.test@example.mn"]),
    ("Би Дорж овогтой Нарангэрэл. Регистр УБ99012345. Энхжин гэдэг багш миний хүү Тэмүүлэнгийн дүнг андуурсан.",
     ["Дорж", "Нарангэрэл", "УБ99012345", "Энхжин", "Тэмүүлэн"]),
    ("Манай хүүхдийн ангийн багш н.Сараагаас асуухад хариу өгөөгүй. Холбоо барих: +976 8811-4455.",
     ["Сараа", "8811-4455"]),
    ("Ахлах ангийн сурагч Бат-Эрдэнэ болон түүний аав Хосбаяр нар ирсэн. Хосбаярын утас (99887766).",
     ["Бат-Эрдэнэ", "Хосбаяр", "99887766"]),
    ("Цалинг 5001234567 тоот дансанд шилжүүлнэ үү. Тэтгэлэг авах оюутан Номин-Эрдэнэ гэх.",
     ["5001234567", "Номин-Эрдэнэ"]),
    ("БЭ.Тулгаа захирлын тушаалаар ажлаас халагдсан. Регистр чп01234567.", ["Тулгаа", "чп01234567"]),
    ("Батын Болд надаас мөнгө авсан. Миний охин Солонго нэртэй.", ["Батын", "Болд", "Солонго"]),
    ("Миний ээж Оюунчимэг гэгч хүн өргөдөл өгсөн, утас 9511 2233.", ["Оюунчимэг", "9511 2233"]),
    ("Сайн байна уу, би Батсүх. Миний нэр Дэлгэрмаа биш.", ["Батсүх", "Дэлгэрмаа"]),
    ("Би Баянзүрх дүүрэгт амьдардаг.", []),
]

KEEP = [  # text that must come out unchanged
    "Монгол Улсын Засгийн газрын 2023-01-02-ны 6/03 тоот албан бичгийг Хотын 5-р сургуульд хүргүүлсэн.",
    "Цалин 5000-6000 хүнд очно. 7000 8000 сурагч хамрагдсан, 2022.12.31 хүртэл 1,100,000 төгрөг.",
    "А. Хавсралт нэмэх. Б. Хүсэлт. В. Шийдвэр гаргах.",
    "БШУЯ-ны 2023 оны тайланг ШУТИС-ийн хурлаар хэлэлцсэн.",
    "Сайн байна уу? Өнөөдөр хэдэн сургууль байна вэ?",
]


class LeakTest(unittest.TestCase):
    def test_planted_values_do_not_survive(self):
        for text, secrets in FAKE:
            r = mask_text(text)
            for s in secrets:
                self.assertNotIn(s, r.text, f"leak in: {r.text}")

    def test_restore_gives_back_the_original(self):
        for text, _ in FAKE:
            r = mask_text(text)
            self.assertEqual(restore(r.text, r.mapping), text)

    def test_no_over_masking(self):
        for text in KEEP:
            self.assertEqual(mask_text(text).text, text)

    def test_every_placeholder_maps_to_text_from_the_original(self):
        for text, _ in FAKE:
            for real in mask_text(text).mapping.values():
                self.assertIn(real.replace(".", "").replace(" ", ""), text.replace(".", "").replace(" ", ""))


class NameTest(unittest.TestCase):
    def test_case_ending_stays_outside(self):
        r = mask_text("Энхжин гэдэг багш. Багш Энхжинд сануулга өгсөн. Энхжингийн ажлыг шалга.")
        self.assertEqual(r.text, "[ИРГЭН_1] гэдэг багш. Багш [ИРГЭН_1]д сануулга өгсөн. [ИРГЭН_1]гийн ажлыг шалга.")
        self.assertEqual(r.mapping, {"[ИРГЭН_1]": "Энхжин"})

    def test_prefix_names_are_different_people(self):
        r = mask_text("Багш Бат болон багш Батбаяр хоёр маргалдсан.")
        self.assertEqual(r.text, "Багш [ИРГЭН_1] болон багш [ИРГЭН_2] хоёр маргалдсан.")

    def test_same_name_different_initials(self):
        r = mask_text("Б.Болд, Д.Болд хоёр өөр хүн.")
        self.assertEqual(len(r.mapping), 2)

    def test_found_once_masked_everywhere(self):
        r = mask_text("Сараад хэлсэн гэж иргэн Сараа бичжээ.")
        self.assertEqual(r.text, "[ИРГЭН_1]д хэлсэн гэж иргэн [ИРГЭН_1] бичжээ.")

    def test_one_masker_across_fields(self):
        m = Masker()
        a = m.mask("Багш Болормаа дүн андуурсан.").text
        b = m.mask("Болормаад сануулга өгөв.").text
        self.assertEqual((a, b), ("Багш [ИРГЭН_1] дүн андуурсан.", "[ИРГЭН_1]д сануулга өгөв."))

    def test_sender_column(self):
        m = Masker()
        m.add_known_name("Ганбат")
        self.assertEqual(m.mask("Ганбатын хүсэлт.").text, "[ИРГЭН_1]ын хүсэлт.")

    def test_given_name_list_skips_ordinary_words(self):
        names = {"сайхан", "сараа"}
        self.assertEqual(mask_text("Сайхан өдөр, сайхан сургууль.", names).text, "Сайхан өдөр, сайхан сургууль.")
        self.assertEqual(mask_text("Сараа надад хэлсэн.", names).text, "[ИРГЭН_1] надад хэлсэн.")

    def test_given_name_with_short_case_ending(self):
        names = {"батхүү", "сараа"}
        src = "Өчигдөр Батхүүд хэлсэн, Сараад ч хэлсэн."
        r = mask_text(src, names)
        self.assertNotIn("Батхүү", r.text)
        self.assertNotIn("Сараа", r.text)
        self.assertEqual(r.counts.get("ИРГЭН"), 2)
        self.assertEqual(restore(r.text, r.mapping), src)
        self.assertEqual(mask_text("Төлөөлөл Батхүү 99112233 дугаарт.", names).text,
                         "Төлөөлөл [ИРГЭН_1] [УТАС_1] дугаарт.")

    def test_foreign_city_is_not_a_listed_name(self):
        self.assertEqual(mask_text("Хүүхэд маань Бээжин хотод сурдаг.", {"бээжин"}).text,
                         "Хүүхэд маань Бээжин хотод сурдаг.")

    def test_person_found_late_is_masked_earlier_too(self):
        m = Masker()
        subj, note = m.mask_all(["Болд ирээгүй.", "Ангийн багш Болд утсаа авахгүй байна."])
        self.assertEqual(subj, "[ИРГЭН_1] ирээгүй.")
        self.assertEqual(note, "Ангийн багш [ИРГЭН_1] утсаа авахгүй байна.")

    def test_clean_name_list(self):
        self.assertEqual(clean_name_list({"мөнх", "сараа", "сургууль"}, ["мөнх хүчинтэй"]), {"сараа"})

    def test_keep_words_protect_places_but_not_found_people(self):
        keep = {"дархан", "уул"}
        self.assertEqual(mask_text("Дарханы Шарын гол сум", keep_words=keep | {"шарын", "гол"}).text,
                         "Дарханы Шарын гол сум")
        self.assertIn("[ИРГЭН_1]", mask_text("Багш Б.Дархан ирсэн. Дархан гэдэг.", keep_words=keep).text)

    def test_cue_before_org_is_not_a_person(self):
        t = "Миний хүүхэд Политехник коллежид сурдаг. Сурагч Дархан аймгийн сургуульд шилжсэн."
        self.assertEqual(mask_text(t).text, t)


class GuardTest(unittest.TestCase):
    def test_guard_masks(self):
        self.assertEqual(guard_for_llm("Сайн байна уу, миний утас 99112233"), "Сайн байна уу, миний утас [УТАС_1]")

    def test_find_leaks_reports_kinds_not_values(self):
        self.assertEqual(find_leaks("утас 99112233, Б.Болд"), ["УТАС", "ИРГЭН"])
        self.assertEqual(find_leaks("утас [УТАС_1], [ИРГЭН_1]"), [])

    def test_clean_org_text_not_blocked(self):
        for t in KEEP:
            guard_for_llm(t)

    def test_leak_error_carries_kinds(self):
        e = LeakError(["УТАС"])
        self.assertEqual(e.kinds, ["УТАС"])

    def test_mask_messages_keeps_numbering_across_turns(self):
        msgs = [{"role": "user", "content": "Багш Болормаа гэдэг хүн ирсэн."},
                {"role": "assistant", "content": "Болормаагийн талаар юу мэдэх вэ?"},
                {"role": "user", "content": "Болормаад хэлэх үү?"}]
        out, m = mask_messages(msgs)
        self.assertEqual([x["content"] for x in out],
                         ["Багш [ИРГЭН_1] гэдэг хүн ирсэн.", "[ИРГЭН_1]гийн талаар юу мэдэх вэ?",
                          "[ИРГЭН_1]д хэлэх үү?"])
        self.assertEqual(m.mapping, {"[ИРГЭН_1]": "Болормаа"})


class RestoreTest(unittest.TestCase):
    def test_stream_split_placeholder(self):
        r = Restorer({"[ИРГЭН_1]": "Болд"})
        out = r.feed("Сайн [ИРГ") + r.feed("ЭН_1]д хэл") + r.feed(" [") + r.feed("тэмдэг]") + r.flush()
        self.assertEqual(out, "Сайн Болдд хэл [тэмдэг]")

    def test_unknown_placeholder_left_as_is(self):
        self.assertEqual(restore("[ИРГЭН_9] ирсэн", {}), "[ИРГЭН_9] ирсэн")


class ReportTest(unittest.TestCase):
    def test_suspicious_words_lists_unmasked_mid_sentence_caps(self):
        self.assertEqual(suspicious_words("Өчигдөр би Төмөрөөтэй уулзсан. Монгол улс."), ["Төмөрөөтэй"])


class SpeedTest(unittest.TestCase):
    def test_fast_enough(self):
        text = " ".join(t for t, _ in FAKE) * 3
        t0 = time.perf_counter()
        for _ in range(20):
            guard_for_llm(text)
        self.assertLess((time.perf_counter() - t0) / 20, 0.05)   # under 50 ms per long text


if __name__ == "__main__":
    unittest.main()


class InstitutionTest(unittest.TestCase):
    """Made-up institutions only. A numbered or named institution plus a detail can point to one person."""

    @classmethod
    def setUpClass(cls):
        from app.privacy.mask import OrgMatcher
        cls.orgs = OrgMatcher([("Мөрөөдлийн дагина", "Цэцэрлэг"), ("Нарлаг өргөө сургууль", "Ерөнхий боловсролын сургууль")],
                              common_words={"тэгээд", "шинэ"})

    def mask(self, t):
        return Masker(orgs=self.orgs).mask(t)

    def test_numbered_kindergarten_keeps_district(self):
        r = self.mask("Багануур дүүргийн 131 дүгээр цэцэрлэгт ажилладаг, тэтгэвэрт гарах гэж байна.")
        self.assertEqual(r.text, "Багануур дүүргийн [ЦЭЦЭРЛЭГ_1]т ажилладаг, тэтгэвэрт гарах гэж байна.")
        self.assertEqual(r.mapping["[ЦЭЦЭРЛЭГ_1]"], "131 дүгээр цэцэрлэг")

    def test_same_school_same_placeholder(self):
        self.assertEqual(self.mask("45-р сургуулийн багш. 45-р сургуульд очсон.").text,
                         "[СУРГУУЛЬ_1]ийн багш. [СУРГУУЛЬ_1]д очсон.")

    def test_named_mysut_but_not_province_phrase(self):
        self.assertEqual(self.mask("Сэлэнгэ МСҮТ-ийн захирал. Сэлэнгэ аймгийн МСҮТ-д суралцдаг.").text,
                         "[БАЙГУУЛЛАГА_1]-ийн захирал. Сэлэнгэ аймгийн МСҮТ-д суралцдаг.")

    def test_org_list_name_with_type_word(self):
        self.assertEqual(self.mask("Хүүхэд маань Мөрөөдлийн дагина цэцэрлэгт явдаг. Нарлаг өргөө сургуулийн багш.").text,
                         "Хүүхэд маань [ЦЭЦЭРЛЭГ_1]т явдаг. [СУРГУУЛЬ_1]ийн багш.")

    def test_ordinary_phrases_stay(self):
        t = "Тэгээд сургууль руу очсон. Манай сургууль сайн. Ерөнхий боловсролын сургууль бүр. 5 сургууль баригдана."
        self.assertEqual(self.mask(t).text, t)

    def test_chat_masker_leaves_institutions(self):
        t = "131 дүгээр цэцэрлэгт хэдэн багш байна?"
        self.assertEqual(Masker().mask(t).text, t)

    def test_leak_check_sees_unmasked_institution(self):
        self.assertIn("ЦЭЦЭРЛЭГ", find_leaks("131 дүгээр цэцэрлэгт", orgs=self.orgs))
        self.assertEqual(find_leaks("[ЦЭЦЭРЛЭГ_1]т", orgs=self.orgs), [])

    def test_people_first_then_institutions(self):
        r = Masker(orgs=self.orgs).mask_all(["Багш Б.Болд 45-р сургуульд ажилладаг. Болд тэтгэвэрт гарна."])[0]
        self.assertEqual(r, "Багш [ИРГЭН_1] [СУРГУУЛЬ_1]д ажилладаг. [ИРГЭН_1] тэтгэвэрт гарна.")

    def test_clause_is_not_an_institution_name(self):
        t = "Багш Б.Дорждагватай холбогдож гомдлыг сургууль руу явуулсан. НБГ болон сургууль. ЕБ-ын сургууль."
        self.assertNotIn("СУРГУУЛЬ", Masker(orgs=self.orgs).mask(t).text)

    def test_restorer_holds_long_placeholder(self):
        r = Restorer({"[БАЙГУУЛЛАГА_12]": "X"})
        self.assertEqual(r.feed("a [БАЙГУУЛ") + r.feed("ЛАГА_12] b") + r.flush(), "a X b")
