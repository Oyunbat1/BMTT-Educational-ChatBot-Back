"""Reported past (-жээ/-чээ) -> plain past (-сан/-сэн/-сон/-сөн)."""
import unittest

from app.privacy import Restorer
from app.tense import PlainPast, plain_past


class PlainPastTest(unittest.TestCase):
    WORDS = [("шилжүүлжээ", "шилжүүлсэн"), ("байжээ", "байсан"), ("ажиллажээ", "ажилласан"),
             ("болжээ", "болсон"), ("өгчээ", "өгсөн"), ("бүртгэгджээ", "бүртгэгдсэн"), ("хийжээ", "хийсэн"),
             ("ирчээ", "ирсэн"), ("хүргүүлжээ", "хүргүүлсэн"), ("уулзжээ", "уулзсан"), ("Хүргүүлжээ", "Хүргүүлсэн")]

    def test_words(self):
        for old, new in self.WORDS:
            with self.subTest(old=old):
                self.assertEqual(plain_past(old), new)

    def test_sentence_and_nouns_kept(self):
        self.assertEqual(plain_past("Чиглэл өгч ажиллаж байжээ. Арга хэмжээ авчээ."),
                         "Чиглэл өгч ажиллаж байсан. Арга хэмжээ авсан.")
        self.assertEqual(plain_past("хэмжээ, хэмжээг, жижиг"), "хэмжээ, хэмжээг, жижиг")

    def test_stream_split_inside_a_word(self):
        t = PlainPast()
        out = "".join(t.feed(c) for c in ["Хяналтын газарт шилжүүл", "ж", "ээ. Дараа нь ", "мэдэгджээ."]) + t.flush()
        self.assertEqual(out, "Хяналтын газарт шилжүүлсэн. Дараа нь мэдэгдсэн.")

    def test_placeholders_still_restored(self):
        t, r = PlainPast(), Restorer({"[ИРГЭН_1]": "Батсүх"})
        out = "".join(r.feed(t.feed(c)) for c in ["Багш [ИРГ", "ЭН_1] шилжүүлжээ"])
        out += r.feed(t.flush()) + r.flush()
        self.assertEqual(out, "Багш Батсүх шилжүүлсэн")


if __name__ == "__main__":
    unittest.main()
