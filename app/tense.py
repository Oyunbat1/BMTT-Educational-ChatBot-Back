"""Rewrite the reported past ("-жээ/-чээ": "шилжүүлжээ", "ажиллаж байжээ") as the plain past ("-сан/-сэн/-сон/-сөн":
"шилжүүлсэн", "ажиллаж байсан") in the model's answer. The prompt asks for the plain past too, but a rule in the
prompt is followed most of the time, not every time.

It runs on the masked stream, before placeholders are restored, so it never touches a person's real name.
"""
import re

WORD_END_RE = re.compile(r"[а-яёөүА-ЯЁӨҮ]+$")
REPORTED_RE = re.compile(r"\b([а-яёөү]+?)(?:жээ|чээ)\b", re.IGNORECASE)
NOT_VERBS = {"хэмжээ"}            # "арга хэмжээ": a noun that happens to end in -жээ


def _suffix(stem: str) -> str:
    """Vowel harmony from the first vowel that is not и: а/у/я/ю -> сан, о/ё -> сон, ө -> сөн, else сэн."""
    for ch in stem:
        if ch in "ауяю":
            return "сан"
        if ch in "оё":
            return "сон"
        if ch == "ө":
            return "сөн"
        if ch in "эүе":
            return "сэн"
    return "сэн"                  # only и: "хийжээ" -> "хийсэн", "ирчээ" -> "ирсэн"


def plain_past(text: str) -> str:
    def fix(m: re.Match) -> str:
        word = m.group(0)
        if word.lower() in NOT_VERBS:
            return word
        stem = m.group(1)
        return stem + _suffix(stem.lower())
    return REPORTED_RE.sub(fix, text)


class PlainPast:
    """plain_past() over a text stream. The trailing letters of a chunk are held back, since the word may go on
    in the next chunk ("шилжүүлж" + "ээ")."""

    def __init__(self):
        self.buf = ""

    def feed(self, chunk: str) -> str:
        s = self.buf + chunk
        m = WORD_END_RE.search(s)
        self.buf, s = (s[m.start():], s[:m.start()]) if m else ("", s)
        return plain_past(s)

    def flush(self) -> str:
        s, self.buf = self.buf, ""
        return plain_past(s)
