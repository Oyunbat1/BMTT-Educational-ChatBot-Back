"""
Personal-data masking for Mongolian text (complaints and chat messages).

Runs on OUR server only, before text is stored in searchable tables or sent to any LLM.
Based on the teammate's app/privacy/mask.py (masking.md); changes from that version:

  1. Case endings stay OUTSIDE the placeholder: "Энхжинд" -> "[ИРГЭН_1]д", and the mapping holds the base
     form "Энхжин". Restoring a draft gives correct Mongolian, and the LLM still sees the grammatical case.
  2. Two names are the same person only if one is the other plus a known case ending.
     "Бат" and "Батбаяр" are two people now (before: one placeholder, wrong name on restore).
     Same name with different initials ("Б.Болд", "Д.Болд") are two people.
  3. Given-name list: a listed name is not masked when the same word is used in lower case in the text
     ("Сайхан өдөр ... сайхан байна"), and clean_name_list() drops list names that are ordinary words
     in a corpus. Common sentence words are never names.
  4. Counts are not phones: "5000-6000 хүн", "7000 8000 сурагч" are left alone.
  5. Document words are never names: "А. Хавсралт", "Б. Шийдвэр".
  6. keep_words: words that must never be masked by the weak rules (place and school names from the data).

Placeholders (numbered per complaint / per conversation):
  [ИРГЭН_n] person name    [РД_n] register number    [УТАС_n] phone
  [ИМЭЙЛ_n] e-mail         [ДУГААР_n] 10-19 digit number (bank account, card)

Nothing here calls the network. MaskResult.mapping holds the real values: store it only in the restricted
mapping table (CMP_PII_OWNER.CMP_MASK_MAP), never in logs.

KNOWN LIMIT: find_leaks() runs the same rules again, so it catches half-masked text, not names the rules
never recognised. The real leak rate must be measured on hand-labelled complaints (scripts/mask_eval.py).
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

MASKER_VERSION = "2026-12-14"

UP = "А-ЯЁӨҮ"
LO = "а-яёөү"
L = UP + LO
# A capitalised Mongolian word, hyphenated names allowed: Бат-Эрдэнэ, Оюун-эрдэнэ
NAME_WORD = rf"[{UP}][{LO}]+(?:-[{L}][{LO}]+)?"

# Case endings stripped from a name even when we have not seen its base form yet (two letters or more).
SUFFIXES = sorted("""
ын ийн гийн ны ний ыг ийг ад эд од өд аас ээс оос өөс гаас гээс гоос гөөс иас
тай тэй той төй аар ээр оор өөр гаар гээр гоор гөөр руу рүү луу лүү
ыхан ийхан ынх ийнх ынхан ийнхан ыгаа ийгээ даа дээ тайгаа тэйгээ
""".split(), key=len, reverse=True)
# Extra one-letter / vowel endings, used only after a base we have already seen ("Энхжин" -> "Энхжинд").
SHORT_TAILS = set("д т г н ы ий аа ээ оо өө гаа гээ".split())
TAILS = set(SUFFIXES) | SHORT_TAILS

# Capitalised words that are NOT person names (lower case). Extend freely.
NOT_NAMES = set("""
бээжин москва сөүл токио эрээн хөххот улаан-үд эрхүү берлин лондон парис прага анкара алматы астана
хятад орос солонгос япон америк англи герман турк казахстан
монгол улс засаг засгийн газар их хурал сайд яам дарга тэргүүн ерөнхий
боловсрол шинжлэх ухаан соёл урлаг спорт сургууль коллеж цэцэрлэг хороо дүүрэг аймаг сум баг хот
улаанбаатар нийслэл газрын тус тухайн иргэн багш захирал эрхлэгч оюутан сурагч хүүхэд
тэнхим хэлтэс алба зөвлөл комисс төв институт академи
сар он өдөр долоо хоног мэдээлэл гомдол өргөдөл хүсэлт санал
хавсралт тайлбар шийдвэр тушаал журам хууль дүрэм тогтоол төлөвлөгөө тайлан мэдэгдэл хариу хариулт
албан бичиг гэрчилгээ диплом үнэмлэх тодорхойлолт лавлагаа тэмдэглэл жич нэмэлт өөрчлөлт хүснэгт
сайн байна уу би бид миний манай энэ тэр эдгээр тэдгээр яагаад хэзээ хэд хэдэн хаана ямар хэн юу
нийт бүх хамгийн өнөөдөр маргааш өчигдөр тиймээс гэхдээ мөн харин иймд уг дээрх доорх баярлалаа
хүндэт эрхэм гуйя гуйж асуулт асууя асуух тэгвэл хэрвээ хэрэв одоо өмнө дараа анх эхний сүүлийн
""".split())

CUE_BEFORE = (
    r"(?:би|намайг|нэр|нэрийг|иргэн|багш|захирал|эрхлэгч|дарга|орлогч|менежер|нягтлан|эмч|"
    r"оюутан|сурагч|хүү|охин|хүүхэд|ээж|аав|эх|эцэг|эхнэр|нөхөр|ах|эгч|дүү|"
    r"ач|зээ|авга|нагац|найз|ангийн|хамтран ажиллагч|ажилтан|мэргэжилтэн|"
    r"ахлагч|удирдагч|сургагч|туслах|жолооч|харуул)"
)
CUE_AFTER = r"(?:гэдэг|гэх|гэгч|нэртэй|овогтой)"

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# upper-case letters may have a space before the digits; lower-case may not ("уу 99112233" is not an RD)
RD_RE = re.compile(rf"(?<![{L}])(?:[{UP}]{{2}}\s?|[{L}]{{2}})\d{{8}}(?!\d)")
# words after a number that make it a count or an amount, not a phone: "5000-6000 хүн", "7000 8000 сурагч"
COUNT_NEXT = (r"₮|төг|tug|mnt|сая|мянга|тэрбум|хувь|%|хүн|сурагч|оюутан|багш|хүүхэд|ажилтан|иргэн|"
              r"ширхэг|ш\b|км|кг|м2|метр|литр|жил|он|сар|өдөр|цаг|минут|удаа|оноо|хуудас|ном|айл|өрх|"
              r"сургууль|цэцэрлэг|байгууллага|анги|бүлэг|орон|ор\b|мод|толгой|ам\b")
PHONE_RE = re.compile(
    r"(?<![\d/.,])(?:\+?976[\s-]?)?[5-9]\d{3}[\s-]?\d{4}(?![\d/])"
    rf"(?!\s*(?:{COUNT_NEXT}))", re.I)
LONGNUM_RE = re.compile(r"(?<!\d)\d{10,19}(?!\d)")

# initial(s) + dot + name:  Б.Болд  Б. Болд  Б.Бат-Эрдэнэ  н.Сараа  БЭ.Тулга
INITIAL_RE = re.compile(rf"(?<![{L}\w])((?:[{UP}]{{1,2}}|н)\s?\.\s?)({NAME_WORD})")
# овог + нэр:  Батын Болд     Дорж овогтой Сараа
OVOG_RE = re.compile(rf"(?<![{L}])({NAME_WORD}(?:ын|ийн|гийн|ны|ний))\s+({NAME_WORD})(?![{L}])")
OVOGTOI_RE = re.compile(rf"(?<![{L}])({NAME_WORD})\s+овогтой\s+({NAME_WORD})")
# words that start an organisation or place: "хүүхэд Политехник коллежид", "сурагч Дархан аймгийн" are not people
ORG_NEXT = (r"(?:сургууль|сургуулий|коллеж|их|дээд|институт|цэцэрлэг|газар|газр|яам|хороо|байгууллага|компани|"
            r"төв|академи|лиценз|сан|аймаг|аймг|сум|дүүрэг|дүүрг|хот|баг)")
CUE_BEFORE_RE = re.compile(rf"(?<![{L}])(?i:{CUE_BEFORE})\s+({NAME_WORD})(?![{L}])(?!\s+(?i:{ORG_NEXT}))")
CUE_AFTER_RE = re.compile(rf"(?<![{L}])({NAME_WORD})\s+(?i:{CUE_AFTER})")
CAP_WORD_RE = re.compile(rf"(?<![{L}\[_]){NAME_WORD}(?![{L}])")
LOWER_WORD_RE = re.compile(rf"(?<![{L}])[{LO}]+(?![{L}])")

PLACEHOLDER_RE = re.compile(r"\[(?:ИРГЭН|РД|УТАС|ИМЭЙЛ|ДУГААР)_\d+\]")


def stem(word: str) -> str:
    """Strip one case ending from a name: 'Болдын' -> 'Болд'. Keeps at least 3 letters."""
    lw = word.lower()
    for s in SUFFIXES:
        if lw.endswith(s) and len(word) - len(s) >= 3:
            return word[: -len(s)]
    return word


def _norm(s: str) -> str:
    return unicodedata.normalize("NFC", s).replace(" ", " ")


def load_name_list(path: str | Path | None) -> set[str]:
    """Given names, one per line (distinct first names exported from ESIS). Stays on the server."""
    if not path or not Path(path).exists():
        return set()
    out = set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        n = line.strip().lower()
        if len(n) >= 3 and n not in NOT_NAMES:
            out.add(n)
    return out


def clean_name_list(names: set[str], corpus: list[str] | None = None) -> set[str]:
    """Drop list names that are ordinary words: in NOT_NAMES, or used in lower case anywhere in the corpus
    (e.g. 'сайхан', 'мөнх', 'баяр'). Pass the complaint texts as the corpus before a load."""
    lower_words: set[str] = set()
    for t in corpus or []:
        lower_words.update(LOWER_WORD_RE.findall(_norm(t)))
    return {n for n in names if n not in NOT_NAMES and n not in lower_words}


@dataclass
class MaskResult:
    text: str
    mapping: dict[str, str] = field(default_factory=dict)   # placeholder -> real value

    @property
    def counts(self) -> dict[str, int]:
        c: dict[str, int] = {}
        for p in self.mapping:
            k = p[1:].split("_")[0]
            c[k] = c.get(k, 0) + 1
        return c


def _cands(lw: str, tails=TAILS) -> set[str]:
    """Possible base forms of a lower-case word: itself, and itself minus any known case ending."""
    return {lw} | {lw[: -len(t)] for t in tails if lw.endswith(t) and len(lw) - len(t) >= 3}


# endings used to look a word up in NOT_NAMES / keep_words: no short vowel endings ("Сараа" is not "сар" + "аа")
WORD_TAILS = set(SUFFIXES) | {"ы", "ий"}


@dataclass
class _Person:
    ph: str
    base: str                 # base form as first written, e.g. "Энхжин" (real value; never logged)
    cands: set[str]           # lower-case base forms seen, used to match the same person
    initial: str | None       # "б" for "Б.Болд", None when only seen bare


class Masker:
    """One Masker per complaint (all its fields) or per chat conversation (all its messages),
    so the same person keeps the same placeholder everywhere."""

    def __init__(self, given_names: set[str] | None = None, keep_words: set[str] | None = None):
        self.given_names = given_names or set()
        self.keep_words = keep_words or set()     # never masked by the weak rules (places, school names)
        self.mapping: dict[str, str] = {}
        self._by_key: dict[tuple[str, str], str] = {}
        self._people: list[_Person] = []

    # -- placeholders -------------------------------------------------------
    def _ph(self, kind: str, real: str, key: str | None = None) -> str:
        k = (kind, (key or real).lower())
        if k not in self._by_key:
            n = sum(1 for kk in self._by_key if kk[0] == kind) + 1
            self._by_key[k] = f"[{kind}_{n}]"
            self.mapping[self._by_key[k]] = real
        return self._by_key[k]

    def _match(self, word: str, initial: str | None = None) -> _Person | None:
        c = _cands(word.lower())
        for p in self._people:
            if p.cands & c and (initial is None or p.initial in (None, initial)):
                return p
        return None

    def _name(self, word: str, prefix: str = "") -> str:
        """Mask one name word; the case ending stays outside: 'Болдын' -> '[ИРГЭН_1]ын', mapping 'Болд'.
        prefix = the initial part ('Б.', 'Б. ', 'н.'), hidden inside the placeholder.
        Restore is exact: placeholder value + ending = the original word."""
        initial = prefix.strip(" .").lower() or None
        if initial == "н":                              # "н.Сараа" is a respectful marker, not an initial
            initial = None
        real_prefix = prefix.replace(" ", "") if initial else ""
        p = self._match(word, initial)
        if p is None:
            base = stem(word)
            p = _Person(f"[ИРГЭН_{len(self._people) + 1}]", base, _cands(word.lower()), initial)
            self._people.append(p)
            self.mapping[p.ph] = real_prefix + base
        else:
            p.cands |= _cands(word.lower())
            if initial and p.initial is None:           # first seen bare, now with an initial: keep the fuller form
                p.initial = initial
                self.mapping[p.ph] = real_prefix + p.base
        tail = word[len(p.base):] if word.lower().startswith(p.base.lower()) else ""
        return (prefix if prefix and not initial else "") + p.ph + tail    # "н." stays: it is not a name

    def _is_name(self, w: str, strong: bool = True) -> bool:
        c = _cands(w.lower(), WORD_TAILS)
        if c & NOT_NAMES:
            return False
        if not strong and c & self.keep_words:
            return False
        return True

    def add_known_name(self, value: str) -> str:
        """For a column that holds only a person's name (e.g. sender). Every word of it is then
        masked in the rest of this complaint too. Returns the placeholder of the last word."""
        words = [w for w in re.split(r"[\s.]+", _norm(value or "").strip()) if len(w) >= 3]
        ph = ""
        for w in words:
            ph = self._name(w)
        return ph

    # -- main ---------------------------------------------------------------
    def mask(self, text: str | None) -> MaskResult:
        if not text:
            return MaskResult(text or "", dict(self.mapping))
        t = _norm(text)

        t = EMAIL_RE.sub(lambda m: self._ph("ИМЭЙЛ", m.group()), t)
        t = RD_RE.sub(lambda m: self._ph("РД", m.group(), m.group().replace(" ", "").upper()), t)
        t = LONGNUM_RE.sub(lambda m: self._ph("ДУГААР", m.group()), t)
        t = PHONE_RE.sub(lambda m: self._ph("УТАС", m.group(), re.sub(r"\D", "", m.group())[-8:]), t)

        # strong rules: an initial, "овогтой", "гэдэг/нэртэй", a cue word before
        t = INITIAL_RE.sub(lambda m: self._name(m.group(2), m.group(1)) if self._is_name(m.group(2)) else m.group(), t)
        t = OVOGTOI_RE.sub(lambda m: (f"{self._name(m.group(1))} овогтой {self._name(m.group(2))}"
                                      if self._is_name(m.group(1)) and self._is_name(m.group(2)) else m.group()), t)

        def two(m):                                     # "Батын Болд": weak (could be "Дарханы Шарын гол")
            a, b = m.group(1), m.group(2)
            if not (self._is_name(a, strong=False) and self._is_name(b, strong=False)):
                return m.group()
            return f"{self._name(a)} {self._name(b)}"
        t = OVOG_RE.sub(two, t)

        def cue(m, strong):
            w = m.group(1)
            if not self._is_name(w, strong):
                return m.group()
            s = m.start(1) - m.start()
            return m.group()[:s] + self._name(w) + m.group()[s + len(w):]
        t = CUE_BEFORE_RE.sub(lambda m: cue(m, strong=False), t)
        t = CUE_AFTER_RE.sub(lambda m: cue(m, strong=True), t)

        # weak pass: names already found here + the given-name list
        lower_here = set(LOWER_WORD_RE.findall(t))

        def any_name(m):
            w = m.group()
            if not self._is_name(w):
                return w
            if self._match(w):                          # a person already found here: mask even a place-like word
                return self._name(w)
            if not self._is_name(w, strong=False):
                return w
            lw, st = w.lower(), stem(w).lower()
            parts = [p for p in lw.split("-") if len(p) >= 4]
            forms = _cands(lw) | {st}                   # all endings, short ones too: "Тогоохүүд", "Сараад"
            listed = bool(forms & self.given_names) or any(p in self.given_names for p in parts)
            if listed and lw not in lower_here and st not in lower_here:
                return self._name(w)
            return w
        t = CAP_WORD_RE.sub(any_name, t)

        return MaskResult(t, dict(self.mapping))


def mask_text(text: str, given_names: set[str] | None = None, keep_words: set[str] | None = None) -> MaskResult:
    return Masker(given_names, keep_words).mask(text)


def restore(text: str, mapping: dict[str, str]) -> str:
    """Put real values back (for showing a draft to the staff member who may see them)."""
    return PLACEHOLDER_RE.sub(lambda m: mapping.get(m.group(), m.group()), text)


class Restorer:
    """Restore placeholders in a text stream. A placeholder split across chunks ('[ИРГ' + 'ЭН_1]')
    is held back until it is complete."""
    MAX_PH = 16

    def __init__(self, mapping: dict[str, str]):
        self.mapping = mapping
        self.buf = ""

    def feed(self, chunk: str) -> str:
        s = self.buf + chunk
        i = s.rfind("[")
        if i != -1 and "]" not in s[i:] and len(s) - i < self.MAX_PH:
            self.buf, s = s[i:], s[:i]
        else:
            self.buf = ""
        return restore(s, self.mapping)

    def flush(self) -> str:
        s, self.buf = self.buf, ""
        return restore(s, self.mapping)


# ---------------------------------------------------------------------------
# Guard used before every LLM call: never send text that still looks personal.
# ---------------------------------------------------------------------------
class LeakError(Exception):
    def __init__(self, kinds: list[str]):
        super().__init__(f"blocked: still contains {kinds}")
        self.kinds = kinds


def find_leaks(masked: str, given_names: set[str] | None = None, keep_words: set[str] | None = None) -> list[str]:
    """Run the detectors again on masked text. Returns the kinds still found (never the values)."""
    probe = PLACEHOLDER_RE.sub("§", masked)   # "дарга [ИРГЭН_1] Ерөнхий" must not read as "дарга Ерөнхий"
    kinds = []
    if EMAIL_RE.search(probe): kinds.append("ИМЭЙЛ")
    if RD_RE.search(probe): kinds.append("РД")
    if PHONE_RE.search(probe): kinds.append("УТАС")
    if LONGNUM_RE.search(probe): kinds.append("ДУГААР")
    if Masker(given_names, keep_words).mask(probe).counts.get("ИРГЭН"):
        kinds.append("ИРГЭН")
    return kinds


def guard_for_llm(text: str, given_names: set[str] | None = None, keep_words: set[str] | None = None) -> str:
    """mask + re-check one string. Raises LeakError if anything personal is left."""
    res = mask_text(text, given_names, keep_words)
    leaks = find_leaks(res.text, given_names, keep_words)
    if leaks:
        raise LeakError(leaks)
    return res.text


def mask_messages(messages: list[dict], given_names: set[str] | None = None,
                  keep_words: set[str] | None = None) -> tuple[list[dict], Masker]:
    """Mask a whole chat history with ONE Masker (same person = same placeholder in every turn) and
    re-check each message. Raises LeakError. The Masker's mapping restores the streamed answer."""
    m = Masker(given_names, keep_words)
    out = []
    for msg in messages:
        t = m.mask(msg["content"]).text
        leaks = find_leaks(t, given_names, keep_words)
        if leaks:
            raise LeakError(leaks)
        out.append({**msg, "content": t})
    return out, m


def suspicious_words(masked: str, keep_words: set[str] | None = None) -> list[str]:
    """Capitalised words in the middle of a sentence that no rule masked. Most are organisations or places,
    some are missed names: the dry-run report lists them for a person to check. Local output only."""
    keep = keep_words or set()
    probe = PLACEHOLDER_RE.sub("§", masked)
    out = []
    for m in CAP_WORD_RE.finditer(probe):
        before = probe[:m.start()].rstrip(" \t")
        if not before or before[-1] in ".!?\n:;-–•)":                 # sentence or line start
            continue
        lw, st = m.group().lower(), stem(m.group()).lower()
        if lw in NOT_NAMES or st in NOT_NAMES or lw in keep or st in keep:
            continue
        out.append(m.group())
    return out
