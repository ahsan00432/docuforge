"""Language profiles (section 2). The only module where language-specific choices live.

Each profile defines the TTS engine, the ASR code, fonts, text direction, number reading, sentence
punctuation, subtitle limits, and title and label text. Other modules read a profile; they do not
compare the language code themselves (tests/test_languages.py enforces this).

Status of each language is stated on its profile (`placeholder`, `tts_engine`). Nothing here is verified
on a real GPU run; see README.md for what is verified and what is not.
"""
import dataclasses
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parent.parent
FONTS = ROOT / "fonts"
DEJAVU_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
DEJAVU_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

SUBTITLE_MAX_CHARS = 42      # visible characters per line (see pipeline/textnorm.py)
SUBTITLE_MAX_LINES = 2


class UnknownLanguage(ValueError):
    pass


# ---------------------------------------------------------------- number reading
ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen "
        "fourteen fifteen sixteen seventeen eighteen nineteen").split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def en_int_to_words(n: int) -> str:
    if n < 0:
        return "minus " + en_int_to_words(-n)
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + ("" if n % 10 == 0 else " " + ONES[n % 10])
    if n < 1000:
        rest = n % 100
        return ONES[n // 100] + " hundred" + ("" if rest == 0 else " and " + en_int_to_words(rest))
    for val, name in ((10**9, "billion"), (10**6, "million"), (1000, "thousand")):
        if n >= val:
            rest = n % val
            joiner = "" if rest == 0 else (" and " if rest < 100 else " ")
            return en_int_to_words(n // val) + " " + name + joiner + ("" if rest == 0 else en_int_to_words(rest))
    return str(n)


def _en_year_or_int(tok: str) -> str:
    n = int(tok)
    if 1100 <= n <= 2099 and len(tok) == 4:
        hi, lo = divmod(n, 100)
        if lo == 0:
            return en_int_to_words(hi) + " hundred"
        return en_int_to_words(hi) + " " + ("oh " + ONES[lo] if lo < 10 else en_int_to_words(lo))
    return en_int_to_words(n)


def en_speech(text: str) -> str:
    """English: numbers, years and percent signs become words for TTS input."""
    def repl(m):
        num, pct = m.group(1).replace(",", ""), m.group(2)
        if "." in num:
            a, b = num.split(".")
            out = _en_year_or_int(a) + " point " + " ".join(ONES[int(c)] for c in b)
        else:
            out = _en_year_or_int(num)
        return out + (" percent" if pct else "")
    return re.sub(r"(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(%?)", repl, text)


def native_digits(table: str) -> Callable[[str], str]:
    """Hindi and Urdu numbers are kept as digits in their own script. They are never read with English words.

    Spoken number words for Hindi and Urdu are not implemented; the TTS reads the digits it is given.
    """
    trans = str.maketrans("0123456789", table)

    def read(text: str) -> str:
        return re.sub(r"\d+(?:\.\d+)?", lambda m: m.group(0).translate(trans), text)
    return read


HINDI_DIGITS = "०१२३४५६७८९"
URDU_DIGITS = "۰۱۲۳۴۵۶۷۸۹"


@dataclass(frozen=True)
class Profile:
    code: str
    name: str
    direction: str               # "ltr" or "rtl"
    shaping_language: str        # language tag given to the text shaper (Raqm)
    tts_engine: str              # "kokoro" | "chatterbox" | "recording"
    tts_note: str
    asr_code: str
    font_regular: str
    font_bold: str
    digits: str                  # "ascii" | "devanagari" | "urdu"
    sentence_end: tuple
    clause_marks: tuple
    subtitle_max_chars: int
    subtitle_max_lines: int
    label_ai_reconstruction: str
    fixture_script: str
    placeholder: bool            # True: the translated fixture is not reviewed by a native speaker
    read_number: Callable[[str], str]
    letter_variants: dict        # letter forms mapped to one form before comparison (Urdu: Arabic -> Urdu forms)
    sentence_splitter: str = "marks"   # "spacy" (English: rule-based sentencizer) | "marks" (split after sentence_end)
    checks_names: bool = False         # True: capitalised names in a script line must appear in its cited claims

    def split_sentences(self, text: str) -> list:
        """Sentences of a block of text, in this language's way (no model download)."""
        if self.sentence_splitter == "spacy":
            import spacy
            nlp = spacy.blank(self.code)
            nlp.add_pipe("sentencizer")
            parts = [s.text for s in nlp(text).sents]
        else:
            marks = "".join(re.escape(m) for m in self.sentence_end)
            parts = re.split(rf"(?<=[{marks}])\s+", text)
        return [p.strip() for p in parts if p.strip()]

    @property
    def folder_suffix(self) -> str:
        """Added to bundle, temp and release folder names so languages never share them (English: none)."""
        return "" if self.code == "en" else f"_{self.code}"


PROFILES = {
    "en": Profile(
        code="en", name="English", direction="ltr", shaping_language="en",
        tts_engine="kokoro", tts_note="Kokoro-82M (Apache-2.0); not run in this build",
        asr_code="en", font_regular=DEJAVU_REG, font_bold=DEJAVU_BOLD,
        digits="ascii", sentence_end=(".", "!", "?"), clause_marks=(",", ";", ":"),
        subtitle_max_chars=SUBTITLE_MAX_CHARS, subtitle_max_lines=SUBTITLE_MAX_LINES,
        label_ai_reconstruction="AI RECONSTRUCTION", fixture_script="sample_script.json",
        placeholder=False, read_number=en_speech, letter_variants={},
    ),
    "hi": Profile(
        code="hi", name="Hindi", direction="ltr", shaping_language="hi",
        tts_engine="chatterbox", tts_note="Chatterbox Multilingual hi (MIT); not run in this build",
        asr_code="hi", font_regular=str(FONTS / "NotoSansDevanagari" / "NotoSansDevanagari[wdth,wght].ttf"),
        font_bold=str(FONTS / "NotoSansDevanagari" / "NotoSansDevanagari[wdth,wght].ttf"),
        digits="devanagari", sentence_end=("।", "?", "!"), clause_marks=(",",),
        subtitle_max_chars=SUBTITLE_MAX_CHARS, subtitle_max_lines=SUBTITLE_MAX_LINES,
        label_ai_reconstruction="एआई पुनर्निर्माण", fixture_script="sample_script_hi.json",
        placeholder=True, read_number=native_digits(HINDI_DIGITS), letter_variants={},
    ),
    "ur": Profile(
        code="ur", name="Urdu", direction="rtl", shaping_language="ur",
        tts_engine="recording", tts_note="NOT VERIFIED: user recordings in recordings/ur/ only",
        asr_code="ur", font_regular=str(FONTS / "NotoNastaliqUrdu" / "NotoNastaliqUrdu[wght].ttf"),
        font_bold=str(FONTS / "NotoNastaliqUrdu" / "NotoNastaliqUrdu[wght].ttf"),
        digits="urdu", sentence_end=("۔", "؟", "!"), clause_marks=("،",),
        subtitle_max_chars=SUBTITLE_MAX_CHARS, subtitle_max_lines=SUBTITLE_MAX_LINES,
        label_ai_reconstruction="اے آئی تعمیرِ نو", fixture_script="sample_script_ur.json",
        placeholder=True, read_number=native_digits(URDU_DIGITS),
        letter_variants={"\u064A": "\u06CC", "\u0643": "\u06A9"},   # Arabic yeh, kaf -> Urdu yeh, keheh
    ),
}


# English: spaCy's sentencizer and the name check. Set after the table so the entries above stay readable.
PROFILES["en"] = dataclasses.replace(PROFILES["en"], sentence_splitter="spacy", checks_names=True)


def profile(code) -> Profile:
    if code not in PROFILES:
        raise UnknownLanguage(f"language '{code}' is not supported; use one of: {', '.join(PROFILES)}")
    return PROFILES[code]
