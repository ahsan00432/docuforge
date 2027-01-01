"""Text handling for English, Hindi and Urdu: word tokens for comparison, and visible length for subtitles.

Rules:
- Comparison uses NFD, so a letter with a nukta (क़) has one form whichever way it was typed.
- Hindi keeps its vowel signs and virama inside words. Splitting there is what broke the old \\w+ rule.
- Urdu: Arabic harakat are dropped for comparison and the Arabic yeh/kaf variants map to Farsi forms.
- Sentence and clause marks separate words: , ; : ! ? ، ؛ ؟ ۔ । ॥ and the usual Western marks.
- Zero-width non-joiner and joiner stay inside a word.
- Digits are folded to ASCII (Western, Arabic-Indic, Extended Arabic-Indic, Devanagari) so that 1868, १८६८ and ۱۸۶۸ match.
- Visible length counts letters and digits, not combining marks (Mn, Mc, Me) and not format characters.
"""
import re
import unicodedata

from . import languages as _L  # noqa: F401  (keeps profile data and number reading in one place)

ZWJ_ZWNJ = "\u200c\u200d"
URDU_VARIANTS = str.maketrans({"\u064A": "\u06CC", "\u0643": "\u06A9", "\u0649": "\u06CC"})  # ي ك ى
DIGITS = {}
for base in (0x0660, 0x06F0, 0x0966):            # Arabic-Indic, Extended Arabic-Indic, Devanagari
    DIGITS.update({base + i: str(i) for i in range(10)})
DIGITS_TABLE = str.maketrans(DIGITS)

_SEPARATORS = (
    r"[\s,;:!?()\[\]{}\"'“”‘’«»\-–—…/\\|،؛؟۔।॥]+"
    r"|(?<!\d)\.(?!\d)"        # a full stop separates words but stays inside 3.5
    r"|(?<!\d),(?!\d)"         # so does a comma, but not one inside 1,000
)
_SPLIT = re.compile(_SEPARATORS)
# Harakat and the small signs. Madda and hamza marks (U+0653-U+0655) are part of letters such as آ and أ, so they stay.
_ARABIC_HARAKAT = re.compile(r"[\u0610-\u061A\u064B-\u0652\u0656-\u065F\u0670\u06D6-\u06ED]")


def fold_digits(text: str) -> str:
    return text.translate(DIGITS_TABLE)


def tokens(text: str, lang: str = "en") -> list:
    """Words for comparison, in the language's normalized form."""
    s = unicodedata.normalize("NFD", text)
    s = fold_digits(s)
    if lang == "ur":
        # Recompose after dropping harakat, so آ (alef + madda) stays one letter.
        s = unicodedata.normalize("NFC", _ARABIC_HARAKAT.sub("", s)).translate(URDU_VARIANTS)
    s = s.casefold()
    return [w for w in _SPLIT.split(s) if w and w not in ZWJ_ZWNJ]


def visible_len(text: str) -> int:
    """Characters a reader sees: marks and format characters do not count, so a letter is never split from its marks."""
    return sum(1 for ch in unicodedata.normalize("NFC", text)
               if not unicodedata.category(ch).startswith(("M", "C")))
