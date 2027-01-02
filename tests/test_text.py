"""Section 3: text handling for English, Hindi and Urdu (tokens, digits, punctuation, subtitle width)."""
import sys
import unicodedata
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import languages as L  # noqa: E402
from pipeline import qa  # noqa: E402
from pipeline import textnorm as T  # noqa: E402
from pipeline import xml_export as X  # noqa: E402
from pipeline.errors import ValidationError  # noqa: E402


def test_hindi_words_are_not_split_at_vowel_marks():
    assert T.tokens("नमस्ते दुनिया", "hi") == ["नमस्ते", "दुनिया"]


def test_words_for_compare_takes_the_language():
    assert qa.words_for_compare("नमस्ते दुनिया", "hi") == ["नमस्ते", "दुनिया"]


def test_urdu_zero_width_non_joiner_stays_inside_the_word():
    assert T.tokens("خوش\u200cآمدید دوستو", "ur") == ["خوش\u200cآمدید", "دوستو"]


def test_urdu_letter_variants_compare_equal():
    assert T.tokens("\u064A\u0643", "ur") == T.tokens("\u06CC\u06A9", "ur")


def test_urdu_and_hindi_diacritics_are_ignored_for_comparison():
    assert T.tokens("بِسْمِ", "ur") == T.tokens("بسم", "ur")


def test_urdu_and_hindi_sentence_and_clause_marks_separate_words():
    assert T.tokens("ہر رات، ایک۔", "ur") == ["ہر", "رات", "ایک"]
    assert T.tokens("हर रात, एक।", "hi") == ["हर", "रात", "एक"]


def test_unicode_normalization_is_applied_before_comparison():
    composed, decomposed = "\u0958", "\u0915\u093C"          # क़ as one code point, and as क + nukta
    assert unicodedata.normalize("NFC", composed) == decomposed   # nukta letters are not recomposed by NFC
    assert T.tokens(decomposed, "hi") == T.tokens(composed, "hi") == [decomposed]


def test_digits_compare_equal_across_scripts():
    assert T.tokens("१८६८", "hi") == T.tokens("۱۸۶۸", "ur") == T.tokens("1868", "en") == ["1868"]


@pytest.mark.parametrize("code,text", [("hi", "१८६८ में"), ("ur", "۱۸۶۸ میں"), ("hi", "३.५ प्रतिशत"),
                                       ("ur", "۳.۵ فیصد")])
def test_hindi_and_urdu_numbers_are_never_read_with_english_words(code, text):
    out = L.profile(code).read_number(text)
    assert not any("a" <= ch.lower() <= "z" for ch in out), out


def test_english_numbers_still_read_as_words():
    assert "nineteen sixty nine" in qa.normalize_for_speech("In 1969", "en")


def test_word_errors_count_a_changed_hindi_word_as_one():
    ref = T.tokens("हर रात एक अकेली रोशनी", "hi")
    hyp = T.tokens("हर रात एक अकेला रोशनी", "hi")
    assert qa.word_errors(ref, hyp) == 1


def test_visible_length_counts_letters_not_marks():
    assert T.visible_len("नमस्ते") == 4
    assert T.visible_len("abc") == 3
    assert T.visible_len("क" + "\u093F" * 50) == 1


def test_subtitle_lines_never_start_with_a_mark_and_keep_all_words():
    text = "हर रात एक अकेली रोशनी पानी के ऊपर घूमती है और उसकी चमक दूर तक समुद्र में फैल जाती है।"
    cues = X.wrap_cues([(0, 96, text)])
    rebuilt = []
    for _, _, lines in cues:
        assert len(lines) <= 2
        for line in lines:
            assert T.visible_len(line) <= 42, line
            assert not unicodedata.category(line[0]).startswith("M"), line
            rebuilt.extend(line.split())
    assert rebuilt == text.split()


def test_urdu_subtitle_mixing_english_names_and_numbers_fits_the_limits():
    text = "Keepers at Bell Rock نے ۱۸۶۸ میں چراغ جلایا اور اس کی روشنی سمندر پر دور تک پھیل گئی۔"
    for _, _, lines in X.wrap_cues([(0, 120, text)]):
        assert len(lines) <= 2
        assert all(T.visible_len(line) <= 42 for line in lines), lines


def test_a_word_longer_than_the_limit_is_an_error_but_marks_do_not_count():
    with pytest.raises(ValidationError):
        X.wrap_cues([(0, 10, "क" * 43)])
    assert X.wrap_cues([(0, 10, "क" + "\u093F" * 50)])   # 51 code points, 1 visible character


# --- speech check: British and American spellings of the same word compare equal (English only) ---

@pytest.mark.parametrize("uk,us", [
    ("colour", "color"), ("colours", "colors"), ("favourite", "favorite"), ("honourable", "honorable"),
    ("neighbourhood", "neighborhood"), ("behaviour", "behavior"), ("centre", "center"), ("metres", "meters"),
    ("theatre", "theater"), ("defence", "defense"), ("analyse", "analyze"), ("organised", "organized"),
    ("realise", "realize"), ("recognising", "recognizing"), ("optimisation", "optimization"),
    ("travelled", "traveled"), ("modelling", "modeling"), ("catalogue", "catalog"), ("programme", "program"),
    ("grey", "gray"), ("tyre", "tire"), ("aluminium", "aluminum"), ("cheque", "check"), ("ageing", "aging"),
    ("judgement", "judgment"), ("enrolled", "enrolled"), ("fulfilled", "fulfilled"), ("sulphur", "sulfur"),
])
def test_british_and_american_spellings_are_the_same_word(uk, us):
    assert T.tokens(uk, "en") == T.tokens(us, "en") == [us]


def test_a_british_narration_with_american_reference_has_no_word_errors():
    ref = qa.words_for_compare("The colour of the centre is grey.", "en")
    hyp = qa.words_for_compare("the color of the center is gray", "en")
    assert qa.word_errors(ref, hyp) == 0


def test_words_that_only_look_british_are_not_changed():
    for w in ["rise", "otherwise", "premise", "exercise", "advise", "promise", "enterprise", "precise", "wise"]:
        assert T.tokens(w, "en") == [w]


def test_the_spelling_map_is_only_for_english():
    assert T.tokens("colour", "hi") == ["colour"]
    assert T.tokens("colour", "ur") == ["colour"]
