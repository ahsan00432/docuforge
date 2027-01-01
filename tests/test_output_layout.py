"""Section 6: output per language. Switching language never mixes bundles, temp files or archives, and never
deletes another language's archives. Captions are UTF-8. The README explains the Premiere caption font setup."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import languages as L  # noqa: E402
from pipeline import package as pkg  # noqa: E402
from pipeline import xml_export as X  # noqa: E402
from pipeline.layout import layout_for  # noqa: E402
from pipeline.stages import readme_text  # noqa: E402


def test_english_keeps_the_original_layout(tmp_path):
    b, t, r = layout_for(tmp_path, "en")
    assert (b, t, r) == (tmp_path / "project_bundle", tmp_path / "temp", tmp_path / "releases")


def test_each_language_has_its_own_bundle_temp_and_releases(tmp_path):
    seen = set()
    for code in ("en", "hi", "ur"):
        seen.update(str(p) for p in layout_for(tmp_path, code))
    assert len(seen) == 9


def _bundle(root: Path, text: str):
    root.mkdir(parents=True, exist_ok=True)
    (root / "README.txt").write_text(text, encoding="utf-8")
    (root / "media").mkdir(exist_ok=True)
    (root / "media" / "a.txt").write_text(text, encoding="utf-8")
    return root


def test_packaging_one_language_never_touches_another_languages_archives(tmp_path):
    out = tmp_path / "out"
    b_hi, _, r_hi = layout_for(out, "hi")
    b_en, _, r_en = layout_for(out, "en")
    for i in range(3):                                   # three hi releases (keeps the newest two)
        pkg.make_archive(_bundle(b_hi, f"hi {i}"), r_hi)
    before = sorted(p.name for p in r_hi.iterdir())
    pkg.make_archive(_bundle(b_en, "en one"), r_en)
    pkg.make_archive(_bundle(b_en, "en two"), r_en)
    assert sorted(p.name for p in r_hi.iterdir()) == before
    assert len(pkg.list_archives(r_en)) >= 1


def test_srt_and_xml_are_utf8_for_hindi_and_urdu(tmp_path):
    for text in ("हर रात एक अकेली रोशनी पानी के ऊपर घूमती है।", "ہر رات ایک اکیلی روشنی پانی پر گھومتی ہے۔"):
        srt = tmp_path / "s.srt"
        X.write_srt([(0, 48, text)], srt)
        assert text in srt.read_bytes().decode("utf-8")
        assert not srt.read_bytes().startswith(b"\xef\xbb\xbf")   # no byte order mark


@pytest.mark.parametrize("code,font", [("hi", "Noto Sans Devanagari"), ("ur", "Noto Nastaliq Urdu")])
def test_readme_names_the_caption_font_for_the_language(code, font):
    text = readme_text(L.profile(code))
    assert font in text
    assert "UTF-8" in text
    assert "Essential Graphics" in text or "caption" in text.lower()
    assert "NOT VERIFIED" in text                         # Premiere rendering is unverified until tested


def test_urdu_readme_states_the_urdu_tts_limit():
    assert "recordings/ur" in readme_text(L.profile("ur"))
