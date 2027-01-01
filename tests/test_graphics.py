"""Section 4: pinned Noto fonts with licences, Raqm required, clear failures, clipping and missing-glyph checks."""
import dataclasses
import hashlib
import json
import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import graphics as G  # noqa: E402
from pipeline import languages as L  # noqa: E402
from pipeline.errors import ValidationError  # noqa: E402


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_pinned_font_files_match_their_recorded_hashes():
    pins = json.loads((ROOT / "fonts" / "FONTS.json").read_text(encoding="utf-8"))
    assert {p["family"] for p in pins["fonts"]} == {"Noto Sans Devanagari", "Noto Nastaliq Urdu"}
    for p in pins["fonts"]:
        path = ROOT / p["file"]
        assert path.exists(), p["file"]
        assert _sha(path) == p["sha256"], p["file"]


def test_each_pinned_font_ships_its_open_font_license():
    pins = json.loads((ROOT / "fonts" / "FONTS.json").read_text(encoding="utf-8"))
    for p in pins["fonts"]:
        licence = ROOT / p["licence_file"]
        assert licence.exists(), p["licence_file"]
        assert "SIL Open Font License" in licence.read_text(encoding="utf-8")
        assert p["licence"] == "OFL-1.1"


def test_raqm_is_required_and_its_absence_fails_clearly(monkeypatch):
    monkeypatch.setattr(G.features, "check", lambda name: False if name == "raqm" else True)
    with pytest.raises(G.GraphicsError) as e:
        G.require_raqm()
    assert "Raqm" in str(e.value)


def test_missing_font_fails_and_never_falls_back_to_dejavu(tmp_path):
    hi = dataclasses.replace(L.profile("hi"), font_regular=str(tmp_path / "missing.ttf"))
    with pytest.raises(G.GraphicsError) as e:
        G.load_font(hi, 40)
    assert "missing.ttf" in str(e.value) and "DejaVu" not in str(e.value)


def test_hindi_and_urdu_use_the_noto_fonts_not_dejavu():
    assert "NotoSansDevanagari" in L.profile("hi").font_regular
    assert "NotoNastaliqUrdu" in L.profile("ur").font_regular
    for code in ("hi", "ur"):
        assert "DejaVu" not in L.profile(code).font_regular
        assert "DejaVu" not in L.profile(code).font_bold


def test_text_direction_is_passed_to_the_shaper():
    assert G.text_kwargs(L.profile("ur")) == {"direction": "rtl", "language": "ur"}
    assert G.text_kwargs(L.profile("hi")) == {"direction": "ltr", "language": "hi"}


def test_title_and_label_strings_have_no_missing_glyphs_in_each_language():
    for code in ("hi", "ur"):
        p = L.profile(code)
        script = json.loads((ROOT / "fixtures" / p.fixture_script).read_text(encoding="utf-8"))
        strings = [script["title"], p.label_ai_reconstruction] + [c["title"] for c in script["chapters"]]
        for s in strings:
            assert G.missing_glyphs(s, p.font_regular) == [], (code, s)


def test_a_character_the_font_lacks_is_reported():
    missing = G.missing_glyphs("नमस्ते ക", L.profile("hi").font_regular)   # Malayalam letter KA
    assert missing == ["ക"]


def test_a_title_card_renders_for_each_language_without_clipping(tmp_path):
    for code in ("en", "hi", "ur"):
        p = L.profile(code)
        out = tmp_path / f"title_{code}.png"
        G.render_title({"title": "The Build"}, "Sample title", out, p)
        with Image.open(out) as im:
            assert im.size == (1920, 1080) and im.getbbox() is not None


def test_a_title_that_would_be_clipped_is_an_error(tmp_path):
    with pytest.raises(G.GraphicsError) as e:
        G.render_title({"title": "बहुत " * 80}, "Sample", tmp_path / "t.png", L.profile("hi"))
    assert "clipped" in str(e.value)


def test_urdu_label_renders_with_the_urdu_font(tmp_path):
    out = tmp_path / "label_ur.png"
    G.render_label(out, L.profile("ur").label_ai_reconstruction, L.profile("ur"))
    with Image.open(out) as im:
        assert im.size == (1920, 1080) and im.getbbox() is not None


def test_contact_sheet_label_is_shortened_to_fit_its_tile():
    font = G.load_font(L.profile("en"), 16)
    short = G.shorten_to_fit("S001", font, 300)
    long_text = G.shorten_to_fit("S" + "0" * 200, font, 300)
    assert short == "S001"
    assert long_text.endswith("…") and G.text_width(long_text, font) <= 300
