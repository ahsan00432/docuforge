"""Item 5: the text on stub keyframes is drawn with the language's own font.

The stub keyframe carries the shot id and the shot's idea. For silent shots the idea is the chapter title, which is
in Hindi or Urdu in those fixtures, so it must use the language font (not DejaVu, which has no Devanagari or Arabic
script and draws boxes)."""
import json
import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import graphics, languages, stages as S, timing  # noqa: E402


def _shots(fixture):
    d = json.loads((ROOT / "fixtures" / fixture).read_text(encoding="utf-8"))
    durations = {ln["id"]: 2.0 for ln in d["lines"]}
    shots, _ = timing.build_plan(d["chapters"], d["lines"], durations)
    return shots


@pytest.mark.parametrize("lang,fixture", [("hi", "sample_script_hi.json"), ("ur", "sample_script_ur.json")])
def test_every_keyframe_text_has_glyphs_in_the_language_font(lang, fixture):
    prof = languages.profile(lang)
    for shot in _shots(fixture):
        text = S.keyframe_text(shot)
        assert graphics.missing_glyphs(text, prof.font_regular) == [], (shot["id"], text)


@pytest.mark.parametrize("lang,fixture", [("hi", "sample_script_hi.json"), ("ur", "sample_script_ur.json")])
def test_the_dejavu_font_would_have_drawn_boxes_for_these_titles(lang, fixture):
    """Documents the bug: the old keyframe font cannot draw the chapter titles in these languages."""
    shots = _shots(fixture)
    silent = [s for s in shots if s["kind"] == "silent"]
    assert any(graphics.missing_glyphs(S.keyframe_text(s), S.FONT_R) for s in silent)


@pytest.mark.parametrize("lang,fixture", [("hi", "sample_script_hi.json"), ("ur", "sample_script_ur.json")])
def test_keyframes_render_in_the_language_font(lang, fixture, tmp_path):
    prof = languages.profile(lang)
    shot = [s for s in _shots(fixture) if s["kind"] == "silent"][0]
    out = tmp_path / "kf.png"
    S.render_keyframe(shot, out, (1920, 1080), prof)     # raises if the text is clipped
    assert Image.open(out).size == (1920, 1080)


def test_english_keyframe_text_is_unchanged():
    shot = {"id": "S001", "visual_idea": "dark sea, a distant beam"}
    assert S.keyframe_text(shot) == "S001  dark sea, a distant beam"
