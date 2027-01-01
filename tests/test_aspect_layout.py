"""Item 2: clips, graphics, preview and timeline are laid out for 16:9, 9:16 and 1:1 without stretching."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import run  # noqa: E402
from pipeline import aspect as A  # noqa: E402
from pipeline import graphics as G  # noqa: E402
from pipeline import languages as L  # noqa: E402
from pipeline import qa  # noqa: E402
from pipeline import stages as S  # noqa: E402
from pipeline import xml_export as X  # noqa: E402
from pipeline.errors import ValidationError  # noqa: E402
from pipeline.resources import find_bin  # noqa: E402

SIZES = {"16:9": (1920, 1080), "9:16": (1080, 1920), "1:1": (1080, 1080)}
SHOT = {"id": "S001", "seed": 7, "visual_idea": "water pump, intake valve, piston stroke"}


def _probe(path):
    info = qa._ffprobe_json(path, ("-select_streams", "v:0", "-show_entries", "stream=width,height"))
    s = info["streams"][0]
    return s["width"], s["height"]


@pytest.mark.parametrize("aspect", SIZES)
def test_keyframe_is_drawn_at_the_frame_size(tmp_path, aspect):
    out = tmp_path / "k.png"
    S.render_keyframe(SHOT, out, A.frame_size(aspect))
    assert Image.open(out).size == SIZES[aspect]


@pytest.mark.parametrize("aspect", SIZES)
def test_title_card_is_the_frame_size_and_fits(tmp_path, aspect):
    out = tmp_path / "t.png"
    chapter = {"id": "C1", "title": "बहुत " * 6}       # long for a portrait frame: the font shrinks, it is not clipped
    G.render_title(chapter, "Sample", out, L.profile("hi"), A.frame_size(aspect))
    assert Image.open(out).size == SIZES[aspect]


def test_a_title_too_long_for_any_font_size_is_an_error(tmp_path):
    with pytest.raises(G.GraphicsError):
        G.render_title({"id": "C1", "title": "बहुत " * 400}, "x", tmp_path / "t.png", L.profile("hi"), (1080, 1920))


@pytest.mark.parametrize("aspect", SIZES)
def test_label_is_the_frame_size_and_inside_the_frame(tmp_path, aspect):
    out = tmp_path / "l.png"
    G.render_label(out, L.profile("ur").label_ai_reconstruction, L.profile("ur"), A.frame_size(aspect))
    im = Image.open(out)
    assert im.size == SIZES[aspect]
    assert im.getbbox() is not None                       # something was drawn


@pytest.mark.parametrize("aspect", SIZES)
def test_clip_renders_have_the_frame_size(tmp_path, aspect):
    ffmpeg = find_bin("ffmpeg")
    kf = tmp_path / "k.png"
    S.render_keyframe(SHOT, kf, A.frame_size(aspect))
    w, h = A.frame_size(aspect)
    for variant in (1, 2, 3):
        out = tmp_path / f"c{variant}.mp4"
        S.render_candidate(ffmpeg, kf, out, 12, variant, (w, h))
        assert _probe(out) == (w, h)
    still = tmp_path / "s.mp4"
    S.render_still(ffmpeg, kf, still, 12, (w, h))
    assert _probe(still) == (w, h)


def test_a_wide_source_is_cropped_to_portrait_not_stretched(tmp_path):
    """A 16:9 keyframe drawn into a 9:16 frame: a green bar 80 px wide in the source must keep its proportion
    (crop to fill: about 213 px wide). Stretching it would make it about 67 px wide."""
    src = np.zeros((720, 1280, 3), np.uint8)
    src[:, 600:680] = (0, 255, 0)
    kf = tmp_path / "wide.png"
    Image.fromarray(src).save(kf)
    out = tmp_path / "s.mp4"
    S.render_still(find_bin("ffmpeg"), kf, out, 2, (1080, 1920))
    cap = cv2.VideoCapture(str(out))
    ok, frame = cap.read()
    cap.release()
    assert ok
    row = frame[frame.shape[0] // 2].astype(int)
    green = np.where((row[:, 1] > 150) & (row[:, 0] < 100) & (row[:, 2] < 100))[0]
    assert len(green) > 0
    assert 190 <= len(green) <= 240, len(green)


def test_timeline_sequence_has_the_frame_size():
    seq = {"name": "t", "total_frames": 24, "size": (1080, 1920), "transitions": [],
           "video": {"V1": []}, "audio": {"A1": []}}
    root = X.build_xml_tree(seq).getroot()
    sc = root.find(".//video/format/samplecharacteristics")
    assert (sc.findtext("width"), sc.findtext("height")) == ("1080", "1920")


def test_delivery_must_match_the_aspect():
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    S.check_renderer_settings(dict(cfg, aspect="9:16", delivery=[1080, 1920]))
    with pytest.raises(ValidationError):
        S.check_renderer_settings(dict(cfg, aspect="9:16", delivery=[1920, 1080]))


def test_dry_run_in_portrait_is_accepted_and_uses_the_portrait_delivery(tmp_path, monkeypatch):
    seen = {}

    def fake_dry_run(args, cfg, bundle, temp, out, settings):
        seen.update(aspect=settings["aspect"], delivery=cfg["delivery"])
        return 0

    monkeypatch.setattr(run, "cmd_dry_run", fake_dry_run)
    assert run.main(["dry-run", "--aspect", "9:16", "--out", str(tmp_path / "o")]) == 0
    assert seen == {"aspect": "9:16", "delivery": [1080, 1920]}


@pytest.mark.parametrize("aspect", SIZES)
def test_the_real_fixture_titles_fit_every_aspect(tmp_path, aspect):
    """Regression: a dry run at 9:16 clipped 'The Light Goes Quiet' by 2 px. Use the real script's titles."""
    import json
    script = json.loads((ROOT / "fixtures" / "sample_script.json").read_text(encoding="utf-8"))
    p = L.profile("en")
    for ch in script["chapters"]:
        G.render_title(ch, script["title"], tmp_path / f"{ch['id']}.png", p, A.frame_size(aspect))
    G.render_label(tmp_path / "label.png", p.label_ai_reconstruction, p, A.frame_size(aspect))
