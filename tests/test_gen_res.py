"""Phase 1, item 5: GEN_RES (360p | 480p) sets the size of the generated footage for each aspect ratio.

The keyframes and the AI-style candidates are made at that size; the selected clip is scaled to the delivery
frame with lanczos, cropped to fill (never stretched). Titles, labels and the preview stay at the frame size."""
import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import aspect as A  # noqa: E402
from pipeline import qa  # noqa: E402
from pipeline import stages as S  # noqa: E402
from pipeline.resources import find_bin  # noqa: E402
from pipeline.state import Manifest  # noqa: E402

ASPECTS = ("16:9", "9:16", "1:1")
RES = ("360p", "480p")
SHOT = {"id": "S001", "gen_frames": 12, "len_frames": 12, "seed": 1010, "visual_idea": "lamp room",
        "chapter": "C1", "kind": "line", "start": 0, "end": 12, "is_reconstruction": False, "line_id": "L01",
        "type": "medium", "camera_move": "slow push-in"}


def _ctx(root, aspect, res):
    b = root / "project_bundle"
    (b / "docs").mkdir(parents=True)
    cfg = {"min_bytes": {"png": 1000, "mp4": 1000, "json": 2}, "candidates_default": 2, "candidates_max": 3,
           "transitions": {"fade_sec": 1.0}}
    return S.Ctx(bundle=b, temp=root / "temp", cfg=cfg, manifest=Manifest(b), fixtures=ROOT / "fixtures",
                 dry_run=True, auto_approve=True, log=lambda *_: None,
                 settings={"aspect": aspect, "gen_res": res, "language": "en"})


def test_generated_size_table_matches_the_spec():
    assert A.gen_frame_size("16:9", "360p") == (640, 360)
    assert A.gen_frame_size("9:16", "360p") == (360, 640)
    assert A.gen_frame_size("1:1", "360p") == (360, 360)
    assert A.gen_frame_size("16:9", "480p") == (854, 480)
    assert A.gen_frame_size("9:16", "480p") == (480, 854)
    assert A.gen_frame_size("1:1", "480p") == (480, 480)


@pytest.mark.parametrize("aspect", ASPECTS)
@pytest.mark.parametrize("res", RES)
def test_generated_size_is_even_smaller_and_keeps_the_orientation(aspect, res):
    w, h = A.gen_frame_size(aspect, res)
    dw, dh = A.frame_size(aspect)
    assert w % 2 == 0 and h % 2 == 0                     # yuv420p needs even sizes
    assert w < dw and h < dh                              # generated smaller; the frame is filled by scaling
    assert (w > h) == (dw > dh) and (w < h) == (dw < dh) and (w == h) == (dw == dh)


def test_an_unknown_resolution_or_aspect_is_refused():
    with pytest.raises(ValueError):
        A.gen_frame_size("16:9", "720p")
    with pytest.raises(ValueError):
        A.gen_frame_size("4:3", "360p")


def test_candidate_zooms_at_the_generated_size_then_scales_with_lanczos_to_the_frame():
    vf = S._candidate_vf((640, 360), (1920, 1080), 1, 12)
    assert "zoompan=" in vf and "s=640x360" in vf
    assert "scale=1920:1080:flags=lanczos:force_original_aspect_ratio=increase,crop=1920:1080" in vf
    assert vf.index("zoompan=") < vf.index("lanczos")     # scaled after the zoom, never stretched
    assert "lanczos" not in S._candidate_vf((1920, 1080), (1920, 1080), 1, 12)   # no scale when already there


def test_still_fallback_is_scaled_the_same_way():
    vf = S._still_vf((640, 360), (1920, 1080))
    assert "flags=lanczos:force_original_aspect_ratio=increase,crop=1920:1080" in vf
    assert "lanczos" not in S._still_vf((1080, 1920), (1080, 1920))


@pytest.mark.parametrize("aspect,res", [(a, r) for a in ASPECTS for r in RES])
def test_keyframes_are_drawn_at_gen_res_and_every_candidate_is_the_frame_size(tmp_path, aspect, res):
    ctx = _ctx(tmp_path, aspect, res)
    S.s05_keyframes(ctx, [SHOT], {})
    kf = ctx.p("media", "keyframes", "S001.png")
    assert Image.open(kf).size == A.gen_frame_size(aspect, res)
    cands = S._generate_candidates(ctx, find_bin("ffmpeg"), SHOT, kf)
    assert cands
    for c in cands:
        assert qa.video_size(c["path"]) == A.frame_size(aspect), c["name"]


def test_changing_gen_res_re_renders_the_keyframe_and_changes_the_footage_inputs(tmp_path):
    ctx = _ctx(tmp_path, "16:9", "360p")
    S.s05_keyframes(ctx, [SHOT], {})
    assert Image.open(ctx.p("media", "keyframes", "S001.png")).size == (640, 360)
    ctx.settings["gen_res"] = "480p"
    S.s05_keyframes(ctx, [SHOT], {})
    assert Image.open(ctx.p("media", "keyframes", "S001.png")).size == (854, 480)
    a = S.generation_inputs(_ctx(tmp_path / "a", "16:9", "360p"), SHOT, "kf")
    b = S.generation_inputs(_ctx(tmp_path / "b", "16:9", "480p"), SHOT, "kf")
    assert a != b
