"""Bug 8: stub clips must be rendered at the 1920x1080 timeline size, and the QA note must say so."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import qa, stages as S  # noqa: E402
from pipeline.resources import find_bin  # noqa: E402

SHOT = {"id": "S001", "gen_frames": 49, "seed": 1010, "visual_idea": "lamp", "is_reconstruction": False}


@pytest.fixture
def keyframe(tmp_path):
    p = tmp_path / "kf.png"
    S.render_keyframe(SHOT, p)
    return p


def _size(path):
    info = qa.video_frames(path)
    return info["width"], info["height"]


def test_candidate_is_rendered_at_1920x1080(keyframe, tmp_path):
    out = tmp_path / "c1.mp4"
    S.render_candidate(find_bin("ffmpeg"), keyframe, out, 49, 1)
    assert _size(out) == (1920, 1080)


def test_candidate_3_is_rendered_at_1920x1080(keyframe, tmp_path):
    out = tmp_path / "c3.mp4"
    S.render_candidate(find_bin("ffmpeg"), keyframe, out, 49, 3)
    assert _size(out) == (1920, 1080)


def test_still_fallback_is_rendered_at_1920x1080(keyframe, tmp_path):
    out = tmp_path / "still.mp4"
    S.render_still(find_bin("ffmpeg"), keyframe, out, 49)
    assert _size(out) == (1920, 1080)


def test_validator_rejects_wrong_size(keyframe, tmp_path):
    out = tmp_path / "c1.mp4"
    S.render_candidate(find_bin("ffmpeg"), keyframe, out, 49, 1)
    assert qa.validate_video(out, expect_frames=49, expect_size=(1920, 1080))
    assert not qa.validate_video(out, expect_frames=49, expect_size=(1280, 720))


def test_qa_note_matches_what_is_rendered():
    note = S.STUB_NOTES["upscale"]
    assert "Premiere scales" not in note and "1280x720" not in note.split("Clips")[0]
    assert "1920x1080" in note
