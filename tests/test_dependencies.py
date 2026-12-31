"""Bug 3: every step whose output depends on file content must key on that content.

Changing a selected clip, or the narration, must change the key of the preview, the sound mix and
the export, so none of them is skipped as "unchanged".
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import stages as S  # noqa: E402
from pipeline.state import Manifest  # noqa: E402


def _ctx(bundle: Path):
    cfg = {"tts": {}, "min_bytes": {}, "seed_base": 1000, "transitions": {"dissolve_sec": 0.5, "dip_sec": 1.0, "fade_sec": 1.0}}
    return S.Ctx(bundle=bundle, temp=bundle.parent / "temp", cfg=cfg, manifest=Manifest(bundle),
                 fixtures=ROOT / "fixtures", dry_run=True, auto_approve=True, log=lambda *_: None)


@pytest.fixture
def bundle(tmp_path):
    b = tmp_path / "project_bundle"
    for d in ("media/video/selected", "media/audio/narration"):
        (b / d).mkdir(parents=True)
    (b / "media/video/selected/S001.mp4").write_bytes(b"clip-A" * 100)
    (b / "media/audio/narration/L01.wav").write_bytes(b"narr-A" * 100)
    (b / "media/audio/mix_master.wav").write_bytes(b"mix-A" * 100)
    return b


SHOTS = [{"id": "S001", "is_reconstruction": False, "chapter": "C1", "start": 0, "media_in": 0, "len_frames": 24}]


def test_preview_key_changes_when_selected_clip_changes(bundle):
    ctx = _ctx(bundle)
    before = S.finish_inputs(ctx, SHOTS, 24)
    (bundle / "media/video/selected/S001.mp4").write_bytes(b"clip-B" * 100)   # what an override does
    assert S.finish_inputs(ctx, SHOTS, 24) != before


def test_preview_key_changes_when_mix_changes(bundle):
    ctx = _ctx(bundle)
    before = S.finish_inputs(ctx, SHOTS, 24)
    (bundle / "media/audio/mix_master.wav").write_bytes(b"mix-B" * 100)
    assert S.finish_inputs(ctx, SHOTS, 24) != before


def test_sound_key_changes_when_narration_audio_changes(bundle):
    ctx = _ctx(bundle)
    starts = {"L01": 0}
    before = S.sound_inputs(ctx, "mix_master", starts, 24, {"L01": 1.0})
    (bundle / "media/audio/narration/L01.wav").write_bytes(b"narr-B" * 100)  # same duration, new audio
    assert S.sound_inputs(ctx, "mix_master", starts, 24, {"L01": 1.0}) != before


def test_export_key_changes_when_clip_changes(bundle):
    ctx = _ctx(bundle)
    seq = {"name": "t", "total_frames": 24,
           "video": {"V1": [{"id": "v1_S001", "path": bundle / "media/video/selected/S001.mp4"}]},
           "audio": {"A1": [{"id": "a1_L01", "path": bundle / "media/audio/narration/L01.wav"}]}}
    before = S.export_inputs(ctx, seq)
    (bundle / "media/video/selected/S001.mp4").write_bytes(b"clip-B" * 100)
    assert S.export_inputs(ctx, seq) != before
