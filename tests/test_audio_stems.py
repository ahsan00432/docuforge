"""Item 1: the audio the timeline references (stems) is the same level as the preview mix.

Premiere plays the stems at 0 dB, so their sum must equal mix_master.wav that the preview uses.
"""
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import stages as S  # noqa: E402
from pipeline.state import Manifest  # noqa: E402

SR = S.SR
FPS = S.timing.FPS
TOTAL = 240                       # 10 seconds at 24 fps
STARTS = {"L1": 24, "L2": 120}    # line starts (frames)
DURS = {"L1": 2.0, "L2": 2.0}


def _bundle(tmp_path):
    b = tmp_path / "project_bundle"
    (b / "media/audio/narration").mkdir(parents=True)
    t = np.arange(int(2.0 * SR)) / SR
    for lid, amp in (("L1", 0.31), ("L2", 0.12)):   # different levels, so a gain is needed
        sf.write(b / "media/audio/narration" / f"{lid}.wav", (amp * np.sin(2 * np.pi * 180 * t)).astype(np.float32),
                 SR, subtype="FLOAT")
    cfg = {"min_bytes": {"wav": 1000}, "tts": {"min_rms": 0.005},   # same keys as config.yaml
           "transitions": {"dissolve_sec": 0.5, "dip_sec": 1.0, "fade_sec": 1.0}}
    ctx = S.Ctx(bundle=b, temp=tmp_path / "temp", cfg=cfg,
                manifest=Manifest(b), fixtures=ROOT / "fixtures", dry_run=True, auto_approve=True,
                log=lambda *_: None)
    S.s08_sound(ctx, STARTS, TOTAL, DURS)
    return b


def _read(b, rel):
    data, _ = sf.read(b / rel, dtype="float64")
    return data


def test_stems_sum_to_the_preview_master(tmp_path):
    b = _bundle(tmp_path)
    stems = [_read(b, "media/audio/narration_mix.wav"), _read(b, "media/audio/music/music_ducked.wav"),
             _read(b, "media/audio/ambience/ambience.wav")]
    master = _read(b, "media/audio/mix_master.wav")
    n = min(len(master), *[len(s) for s in stems])
    total = sum(s[:n] for s in stems)
    assert np.max(np.abs(total - master[:n])) < 1e-5


def test_master_level_is_the_documented_target(tmp_path):
    b = _bundle(tmp_path)
    master = _read(b, "media/audio/mix_master.wav")
    dbfs = 20 * np.log10(np.sqrt(np.mean(master ** 2)))
    assert abs(dbfs - (-20.0)) < 0.2, dbfs


def test_timeline_narration_is_the_scaled_stem_for_the_whole_timeline(tmp_path):
    shot = {"id": "S001", "kind": "silent", "chapter": "C1", "line_id": None, "start": 0, "end": TOTAL,
            "len_frames": TOTAL, "gen_frames": TOTAL + 25, "is_reconstruction": False}
    seq = S.build_sequence(tmp_path / "project_bundle", [shot], STARTS, {"title": "T", "chapters": [], "lines": [
        {"id": "L1", "text": "a"}, {"id": "L2", "text": "b"}]}, DURS, TOTAL)
    a1 = seq["audio"]["A1"]
    assert len(a1) == 1
    assert a1[0]["path"].name == "narration_mix.wav"
    assert (a1[0]["start"], a1[0]["end"]) == (0, TOTAL)
