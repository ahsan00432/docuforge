"""Section 5: voice. Dry run keeps stubs (labelled with the planned engine). Urdu uses user recordings from
recordings/ur/<line_id>.wav and never falls back to another engine. Nothing is silently substituted."""
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import languages as L  # noqa: E402
from pipeline import qa  # noqa: E402
from pipeline import stages as S  # noqa: E402
from pipeline.errors import ValidationError  # noqa: E402
from pipeline.state import Manifest  # noqa: E402

SCRIPT = {"chapters": [{"id": "C1"}], "lines": [
    {"id": "L01", "chapter": "C1", "text": "ہر رات ایک اکیلی روشنی پانی پر گھومتی ہے۔", "claim_ids": []}]}


def _ctx(bundle, language, recordings, dry_run=True):
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    (bundle / "docs").mkdir(parents=True, exist_ok=True)
    (bundle / "media/audio/narration").mkdir(parents=True, exist_ok=True)
    return S.Ctx(bundle=bundle, temp=bundle.parent / "temp", cfg=cfg, manifest=Manifest(bundle),
                 fixtures=ROOT / "fixtures", dry_run=dry_run, auto_approve=dry_run,
                 log=lambda *_: None, settings={"language": language, "prompt": "", "sources": []},
                 recordings_dir=recordings)


def _write_recording(path: Path, sr=48000, seconds=2.0, amp=0.2):
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(sr * seconds)) / sr
    sf.write(path, (amp * np.sin(2 * np.pi * 180 * t)).astype(np.float32), sr, subtype="FLOAT")


def test_voice_source_uses_a_recording_when_present(tmp_path):
    rec = tmp_path / "ur" / "L01.wav"
    _write_recording(rec)
    assert S.voice_source(L.profile("ur"), "L01", tmp_path, dry_run=False) == ("recording", rec)


def test_urdu_never_falls_back_to_another_engine(tmp_path):
    assert S.voice_source(L.profile("ur"), "L01", tmp_path, dry_run=True) == ("stub", None)
    with pytest.raises(ValidationError):            # a real run must not borrow Kokoro or Chatterbox for Urdu
        S.voice_source(L.profile("ur"), "L01", tmp_path, dry_run=False)


def test_missing_urdu_recording_is_an_error_in_a_real_run(tmp_path):
    with pytest.raises(ValidationError) as e:
        S.voice_source(L.profile("ur"), "L02", tmp_path, dry_run=False)
    assert "recordings/ur/L02.wav" in str(e.value) or "ur/L02.wav" in str(e.value)


def test_real_run_for_english_uses_kokoro_and_hindi_still_refuses(tmp_path):
    # Item 6 (Phase 2) changed this: English real runs use Kokoro, loaded through model_fetch (test_kokoro.py).
    # Hindi has no verified engine in this build, so its real run is still refused.
    assert S.voice_source(L.profile("en"), "L01", tmp_path, dry_run=False) == ("kokoro", None)
    with pytest.raises(ValidationError) as e:
        S.voice_source(L.profile("hi"), "L01", tmp_path, dry_run=False)
    assert "not available in this build" in str(e.value)


def test_dry_run_labels_the_stub_with_the_planned_engine(tmp_path):
    ctx = _ctx(tmp_path / "en", "en", tmp_path / "rec")
    S.s03_narration(ctx, SCRIPT | {"lines": [dict(SCRIPT["lines"][0], text="Every night, a light.")]})
    text = " ".join(msg for _, msg in ctx.flags)
    assert "Kokoro" in text and "stub" in text


def test_recording_is_used_and_recorded_as_such(tmp_path):
    rec_dir = tmp_path / "rec"
    _write_recording(rec_dir / "ur" / "L01.wav")
    ctx = _ctx(tmp_path / "ur", "ur", rec_dir)
    S.s03_narration(ctx, SCRIPT)
    out = tmp_path / "ur" / "media/audio/narration/L01.wav"
    assert sf.info(out).samplerate == 48000
    record = (tmp_path / "ur" / "docs" / "narration_takes" / "L01.json")
    assert '"source": "recording"' in record.read_text(encoding="utf-8")


def test_recording_at_another_rate_is_resampled_to_the_mixer_rate(tmp_path):
    rec_dir = tmp_path / "rec"
    _write_recording(rec_dir / "ur" / "L01.wav", sr=44100, seconds=2.0)
    ctx = _ctx(tmp_path / "ur", "ur", rec_dir)
    S.s03_narration(ctx, SCRIPT)
    info = sf.info(tmp_path / "ur" / "media/audio/narration/L01.wav")
    assert info.samplerate == 48000 and abs(info.duration - 2.0) < 0.01


def test_silent_recording_is_rejected(tmp_path):
    rec_dir = tmp_path / "rec"
    (rec_dir / "ur").mkdir(parents=True)
    sf.write(rec_dir / "ur" / "L01.wav", np.zeros(48000, dtype=np.float32), 48000, subtype="FLOAT")
    ctx = _ctx(tmp_path / "ur", "ur", rec_dir)
    with pytest.raises(ValidationError) as e:
        S.s03_narration(ctx, SCRIPT)
    assert "silent" in str(e.value) or "too quiet" in str(e.value)


def test_changing_a_recording_changes_the_narration_step(tmp_path):
    rec_dir = tmp_path / "rec"
    _write_recording(rec_dir / "ur" / "L01.wav", amp=0.2)
    ctx = _ctx(tmp_path / "ur", "ur", rec_dir)
    S.s03_narration(ctx, SCRIPT)
    before = ctx.manifest.steps["s03_narration:L01"]["hash"]
    _write_recording(rec_dir / "ur" / "L01.wav", amp=0.3)
    ctx2 = _ctx(tmp_path / "ur", "ur", rec_dir)
    S.s03_narration(ctx2, SCRIPT)
    assert ctx2.manifest.steps["s03_narration:L01"]["hash"] != before


@pytest.mark.parametrize("code,fixture", [("en", "sample_script.json"), ("hi", "sample_script_hi.json"),
                                          ("ur", "sample_script_ur.json")])
def test_stub_recognizer_matches_its_reference_in_every_language(code, fixture):
    """Each line is read in its own language. Reading Hindi or Urdu digits with English words made every numbered
    line fail speech QA. Only the deliberate first-attempt miss on L03 may differ."""
    import json
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    for idx, ln in enumerate(json.loads((ROOT / "fixtures" / fixture).read_text(encoding="utf-8"))["lines"]):
        speech = qa.normalize_for_speech(ln["text"], code)
        _, rec = S.best_take(ln["id"], speech, idx, cfg["tts"], cfg["seed_base"], code)
        if ln["id"] != "L03":
            assert rec["attempts"][0]["errors"] == 0, (ln["id"], rec["attempts"][0])
