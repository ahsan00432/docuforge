"""Phase 2, item 7: faster-whisper large-v3-turbo as the speech check (CUDA first, CPU int8 fallback with a warning).

The faster-whisper package and the model download are replaced with fakes; no model runs here. Checked: the pinned
model is the one fetched, the device and compute type follow gpu.whisper_settings, the fallbacks are flagged,
the audio is resampled to 16 kHz with the language set explicitly, and a wrong transcript really fails a take.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import asr  # noqa: E402
from pipeline import model_fetch as M  # noqa: E402
from pipeline import stages as S  # noqa: E402
from pipeline import tts  # noqa: E402
from pipeline.state import Manifest  # noqa: E402

WHISPER_SHA = "4df90f75321148c3a29a9e2351b7ddf8f5b115a8"   # deepdml/faster-whisper-large-v3-turbo-ct2, HF API
SCRIPT = {"chapters": [{"id": "C1"}], "lines": [
    {"id": "L01", "chapter": "C1", "text": "Every night, a light turns on the water.", "claim_ids": []}]}


class FakeSegment:
    def __init__(self, text):
        self.text = text


class FakeWhisper:
    fail_compute = set()     # compute types that raise at construction (to test the fallback)
    instances = []

    def __init__(self, model_size_or_path, device="auto", device_index=0, compute_type="default", **kw):
        if compute_type in FakeWhisper.fail_compute:
            raise ValueError(f"compute type {compute_type} not supported on this device")
        self.path, self.device, self.compute_type = model_size_or_path, device, compute_type
        self.calls = []
        self.words = None
        FakeWhisper.instances.append(self)

    def transcribe(self, audio, language=None, beam_size=5, **kw):
        self.calls.append((audio, language))
        text = self.words if self.words is not None else "Every night, a light turns on the water."
        return iter([FakeSegment(" " + text)]), SimpleNamespace(language=language)


@pytest.fixture
def fakes(monkeypatch, tmp_path):
    rec = SimpleNamespace(fetched=[], models_dir=tmp_path / "models", cuda=True, fp16=True)
    FakeWhisper.fail_compute = set()
    FakeWhisper.instances = []

    def fake_fetch(spec, models_dir, **kw):
        rec.fetched.append((spec.name, spec.repo, spec.revision))
        d = Path(models_dir) / spec.name
        d.mkdir(parents=True, exist_ok=True)
        return {"name": spec.name}

    class FakeKModel:
        def __init__(self, **kw):
            pass

        def to(self, device):
            return self

        def eval(self):
            return self

    class FakePipe:
        def __init__(self, **kw):
            pass

        def __call__(self, text, voice=None, speed=1, **kw):
            audio = (0.2 * np.sin(np.linspace(0, 200, 24000))).astype(np.float32)
            yield SimpleNamespace(audio=audio)

    monkeypatch.setattr(tts, "fetch_model", lambda spec, models_dir, **kw: fake_fetch(spec, models_dir, **kw))
    monkeypatch.setattr(asr, "fetch_model", lambda spec, models_dir, **kw: fake_fetch(spec, models_dir, **kw))
    monkeypatch.setattr(tts, "_import_kokoro", lambda: SimpleNamespace(KModel=FakeKModel, KPipeline=FakePipe))
    monkeypatch.setattr(asr, "_import_faster_whisper", lambda: SimpleNamespace(WhisperModel=FakeWhisper))
    monkeypatch.setattr(asr, "cuda_available", lambda: rec.cuda)
    monkeypatch.setattr(asr, "fp16_ok", lambda: rec.fp16)
    return rec


def _ctx(bundle, language, dry_run, models_dir):
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    (bundle / "docs").mkdir(parents=True, exist_ok=True)
    (bundle / "media/audio/narration").mkdir(parents=True, exist_ok=True)
    ctx = S.Ctx(bundle=bundle, temp=bundle.parent / "temp", cfg=cfg, manifest=Manifest(bundle),
                fixtures=ROOT / "fixtures", dry_run=dry_run, auto_approve=dry_run,
                log=lambda *_: None, settings={"language": language, "prompt": "", "sources": []},
                recordings_dir=models_dir / "no-recordings", models_dir=models_dir)
    return ctx


def test_whisper_is_in_the_manifest_with_the_verified_revision():
    spec = M.spec_by_name("whisper")
    assert spec.repo == "deepdml/faster-whisper-large-v3-turbo-ct2" and spec.revision == WHISPER_SHA
    assert spec.license == "mit"
    assert {"model.bin", "config.json", "tokenizer.json", "vocabulary.json"} <= {f.path for f in spec.files}


def test_load_on_cuda_uses_float16_and_the_fetched_model(fakes):
    eng = asr.load_whisper(fakes.models_dir, "en", cuda=True)
    assert fakes.fetched == [("whisper", "deepdml/faster-whisper-large-v3-turbo-ct2", WHISPER_SHA)]
    inst = FakeWhisper.instances[-1]
    assert (inst.device, inst.compute_type) == ("cuda", "float16")
    assert inst.path.endswith("whisper")               # a local folder, not a hub id
    assert eng.warnings == []


def test_float16_refused_falls_back_to_int8_float16_with_a_warning(fakes):
    fakes.fp16 = False
    eng = asr.load_whisper(fakes.models_dir, "en", cuda=True)
    assert FakeWhisper.instances[-1].compute_type == "int8_float16"
    assert any("int8_float16" in w for w in eng.warnings)


def test_a_float16_load_error_on_cuda_retries_with_int8_float16_and_says_so(fakes):
    FakeWhisper.fail_compute = {"float16"}
    eng = asr.load_whisper(fakes.models_dir, "en", cuda=True)
    assert FakeWhisper.instances[-1].compute_type == "int8_float16"
    assert any("int8_float16" in w for w in eng.warnings)


def test_cpu_is_int8_and_flagged(fakes):
    eng = asr.load_whisper(fakes.models_dir, "en", cuda=False)
    inst = FakeWhisper.instances[-1]
    assert (inst.device, inst.compute_type) == ("cpu", "int8")
    assert any("CPU int8 fallback" in w for w in eng.warnings)


def test_transcribe_sends_16k_audio_with_the_language_set(fakes):
    eng = asr.load_whisper(fakes.models_dir, "en", cuda=True)
    wav48 = np.zeros(48000, dtype=np.float32)
    words = asr.transcribe_words(eng, wav48, "en")
    audio, lang = FakeWhisper.instances[-1].calls[0]
    assert lang == "en"                                 # never auto-detected
    assert audio.dtype == np.float32 and abs(len(audio) - 16000) <= 2   # one second at 16 kHz
    assert words == "Every night, a light turns on the water.".split()


def test_a_real_english_run_uses_whisper_as_the_speech_check(tmp_path, fakes):
    ctx = _ctx(tmp_path / "en", "en", dry_run=False, models_dir=fakes.models_dir)
    S.s03_narration(ctx, SCRIPT)
    record = (tmp_path / "en" / "docs" / "narration_takes" / "L01.json").read_text(encoding="utf-8")
    assert '"source": "kokoro"' in record
    assert "faster-whisper large-v3-turbo" in record and '"asr": "stub"' not in record
    assert any(r[0] == "whisper" for r in fakes.fetched)


def test_a_cpu_run_is_flagged_in_the_narration_flags(tmp_path, fakes):
    fakes.cuda = False
    ctx = _ctx(tmp_path / "en", "en", dry_run=False, models_dir=fakes.models_dir)
    S.s03_narration(ctx, SCRIPT)
    text = " ".join(msg for _, msg in ctx.flags)
    assert "CPU int8 fallback" in text


def test_a_wrong_transcript_fails_the_take(tmp_path, fakes, monkeypatch):
    """The check is real: when the recognizer hears other words, the take is not accepted."""
    monkeypatch.setattr(FakeWhisper, "transcribe",
                        lambda self, audio, language=None, **kw: (iter([FakeSegment(" completely different words "
                                                                                    "spoken here now")]),
                                                                  None))
    ctx = _ctx(tmp_path / "en", "en", dry_run=False, models_dir=fakes.models_dir)
    S.s03_narration(ctx, SCRIPT)
    record = (tmp_path / "en" / "docs" / "narration_takes" / "L01.json").read_text(encoding="utf-8")
    assert '"status": "needs_review"' in record
