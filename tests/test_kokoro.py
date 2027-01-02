"""Phase 2, item 6: Kokoro English through pipeline/model_fetch.py (pinned revision).

Nothing is downloaded and the real `kokoro` package is not needed: the fetch and the package are replaced with
fakes that record how they were called. What is checked: the pinned revision and files, the local-only loading
(no network call after the fetch), the 24 kHz -> 48 kHz conversion, the real English run, and that a real run
for Hindi is still refused.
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

from pipeline import languages as L  # noqa: E402
from pipeline import model_fetch as M  # noqa: E402
from pipeline import stages as S  # noqa: E402
from pipeline import tts  # noqa: E402
from pipeline.errors import ValidationError  # noqa: E402
from pipeline.state import Manifest  # noqa: E402

KOKORO_SHA = "f3ff3571791e39611d31c381e3a41a3af07b4987"   # hexgrad/Kokoro-82M, checked on the HF API
SCRIPT = {"chapters": [{"id": "C1"}], "lines": [
    {"id": "L01", "chapter": "C1", "text": "Every night, a light turns on the water.", "claim_ids": []}]}


class FakePipe:
    def __init__(self, repo_id, lang_code, model=None, **kw):
        self.repo_id, self.lang_code, self.model = repo_id, lang_code, model
        self.calls = []

    def __call__(self, text, voice=None, speed=1, **kw):
        self.calls.append((text, voice, speed))
        # Kokoro yields (graphemes, phonemes, audio) results; audio is 24 kHz.
        audio = (0.2 * np.sin(np.linspace(0, 200, 24000))).astype(np.float32)   # one second
        yield SimpleNamespace(audio=audio, graphemes=text, phonemes="", output=None)


class FakeModel:
    def __init__(self, repo_id=None, config=None, model=None, **kw):
        self.repo_id, self.config, self.weights = repo_id, config, model
        self.device_moved = None

    def to(self, device):
        self.device_moved = device
        return self

    def eval(self):
        return self


@pytest.fixture
def fake_kokoro(monkeypatch, tmp_path):
    """Replaces the kokoro package and the model fetch. Returns the recorder."""
    rec = SimpleNamespace(fetched=[], models=[], pipes=[])
    mdir = tmp_path / "models"

    def fake_fetch(spec, models_dir, **kw):
        rec.fetched.append((spec.name, spec.repo, spec.revision))
        d = Path(models_dir) / spec.name
        for f in spec.files:
            p = d / f.path
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"x")
        return {"name": spec.name}

    def make_model(**kw):
        m = FakeModel(**kw)
        rec.models.append(m)
        return m

    def make_pipe(**kw):
        p = FakePipe(**kw)
        rec.pipes.append(p)
        return p

    module = SimpleNamespace(KModel=make_model, KPipeline=make_pipe)
    monkeypatch.setattr(tts, "fetch_model", fake_fetch)
    monkeypatch.setattr(tts, "_import_kokoro", lambda: module)
    # The speech check (item 7) is faked as well, so these tests need no Whisper package or GPU.
    from pipeline import asr

    class FakeWhisper:
        def __init__(self, path, device="cpu", compute_type="int8", **kw):
            self.device, self.compute_type = device, compute_type

        def transcribe(self, audio, language=None, **kw):
            seg = SimpleNamespace(text=" Every night, a light turns on the water.")
            return iter([seg]), None

    def fake_asr_fetch(spec, models_dir, **kw):
        (Path(models_dir) / spec.name).mkdir(parents=True, exist_ok=True)
        return {"name": spec.name}

    monkeypatch.setattr(asr, "fetch_model", fake_asr_fetch)
    monkeypatch.setattr(asr, "_import_faster_whisper", lambda: SimpleNamespace(WhisperModel=FakeWhisper))
    monkeypatch.setattr(asr, "cuda_available", lambda: True)
    monkeypatch.setattr(asr, "fp16_ok", lambda: True)
    rec.models_dir = mdir
    return rec


def _ctx(bundle, language, dry_run, models_dir, factory=None):
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    (bundle / "docs").mkdir(parents=True, exist_ok=True)
    (bundle / "media/audio/narration").mkdir(parents=True, exist_ok=True)
    return S.Ctx(bundle=bundle, temp=bundle.parent / "temp", cfg=cfg, manifest=Manifest(bundle),
                 fixtures=ROOT / "fixtures", dry_run=dry_run, auto_approve=dry_run,
                 log=lambda *_: None, settings={"language": language, "prompt": "", "sources": []},
                 recordings_dir=models_dir / "no-recordings", models_dir=models_dir, tts_factory=factory)


def test_kokoro_is_in_the_manifest_with_the_verified_revision_and_files():
    spec = M.spec_by_name("kokoro")
    assert spec.repo == "hexgrad/Kokoro-82M" and spec.revision == KOKORO_SHA
    assert spec.license == "apache-2.0"
    paths = {f.path for f in spec.files}
    assert {"kokoro-v1_0.pth", "config.json", "voices/af_heart.pt"} <= paths
    assert M.check_manifest_shape() == []


def test_load_kokoro_fetches_through_model_fetch_and_loads_local_files_only(fake_kokoro):
    eng = tts.load_kokoro(fake_kokoro.models_dir, "cuda")
    assert fake_kokoro.fetched == [("kokoro", "hexgrad/Kokoro-82M", KOKORO_SHA)]
    m = fake_kokoro.models[0]
    assert m.repo_id == "hexgrad/Kokoro-82M"
    assert m.config.endswith("kokoro/config.json") and m.weights.endswith("kokoro/kokoro-v1_0.pth")
    assert m.device_moved == "cuda"
    pipe = fake_kokoro.pipes[0]
    assert pipe.lang_code == "a" and pipe.model is m          # American English; the loaded model is reused
    assert eng.voice_path.endswith("kokoro/voices/af_heart.pt")   # a local file: no hub call at synthesis time


def test_synth_returns_48k_mono_float32(fake_kokoro):
    eng = tts.load_kokoro(fake_kokoro.models_dir, "cpu")
    wav = eng.synth("Every night, a light.")
    assert wav.dtype == np.float32 and wav.ndim == 1
    assert abs(len(wav) / tts.SR - 1.0) < 0.01          # one second at 24 kHz is one second at 48 kHz
    assert fake_kokoro.pipes[0].calls[0][1].endswith("voices/af_heart.pt")


def test_each_attempt_has_its_own_speed_so_a_retry_is_not_a_repeat():
    speeds = [tts.attempt_speed(a) for a in range(1, 6)]
    assert len(set(speeds)) == 5 and all(0.8 <= s <= 1.2 for s in speeds)


def test_a_real_english_run_uses_kokoro_and_records_it(tmp_path, fake_kokoro):
    ctx = _ctx(tmp_path / "en", "en", dry_run=False, models_dir=fake_kokoro.models_dir)
    S.s03_narration(ctx, SCRIPT)
    out = tmp_path / "en" / "media/audio/narration/L01.wav"
    assert sf.info(out).samplerate == 48000
    record = (tmp_path / "en" / "docs" / "narration_takes" / "L01.json").read_text(encoding="utf-8")
    assert '"source": "kokoro"' in record
    assert fake_kokoro.fetched, "the model must come through model_fetch"


def test_the_speech_check_is_whisper_not_the_stub(tmp_path, fake_kokoro):
    """Item 7: the real English run checks each take with faster-whisper (its fake here), never the stub."""
    ctx = _ctx(tmp_path / "en", "en", dry_run=False, models_dir=fake_kokoro.models_dir)
    S.s03_narration(ctx, SCRIPT)
    record = (tmp_path / "en" / "docs" / "narration_takes" / "L01.json").read_text(encoding="utf-8")
    assert "faster-whisper large-v3-turbo" in record and '"asr": "stub"' not in record


def test_a_failed_download_stops_the_real_run_with_a_clear_error(tmp_path, monkeypatch):
    def broken(spec, models_dir, **kw):
        raise M.FetchError("download failed after 3 attempts: URLError")
    monkeypatch.setattr(tts, "fetch_model", broken)
    ctx = _ctx(tmp_path / "en", "en", dry_run=False, models_dir=tmp_path / "models")
    with pytest.raises(ValidationError, match="Kokoro"):
        S.s03_narration(ctx, SCRIPT)


def test_dry_run_never_loads_kokoro(tmp_path, fake_kokoro):
    ctx = _ctx(tmp_path / "en", "en", dry_run=True, models_dir=fake_kokoro.models_dir)
    S.s03_narration(ctx, SCRIPT)
    assert fake_kokoro.fetched == [] and fake_kokoro.models == []


def test_hindi_real_run_is_still_refused(tmp_path):
    with pytest.raises(ValidationError) as e:
        S.voice_source(L.profile("hi"), "L01", tmp_path, dry_run=False)
    assert "not available in this build" in str(e.value)
