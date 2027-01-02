"""tools/gpu_smoke.py: the Kaggle check for items 6-8. Tested with fakes here; the real check is the Kaggle cell."""
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SPEC = importlib.util.spec_from_file_location("gpu_smoke", ROOT / "tools" / "gpu_smoke.py")
G = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(G)

from pipeline import gpu  # noqa: E402


class FakeEngine:
    def __init__(self, log):
        self.log = log

    def synth(self, text, speed=1.0):
        self.log.append(("synth", text))
        return np.zeros(48000, dtype=np.float32)


class FakeModel:
    def __init__(self, log, heard):
        self.log, self.heard = log, heard

    def transcribe(self, audio, language=None, beam_size=5):
        self.log.append(("transcribe", language, len(audio)))
        return iter([SimpleNamespace(text=" " + " ".join(self.heard))]), None


class FakeRecognizer:
    label = "faster-whisper large-v3-turbo (cuda, float16)"
    warnings = []

    def __init__(self, log, heard):
        self.log, self.heard = log, heard
        self.model = FakeModel(log, heard)


def _run(heard, log_lines=None, events=None):
    events = [] if events is None else events
    lines = [] if log_lines is None else log_lines
    pool = gpu.GpuPool(["cuda:0"], log=lines.append, vram=lambda d: f"VRAM {d} 1/15360 MB")

    def load_tts(models_dir, device, log=print):
        events.append(("load kokoro", device))
        return FakeEngine(events)

    def load_asr(models_dir, language, log=print, device=None):
        events.append(("load whisper", device, language))
        return FakeRecognizer(events, heard)

    def unload_tts(e):
        events.append(("unload kokoro", None))

    def unload_asr(e):
        events.append(("unload whisper", None))

    return G.run(Path("/tmp/models-unused"), out=lines.append, pool=pool,
                 tts_load=load_tts, asr_load=load_asr, unload_tts=unload_tts, unload_asr=unload_asr), events, lines


def test_kokoro_is_unloaded_before_whisper_loads_and_each_step_logs_vram():
    result, events, lines = _run(heard=G.TEXT.split())
    assert [e[0] for e in events] == ["load kokoro", "synth", "unload kokoro", "load whisper", "transcribe",
                                      "unload whisper"]
    assert events[0][1] == "cuda:0" and events[3][1] == "cuda:0"
    text = "\n".join(lines)
    assert "[gpu] kokoro on cuda:0: loading" in text and "[gpu] whisper on cuda:0: unloaded" in text
    assert result["match"] is True


def test_a_transcript_that_differs_fails_the_check():
    result, _events, _lines = _run(heard="something else entirely".split())
    assert result["match"] is False


def test_the_result_names_the_device_and_the_speech_check_engine():
    result, _events, _lines = _run(heard=G.TEXT.split())
    assert result["asr"] == FakeRecognizer.label and result["device"] == "cuda:0"
    assert result["heard"] == G.TEXT


def test_main_exits_nonzero_when_the_check_fails(monkeypatch, tmp_path):
    monkeypatch.setattr(G, "run", lambda *a, **k: {"match": False, "heard": "x", "asr": "", "device": "cuda:0",
                                                   "warnings": []})
    assert G.main(["--models-dir", str(tmp_path)]) == 1


def test_a_missing_package_or_failed_download_is_reported_not_crashed(monkeypatch, tmp_path, capsys):
    from pipeline import model_fetch
    from pipeline.tts import EngineError

    def missing(*a, **k):
        raise EngineError("the kokoro package is not installed (pip install kokoro==0.9.4)")
    monkeypatch.setattr(G, "run", missing)
    assert G.main(["--models-dir", str(tmp_path)]) == 2
    assert "not installed" in capsys.readouterr().out
    assert model_fetch  # imported for the type check above


def test_the_kokoro_take_is_saved_as_a_48k_wav_and_the_path_is_in_the_result(tmp_path):
    import soundfile as sf
    wav_path = tmp_path / "out" / "gpu_smoke_kokoro.wav"
    events = []
    pool = gpu.GpuPool(["cuda:0"], log=lambda *_: None)
    result = G.run(tmp_path / "models", out=lambda *_: None, pool=pool,
                   tts_load=lambda md, d, log=print: FakeEngine(events),
                   asr_load=lambda md, lang, log=print, device=None: FakeRecognizer(events, G.TEXT.split()),
                   unload_tts=lambda e: None, unload_asr=lambda e: None, wav_out=wav_path)
    info = sf.info(wav_path)
    assert info.samplerate == 48000 and info.channels == 1
    assert abs(info.duration - result["wav_seconds"]) < 0.01
    assert result["wav"] == str(wav_path)
    assert (wav_path.parent / "gpu_smoke_result.json").exists()


def test_the_default_output_is_the_kaggle_output_folder_when_it_exists(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "KAGGLE_OUT", tmp_path)
    assert G.default_wav_path() == tmp_path / "gpu_smoke_kokoro.wav"
    monkeypatch.setattr(G, "KAGGLE_OUT", tmp_path / "missing")
    assert G.default_wav_path().parent == ROOT / ".cache" / "gpu_smoke"
