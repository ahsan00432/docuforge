"""Phase 2, item 8: heavy models are placed one per GPU, unloaded after use, and VRAM is logged.

Fakes only: no GPU and no nvidia-smi are needed. The VRAM reader is a fake or a parser of nvidia-smi output.
"""
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import asr  # noqa: E402
from pipeline import gpu  # noqa: E402
from pipeline import model_fetch as M  # noqa: E402
from pipeline import resources  # noqa: E402
from pipeline import stages as S  # noqa: E402
from pipeline import tts  # noqa: E402
from pipeline.state import Manifest  # noqa: E402

SCRIPT = {"chapters": [{"id": "C1"}], "lines": [
    {"id": "L01", "chapter": "C1", "text": "Every night, a light turns on the water.", "claim_ids": []}]}
NVSMI = "0, 1234, 15360\n1, 0, 15360\n"


def test_devices_follow_the_gpu_count():
    assert gpu.devices_for(0) == ["cpu"]
    assert gpu.devices_for(1) == ["cuda:0"]
    assert gpu.devices_for(2) == ["cuda:0", "cuda:1"]


def test_two_gpus_hold_two_heavy_models_at_once_each_on_its_own_device():
    events = []
    pool = gpu.GpuPool(["cuda:0", "cuda:1"], log=lambda *_: None)
    with pool.use("kokoro", load=lambda d: events.append(("load kokoro", d)) or "k",
                  unload=lambda m: events.append(("unload kokoro", m))) as (d1, m1):
        with pool.use("whisper", load=lambda d: events.append(("load whisper", d)) or "w",
                      unload=lambda m: events.append(("unload whisper", m))) as (d2, m2):
            assert (d1, d2) == ("cuda:0", "cuda:1") and (m1, m2) == ("k", "w")
    assert events == [("load kokoro", "cuda:0"), ("load whisper", "cuda:1"),
                      ("unload whisper", "w"), ("unload kokoro", "k")]


def test_a_third_heavy_model_is_refused_while_both_gpus_are_busy():
    pool = gpu.GpuPool(["cuda:0", "cuda:1"], log=lambda *_: None)
    with pool.use("a", load=lambda d: "a", unload=lambda m: None):
        with pool.use("b", load=lambda d: "b", unload=lambda m: None):
            with pytest.raises(gpu.GpuError, match="no free device"):
                with pool.use("c", load=lambda d: "c", unload=lambda m: None):
                    pass


def test_one_gpu_or_cpu_runs_one_heavy_model_at_a_time():
    for devices in (["cuda:0"], ["cpu"]):
        pool = gpu.GpuPool(devices, log=lambda *_: None)
        with pool.use("kokoro", load=lambda d: "k", unload=lambda m: None):
            with pytest.raises(gpu.GpuError):
                with pool.use("whisper", load=lambda d: "w", unload=lambda m: None):
                    pass


def test_the_model_is_unloaded_and_the_device_freed_even_when_the_stage_fails():
    unloaded = []
    pool = gpu.GpuPool(["cuda:0"], log=lambda *_: None)
    with pytest.raises(RuntimeError):
        with pool.use("kokoro", load=lambda d: "k", unload=lambda m: unloaded.append(m)):
            raise RuntimeError("boom")
    assert unloaded == ["k"]
    with pool.use("whisper", load=lambda d: "w", unload=lambda m: None) as (dev, _m):
        assert dev == "cuda:0"                                   # the device is free again


def test_vram_is_logged_before_load_after_load_and_after_unload():
    lines = []
    pool = gpu.GpuPool(["cuda:0"], log=lines.append, vram=lambda d: f"VRAM {d} 1/15360 MB")
    with pool.use("kokoro", load=lambda d: "k", unload=lambda m: None):
        pass
    assert lines[0].startswith("[gpu] kokoro on cuda:0: loading") and "VRAM cuda:0 1/15360 MB" in lines[0]
    assert "loaded" in lines[1] and "VRAM cuda:0" in lines[1]
    assert "unloaded" in lines[2] and "VRAM cuda:0" in lines[2]


def test_cpu_pool_logs_that_no_vram_is_used():
    lines = []
    pool = gpu.GpuPool(["cpu"], log=lines.append, vram=lambda d: None)
    with pool.use("kokoro", load=lambda d: "k", unload=lambda m: None):
        pass
    assert all("cpu" in l for l in lines) and len(lines) == 3


def test_nvidia_smi_output_is_parsed_per_gpu():
    assert resources.parse_nvidia_smi(NVSMI) == {0: (1234, 15360), 1: (0, 15360)}
    assert resources.parse_nvidia_smi("garbage\n") == {}


def test_vram_reader_is_empty_without_an_nvidia_driver(monkeypatch):
    def missing(*a, **k):
        raise FileNotFoundError("nvidia-smi")
    monkeypatch.setattr(resources.subprocess, "run", missing)
    assert resources.gpu_memory() == {}
    assert resources.vram_line("cuda:0") == "VRAM not reported (no NVIDIA driver)"


def test_vram_line_names_the_device_index(monkeypatch):
    monkeypatch.setattr(resources.subprocess, "run",
                        lambda *a, **k: SimpleNamespace(stdout=NVSMI, returncode=0))
    assert resources.vram_line("cuda:1") == "VRAM cuda:1: 0/15360 MB used"
    assert resources.vram_line("cpu") == "VRAM not used (CPU)"


# ---- the real English run uses the pool: one heavy model on one GPU at a time, logged

@pytest.fixture
def run_env(monkeypatch, tmp_path):
    events = []
    models_dir = tmp_path / "models"

    class FakeKModel:
        def __init__(self, **kw):
            pass

        def to(self, d):
            return self

        def eval(self):
            return self

    class FakePipe:
        def __init__(self, **kw):
            pass

        def __call__(self, text, voice=None, speed=1, **kw):
            yield SimpleNamespace(audio=(0.1 * np.ones(24000)).astype(np.float32))

    class FakeWhisper:
        def __init__(self, path, device="cpu", device_index=0, compute_type="int8", **kw):
            events.append(("whisper load", device, device_index))

        def transcribe(self, audio, language=None, **kw):
            return iter([SimpleNamespace(text=" Every night, a light turns on the water.")]), None

    def fetch(spec, md, **kw):
        (Path(md) / spec.name).mkdir(parents=True, exist_ok=True)
        return {}

    monkeypatch.setattr(tts, "fetch_model", fetch)
    monkeypatch.setattr(asr, "fetch_model", fetch)
    monkeypatch.setattr(tts, "_import_kokoro", lambda: SimpleNamespace(KModel=FakeKModel, KPipeline=FakePipe))
    monkeypatch.setattr(asr, "_import_faster_whisper", lambda: SimpleNamespace(WhisperModel=FakeWhisper))
    monkeypatch.setattr(asr, "fp16_ok", lambda: True)
    return SimpleNamespace(events=events, models_dir=models_dir)


def _run(tmp_path, run_env, n_gpus, log_lines):
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    bundle = tmp_path / "en"
    (bundle / "docs").mkdir(parents=True, exist_ok=True)
    (bundle / "media/audio/narration").mkdir(parents=True, exist_ok=True)
    pool = gpu.GpuPool(gpu.devices_for(n_gpus), log=log_lines.append, vram=lambda d: f"VRAM {d}")
    ctx = S.Ctx(bundle=bundle, temp=tmp_path / "temp", cfg=cfg, manifest=Manifest(bundle), fixtures=ROOT / "fixtures",
                dry_run=False, auto_approve=False, log=log_lines.append,
                settings={"language": "en", "prompt": "", "sources": []},
                recordings_dir=tmp_path / "none", models_dir=run_env.models_dir, gpu_pool=pool)
    S.s03_narration(ctx, SCRIPT)
    return ctx


def test_a_real_run_on_one_gpu_unloads_kokoro_before_whisper_loads(tmp_path, run_env, monkeypatch):
    order = []
    orig_load = tts.load_kokoro

    def load_and_log(md, device, log=print):
        order.append(("kokoro load", device))
        return orig_load(md, device, log)
    monkeypatch.setattr(tts, "load_kokoro", load_and_log)
    monkeypatch.setattr(tts, "unload_engine", lambda e: order.append(("kokoro unload", None)))
    lines = []
    _run(tmp_path, run_env, 1, lines)
    assert order[0] == ("kokoro load", "cuda:0")
    assert ("kokoro unload", None) in order
    assert run_env.events and run_env.events[0][0] == "whisper load"
    text = "\n".join(lines)
    assert "[gpu] kokoro on cuda:0: loading" in text and "[gpu] whisper on cuda:0: unloaded" in text


def test_a_cpu_run_uses_cpu_and_says_so(tmp_path, run_env):
    lines = []
    _run(tmp_path, run_env, 0, lines)
    assert run_env.events and run_env.events[0][1] == "cpu"
    assert any("CPU int8 fallback" in l for l in lines)


def test_two_gpu_run_still_loads_one_model_at_a_time(tmp_path, run_env):
    lines = []
    _run(tmp_path, run_env, 2, lines)
    # whisper takes the free GPU after kokoro unloads: CTranslate2 takes the name 'cuda' and an index (0 here)
    assert run_env.events[0] == ("whisper load", "cuda", 0)
