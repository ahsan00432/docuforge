"""Item 3: GPU selection and safety, testable without a GPU.

Checked here: Whisper settings (large-v3-turbo, CUDA float16, explicit language, CPU int8 fallback with a warning),
the one-heavy-model rule with unloading between stages, and the NVENC encoder choice with a flagged fallback.
Running the real models on a T4 is NOT done here: see the Kaggle cell in PROGRESS.md."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import gpu  # noqa: E402


def test_whisper_on_cuda_is_large_v3_turbo_float16():
    s = gpu.whisper_settings(cuda=True, fp16_ok=True, language="en")
    assert s["model"] == "large-v3-turbo"
    assert (s["device"], s["compute_type"]) == ("cuda", "float16")
    assert s["language"] == "en"
    assert s["warnings"] == []


def test_whisper_falls_back_to_int8_float16_when_float16_is_refused():
    s = gpu.whisper_settings(cuda=True, fp16_ok=False, language="hi")
    assert (s["device"], s["compute_type"]) == ("cuda", "int8_float16")
    assert any("int8_float16" in w for w in s["warnings"])


def test_whisper_on_cpu_is_int8_with_a_warning():
    s = gpu.whisper_settings(cuda=False, fp16_ok=False, language="ur")
    assert (s["device"], s["compute_type"]) == ("cpu", "int8")
    assert any("CPU int8 fallback" in w for w in s["warnings"])


@pytest.mark.parametrize("lang", ["", None, "auto"])
def test_whisper_needs_an_explicit_language(lang):
    with pytest.raises(gpu.GpuError, match="language"):
        gpu.whisper_settings(cuda=True, fp16_ok=True, language=lang)


def test_one_heavy_model_at_a_time_and_unload_between_stages():
    log = []
    models = gpu.HeavyModels()
    with models.use("llm", load=lambda: log.append("load llm") or "llm", unload=lambda m: log.append("unload llm")):
        with pytest.raises(gpu.GpuError, match="already loaded"):
            with models.use("tts", load=lambda: log.append("load tts") or "tts",
                            unload=lambda m: log.append("unload tts")):
                pass
    assert log == ["load llm", "unload llm"]   # the refused model never loaded, and the loaded one was unloaded


def test_unload_happens_even_when_the_stage_fails():
    log = []
    models = gpu.HeavyModels()
    with pytest.raises(RuntimeError):
        with models.use("image", load=lambda: "img", unload=lambda m: log.append("unload image")):
            raise RuntimeError("boom")
    assert log == ["unload image"]
    assert models.loaded is None


def test_next_stage_loads_after_the_previous_unloads():
    log = []
    models = gpu.HeavyModels()
    with models.use("video", load=lambda: "v", unload=lambda m: log.append("unload video")):
        pass
    with models.use("whisper", load=lambda: log.append("load whisper") or "w", unload=lambda m: log.append("unload whisper")):
        pass
    assert log == ["unload video", "load whisper", "unload whisper"]


def test_nvenc_is_used_when_ffmpeg_has_it():
    listing = " V....D h264_nvenc           NVIDIA NVENC H.264 encoder\n V....D libx264  x264"
    enc, warn = gpu.pick_h264_encoder(listing, has_cuda=True)
    assert enc == "h264_nvenc" and warn is None


def test_libx264_fallback_is_flagged_when_nvenc_is_missing_on_a_gpu_host():
    listing = " V....D libx264  x264"
    enc, warn = gpu.pick_h264_encoder(listing, has_cuda=True)
    assert enc == "libx264"
    assert warn and "NVENC" in warn


def test_cpu_host_uses_libx264_without_a_warning():
    enc, warn = gpu.pick_h264_encoder(" V....D libx264  x264", has_cuda=False)
    assert enc == "libx264" and warn is None
