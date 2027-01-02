"""Speech check for real runs (Phase 2): faster-whisper large-v3-turbo, from the pinned CTranslate2 model.

Device rules come from gpu.whisper_settings: CUDA in float16; int8_float16 when float16 is refused; CPU int8 when
there is no CUDA GPU. Every fallback is returned as a warning and written to the run's flags, never silent.
The language is always set explicitly (en, hi or ur). Audio is resampled to 16 kHz, which Whisper expects.
"""
import math
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from . import gpu
from .model_fetch import fetch_model, spec_by_name

ASR_RATE = 16000
MIXER_RATE = 48000           # stages.SR
WHISPER_VRAM_GB = 2.5       # declared budget: measured ~1.7 GB after load on a T4 (Phase 2 Kaggle log)
MIN_FP16_CAPABILITY = 7      # compute capability 7.0+ (Volta, Turing such as the T4) runs float16


class AsrError(RuntimeError):
    pass


def _import_faster_whisper():
    try:
        import faster_whisper
    except ImportError as e:
        raise AsrError("the faster-whisper package is not installed (pip install faster-whisper==1.1.1)") from e
    return faster_whisper


def cuda_available() -> bool:
    try:
        import torch  # noqa: WPS433 (optional on CPU-only hosts)
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def fp16_ok() -> bool:
    try:
        import torch  # noqa: WPS433
        return torch.cuda.get_device_capability(0)[0] >= MIN_FP16_CAPABILITY
    except Exception:
        return False


class AsrEngine:
    def __init__(self, model, settings: dict):
        self.model = model
        self.settings = settings
        self.warnings = list(settings["warnings"])
        self.label = f"faster-whisper large-v3-turbo ({settings['device']}, {settings['compute_type']})"


def load_whisper(models_dir, language: str, cuda: bool = None, log=print, device: str = None) -> AsrEngine:
    """Fetch the pinned model and load it. Fallbacks are logged; an unknown language is refused.
    `device` ('cuda:N' or 'cpu') picks the GPU from the pool; `cuda` alone uses GPU 0."""
    spec = spec_by_name("whisper")
    fetch_model(spec, Path(models_dir), log=log)
    model_dir = str(Path(models_dir) / spec.name)
    index = 0
    if device is not None:
        cuda = str(device).startswith("cuda")
        index = int(str(device).split(":")[1]) if cuda and ":" in str(device) else 0
    if cuda is None:
        cuda = cuda_available()
    settings = gpu.whisper_settings(cuda=cuda, fp16_ok=fp16_ok() if cuda else False, language=language)
    for w in settings["warnings"]:
        log(f"[speech check] {w}")
    fw = _import_faster_whisper()
    try:
        model = fw.WhisperModel(model_dir, device=settings["device"], device_index=index,
                                compute_type=settings["compute_type"])
    except (ValueError, RuntimeError) as e:
        if settings["device"] != "cuda" or settings["compute_type"] == "int8_float16":
            raise AsrError(f"Whisper did not load on {settings['device']}: {e}") from e
        msg = "float16 failed to load on CUDA: using int8_float16 for Whisper"
        settings = dict(settings, compute_type="int8_float16", warnings=settings["warnings"] + [msg])
        log(f"[speech check] {msg}")
        model = fw.WhisperModel(model_dir, device="cuda", device_index=index, compute_type="int8_float16")
    return AsrEngine(model, settings)


def transcribe_words(engine: AsrEngine, wav: np.ndarray, language: str) -> list:
    """Words heard in a mono take at the mixer rate (48 kHz). The language is passed explicitly."""
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    g = math.gcd(MIXER_RATE, ASR_RATE)
    wav16 = resample_poly(wav, ASR_RATE // g, MIXER_RATE // g).astype(np.float32)
    segments, _info = engine.model.transcribe(wav16, language=language, beam_size=5)
    text = " ".join(seg.text.strip() for seg in segments)
    return text.split()


def unload_whisper(engine) -> None:
    import gc
    if engine is not None:
        engine.model = None
    gc.collect()
    try:
        import torch  # noqa: WPS433
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
