"""Text-to-speech engines for real runs (Phase 2).

Kokoro (English) is loaded from the files that pipeline/model_fetch.py downloads at the pinned revision. Loading
uses local files only: the model config and weights and the voice file are all given as paths, so no hub call
happens at synthesis time. Kokoro writes 24 kHz audio; this module converts it to the mixer rate (48 kHz).

Each retry of a line uses a different speaking speed (Kokoro is deterministic, so the same text would give the
same audio again). Dry runs never load this module's engines.
"""
import gc
import math
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from .model_fetch import fetch_model, spec_by_name

SR = 48000                 # the mixer rate (stages.SR)
KOKORO_SR = 24000          # Kokoro's output rate
KOKORO_LANG = "a"          # American English
KOKORO_VOICE = "af_heart"  # a voice listed in the manifest (voices/af_heart.pt)
KOKORO_VRAM_GB = 1.0      # declared budget: measured ~0.46 GB peak on a T4 (Phase 2 Kaggle log)


class EngineError(RuntimeError):
    pass


def _import_kokoro():
    """The kokoro package (pip install kokoro==0.9.4). Kept in one place so tests can replace it."""
    try:
        import kokoro
    except ImportError as e:
        raise EngineError("the kokoro package is not installed (pip install kokoro==0.9.4)") from e
    return kokoro


def attempt_speed(attempt: int) -> float:
    """Speaking speed for a take attempt: 0.92, 0.96, 1.00, 1.04, 1.08, then the same again."""
    return round(1.0 + 0.04 * ((attempt - 1) % 5) - 0.08, 2)


def _to_float32(audio) -> np.ndarray:
    if hasattr(audio, "detach"):               # torch tensor
        audio = audio.detach().cpu().numpy()
    return np.asarray(audio, dtype=np.float32).reshape(-1)


def _resample(wav: np.ndarray, src: int, dst: int) -> np.ndarray:
    g = math.gcd(src, dst)
    return resample_poly(wav, dst // g, src // g).astype(np.float32)


class KokoroEngine:
    def __init__(self, pipe, voice_path: str, device: str):
        self.pipe = pipe
        self.voice_path = voice_path
        self.device = device

    def synth(self, text: str, speed: float = 1.0) -> np.ndarray:
        """Mono float32 at SR. Raises EngineError when Kokoro returns no audio for the text."""
        chunks = []
        for result in self.pipe(text, voice=self.voice_path, speed=speed):
            if getattr(result, "audio", None) is not None:
                chunks.append(_to_float32(result.audio))
        if not chunks:
            raise EngineError("Kokoro returned no audio for this line")
        return _resample(np.concatenate(chunks), KOKORO_SR, SR)


def load_kokoro(models_dir, device: str, log=print) -> KokoroEngine:
    """Fetch Kokoro (pinned, resumable, checked) and load it on `device` ('cuda' or 'cpu')."""
    spec = spec_by_name("kokoro")
    fetch_model(spec, Path(models_dir), log=log)
    base = Path(models_dir) / spec.name
    kokoro = _import_kokoro()
    model = kokoro.KModel(repo_id=spec.repo, config=str(base / "config.json"),
                          model=str(base / "kokoro-v1_0.pth")).to(device).eval()
    pipe = kokoro.KPipeline(lang_code=KOKORO_LANG, repo_id=spec.repo, model=model)
    return KokoroEngine(pipe, str(base / "voices" / f"{KOKORO_VOICE}.pt"), device)


def unload_engine(engine) -> None:
    """Drop the engine and free its GPU memory."""
    if engine is not None:
        engine.pipe = None
    gc.collect()
    try:
        import torch  # noqa: WPS433 (optional on CPU-only hosts)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
