"""Item 3: GPU use that can be checked without a GPU.

Rules: one heavy model on the GPU at a time; each model is unloaded before the next stage loads; a stage
that fails still unloads. Whisper is faster-whisper large-v3-turbo on CUDA in float16 (int8_float16 when
float16 is refused), with the language always set explicitly; CPU int8 is the fallback and it is flagged.
The video encoder is h264_nvenc when ffmpeg has it on a CUDA host; libx264 is the flagged fallback.
Running these models on a real GPU is done in Kaggle, not here.
"""
import gc
from contextlib import contextmanager

WHISPER_MODEL = "large-v3-turbo"
LANGUAGES = ("en", "hi", "ur")


class GpuError(RuntimeError):
    pass


def whisper_settings(cuda: bool, fp16_ok: bool, language: str):
    """Settings for faster-whisper. The language is required: auto-detection is not used."""
    if not language or language == "auto":
        raise GpuError("whisper needs an explicit language (en, hi or ur); auto-detect is not used")
    if language not in LANGUAGES:
        raise GpuError(f"whisper language {language!r} is not supported; use one of {', '.join(LANGUAGES)}")
    warnings = []
    if cuda:
        if fp16_ok:
            device, compute = "cuda", "float16"
        else:
            device, compute = "cuda", "int8_float16"
            warnings.append("float16 refused on this GPU: using int8_float16 for Whisper")
    else:
        device, compute = "cpu", "int8"
        warnings.append("CPU int8 fallback for Whisper: no CUDA GPU, so this is slower")
    return {"model": WHISPER_MODEL, "device": device, "compute_type": compute, "language": language,
            "warnings": warnings}


def pick_h264_encoder(ffmpeg_encoders: str, has_cuda: bool):
    """(encoder, warning). NVENC when ffmpeg lists it on a CUDA host; otherwise libx264, flagged on a GPU host."""
    has_nvenc = any(line.split()[1:2] == ["h264_nvenc"] for line in ffmpeg_encoders.splitlines() if line.split())
    if has_cuda and has_nvenc:
        return "h264_nvenc", None
    if has_cuda:
        return "libx264", "NVENC (h264_nvenc) is not in this ffmpeg build: encoding on the CPU with libx264"
    return "libx264", None


class HeavyModels:
    """Holds at most one heavy model. `use` loads it, yields it, and always unloads it afterwards."""

    def __init__(self):
        self.loaded = None
        self.history = []

    @contextmanager
    def use(self, name, load, unload):
        if self.loaded is not None:
            raise GpuError(f"{self.loaded} is already loaded; unload it before loading {name}")
        model = load()
        self.loaded = name
        self.history.append(("load", name))
        try:
            yield model
        finally:
            try:
                unload(model)
            finally:
                self.loaded = None
                self.history.append(("unload", name))
                gc.collect()


def devices_for(n_gpus: int) -> list:
    """Device names for a host: one CUDA device per GPU, or the single CPU slot when there is no GPU."""
    if n_gpus <= 0:
        return ["cpu"]
    return [f"cuda:{i}" for i in range(n_gpus)]


class GpuPool:
    """One heavy-model slot per device. A model is placed on a free device; a device that holds a model is never
    given a second one. Each load and unload is logged with the device's VRAM (`vram(device)` returns text or None).
    Pipeline stages run one after another, so on a single GPU the model is unloaded before the next one loads."""

    def __init__(self, devices=("cpu",), log=print, vram=None):
        self.devices = list(devices)
        self.slots = {d: HeavyModels() for d in self.devices}
        self.log = log
        self.vram = vram

    def _busy(self, device):
        return self.slots[device].loaded is not None

    def _note(self, name, device, what):
        extra = self.vram(device) if self.vram else None
        self.log(f"[gpu] {name} on {device}: {what}" + (f"; {extra}" if extra else ""))

    @contextmanager
    def use(self, name, load, unload):
        free = [d for d in self.devices if not self._busy(d)]
        if not free:
            held = ", ".join(f"{d} ({self.slots[d].loaded})" for d in self.devices)
            raise GpuError(f"no free device for {name}: {held} already hold a heavy model")
        device = free[0]

        def loader():
            self._note(name, device, "loading")
            return load(device)

        def unloader(model):
            try:
                unload(model)
            finally:
                self._note(name, device, "unloaded")

        with self.slots[device].use(name, load=loader, unload=unloader) as model:
            self._note(name, device, "loaded")
            yield device, model
