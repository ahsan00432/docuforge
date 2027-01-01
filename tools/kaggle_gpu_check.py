"""Kaggle GPU check for DocuForge item 3. Paste into one Kaggle notebook cell on a T4 (Internet ON).

It does not read any secrets. It prints what it measured; send back the whole output.
Checks: CUDA visible, faster-whisper large-v3-turbo loads on cuda float16 (int8_float16 if refused),
a 3-second transcription runs, and whether ffmpeg has h264_nvenc.
"""
import os
import subprocess
import sys
import time

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "faster-whisper", "soundfile"], check=True)

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0), "| vram GB:", round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1))

from faster_whisper import WhisperModel  # noqa: E402

os.makedirs("/kaggle/working", exist_ok=True)
wav = "/kaggle/working/tone.wav"
sr = 16000
t = np.arange(sr * 3) / sr
sf.write(wav, (0.2 * np.sin(2 * np.pi * 220 * t)).astype("float32"), sr)

result = None
for device, compute in (("cuda", "float16"), ("cuda", "int8_float16")):
    try:
        t0 = time.time()
        model = WhisperModel("large-v3-turbo", device=device, compute_type=compute)
        segments, info = model.transcribe(wav, language="en")
        list(segments)
        result = (device, compute, round(time.time() - t0, 1))
        print("whisper OK:", device, compute, "load+transcribe seconds:", result[2])
        del model
        torch.cuda.empty_cache()
        break
    except Exception as e:  # report and try the next setting
        print("whisper FAILED on", device, compute, "->", repr(e)[:300])
if result is None:
    print("whisper: no GPU setting worked; CPU int8 would be the flagged fallback")

enc = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True)
has_nvenc = "h264_nvenc" in enc.stdout
print("ffmpeg h264_nvenc:", has_nvenc, "(ffmpeg present)" if enc.returncode == 0 else "(ffmpeg not found)")
