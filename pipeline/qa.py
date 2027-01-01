"""Quality gates: speech QA (WER), audio/image/video/JSON validators, text normalization."""
import json
import math
import re
import subprocess
from pathlib import Path

import numpy as np

from .errors import BadJson, ValidationError
from .resources import find_bin

# ---------- speech text normalization (keeps display text separately) ----------
# Number reading lives in languages.py (per language). These names stay for callers and tests.
from .languages import ONES, en_int_to_words as int_to_words, _en_year_or_int  # noqa: E402,F401


def normalize_for_speech(text: str, language: str = "en") -> str:
    """Expand numbers for TTS input, using the language's number reading."""
    from .languages import profile
    return profile(language).read_number(text)


def words_for_compare(text: str, language: str = "en"):
    from .textnorm import tokens
    return tokens(normalize_for_speech(text, language), language)


def word_errors(ref, hyp) -> int:
    """Levenshtein distance over words: substitutions + deletions + insertions."""
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1]


def allowed_errors(n_words: int, max_wer: float = 0.15) -> int:
    """Spec: 0 if N < 3, else max(1, floor(max_wer * N))."""
    return 0 if n_words < 3 else max(1, math.floor(max_wer * n_words))


# ---------- validators (used as run_step validate callbacks) ----------
def _ffprobe_json(path, extra=()):
    cmd = [find_bin("ffprobe"), "-v", "error", "-of", "json", *extra, str(path)]
    out = subprocess.run(cmd, capture_output=True, text=True)
    if out.returncode != 0:
        return None
    return json.loads(out.stdout)


def validate_json(path) -> bool:
    try:
        json.loads(Path(path).read_text(encoding="utf-8"))
        return True
    except Exception:
        return False


def validate_wav(path, min_rms=0.0, max_peak=1.0) -> bool:
    import soundfile as sf
    try:
        data, sr = sf.read(str(path), always_2d=False)
    except Exception:
        return False
    if data.size == 0 or sr <= 0:
        return False
    return True


def audio_levels(path):
    import soundfile as sf
    data, sr = sf.read(str(path), always_2d=False)
    data = np.asarray(data, dtype=np.float64)
    rms = float(np.sqrt(np.mean(data ** 2))) if data.size else 0.0
    peak = float(np.max(np.abs(data))) if data.size else 0.0
    return {"rms": rms, "peak": peak, "duration": data.shape[0] / sr, "sr": sr}


def validate_png(path, min_std=5.0) -> bool:
    from PIL import Image
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            rgba = np.asarray(im.convert("RGBA"), dtype=np.float32)
        if rgba[..., 3].max() == 0:          # fully transparent: nothing to show
            return False
        gray = rgba[..., :3].mean(axis=2)
        return float(gray.std()) >= min_std   # not blank or flat
    except Exception:
        return False


def video_frames(path):
    info = _ffprobe_json(path, ("-select_streams", "v:0", "-count_packets",
                                "-show_entries", "stream=nb_read_packets,width,height,codec_name,r_frame_rate"))
    if not info or not info.get("streams"):
        return None
    s = info["streams"][0]
    return {"frames": int(s.get("nb_read_packets", 0)), "width": int(s.get("width", 0)),
            "height": int(s.get("height", 0)), "codec": s.get("codec_name"), "fps": s.get("r_frame_rate")}


def video_size(path):
    """(width, height) of the first video stream, or None."""
    info = _ffprobe_json(path, ("-select_streams", "v:0", "-show_entries", "stream=width,height"))
    if not info or not info.get("streams"):
        return None
    s = info["streams"][0]
    return (int(s["width"]), int(s["height"]))


def validate_video(path, expect_frames=None, expect_size=None) -> bool:
    info = video_frames(path)
    if not info or info["frames"] <= 0:
        return False
    if expect_frames is not None and info["frames"] != expect_frames:
        return False
    if expect_size is not None and (info["width"], info["height"]) != tuple(expect_size):
        return False
    # Full decode check: a truncated or corrupt file fails here.
    r = subprocess.run([find_bin("ffmpeg"), "-v", "error", "-i", str(path), "-f", "null", "-"],
                       capture_output=True, text=True)
    return r.returncode == 0 and not r.stderr.strip()


def sharpness(path) -> float:
    """Variance of the Laplacian on the middle frame (higher = sharper)."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    cap.set(cv2.CAP_PROP_POS_FRAMES, total // 2)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return 0.0
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def motion(path) -> float:
    """Mean absolute difference between first and last sampled frames (0 = frozen)."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    ok1, a = cap.read()
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, total - 2))
    ok2, b = cap.read()
    cap.release()
    if not (ok1 and ok2):
        return 0.0
    return float(np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32))))


def load_json_strict(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise BadJson(str(e))


def require(cond, msg):
    if not cond:
        raise ValidationError(msg)
