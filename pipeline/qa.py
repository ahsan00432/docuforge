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
ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen "
        "fourteen fifteen sixteen seventeen eighteen nineteen").split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def int_to_words(n: int) -> str:
    if n < 0:
        return "minus " + int_to_words(-n)
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + ("" if n % 10 == 0 else " " + ONES[n % 10])
    if n < 1000:
        rest = n % 100
        return ONES[n // 100] + " hundred" + ("" if rest == 0 else " and " + int_to_words(rest))
    for val, name in ((10**9, "billion"), (10**6, "million"), (1000, "thousand")):
        if n >= val:
            rest = n % val
            joiner = "" if rest == 0 else (" and " if rest < 100 else " ")
            return int_to_words(n // val) + " " + name + joiner + ("" if rest == 0 else int_to_words(rest))
    return str(n)


def _year_or_int(tok: str) -> str:
    n = int(tok)
    if 1100 <= n <= 2099 and len(tok) == 4:
        hi, lo = divmod(n, 100)
        if lo == 0:
            return int_to_words(hi) + " hundred"
        return int_to_words(hi) + " " + ("oh " + ONES[lo] if lo < 10 else int_to_words(lo))
    return int_to_words(n)


def normalize_for_speech(text: str) -> str:
    """Expand numbers, years and percent signs into words for TTS input."""
    def repl(m):
        num, pct = m.group(1).replace(",", ""), m.group(2)
        if "." in num:
            a, b = num.split(".")
            out = _year_or_int(a) + " point " + " ".join(ONES[int(c)] for c in b)
        else:
            out = _year_or_int(num)
        return out + (" percent" if pct else "")
    return re.sub(r"(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(%?)", repl, text)


def words_for_compare(text: str):
    return re.findall(r"\w+", normalize_for_speech(text).lower())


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
