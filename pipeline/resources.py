"""Preflight, calibration, time budget, and the OOM/error recovery ladder (spec section 4)."""
import os
import shutil
import subprocess
from pathlib import Path

import psutil

from .errors import DiskLow, LADDERS, PipelineError, TimeBudgetExceeded

PROFILES = ["HIGH", "MEDIUM", "LOW"]


def find_bin(name):
    """Locate ffmpeg/ffprobe: $FFMPEG_DIR, PATH, then the user-local bin dir."""
    candidates = []
    if os.environ.get("FFMPEG_DIR"):
        candidates.append(Path(os.environ["FFMPEG_DIR"]) / name)
    found = shutil.which(name)
    if found:
        return found
    candidates.append(Path.home() / ".local" / "bin" / name)
    for c in candidates:
        if c.exists():
            return str(c)
    raise FileNotFoundError(f"{name} not found; set FFMPEG_DIR or install it")


def detect_gpus() -> int:
    try:
        import torch  # noqa: WPS433 (optional on CPU-only hosts)
        return torch.cuda.device_count()
    except Exception:
        return 0


def preflight(work_dir, temp_dir, min_disk_gb=1.0):
    """Return (report, problems). Raises DiskLow when free space is below min_disk_gb."""
    Path(work_dir).mkdir(parents=True, exist_ok=True)
    Path(temp_dir).mkdir(parents=True, exist_ok=True)
    report = {
        "cpus": os.cpu_count(),
        "ram_gb": round(psutil.virtual_memory().total / 2**30, 2),
        "disk_free_gb": round(shutil.disk_usage(work_dir).free / 2**30, 2),
        "gpus": detect_gpus(),
    }
    problems = []
    for tool in ("ffmpeg", "ffprobe"):
        try:
            report[tool] = find_bin(tool)
        except FileNotFoundError as e:
            problems.append(str(e))
    if report["disk_free_gb"] < min_disk_gb:
        raise DiskLow(f"only {report['disk_free_gb']} GB free")
    if report["gpus"] == 0:
        problems.append("no CUDA GPU visible: GPU model stages cannot run; dry-run only")
    return report, problems


def pick_profile(peaks: dict, total_vram_gb: float, headroom_gb: float):
    """peaks: {"HIGH": {"peak_vram_gb": x, ...}, ...}. First profile that fits wins."""
    for name in PROFILES:
        p = peaks.get(name)
        if p and p["peak_vram_gb"] <= total_vram_gb - headroom_gb:
            return name
    return None


def estimate_hours(shots: int, candidates: int, seconds_per_clip: float, workers: int = 1) -> float:
    return shots * candidates * seconds_per_clip / 3600.0 / max(1, workers)


def within_time_budget(session_left_h, est_next_h, margin_min, weekly_left_h) -> bool:
    if session_left_h * 60 < est_next_h * 60 + margin_min:
        return False
    if weekly_left_h is not None and weekly_left_h < est_next_h:
        return False
    return True


def guard_time(session_left_h, est_next_h, margin_min, weekly_left_h):
    if not within_time_budget(session_left_h, est_next_h, margin_min, weekly_left_h):
        raise TimeBudgetExceeded("not enough session or weekly time for the next job")


def run_with_ladder(job, log=print, max_attempts=10):
    """Run job(rung). rung is None on the first call, else the next ladder action name.

    Returns (result, status): status is "ok" or "needs_review" (ladder exhausted: use a placeholder).
    GATE and TIME errors propagate. The loop is bounded by max_attempts and each ladder's length.
    """
    used = {}
    rung = None
    for attempt in range(1, max_attempts + 1):
        try:
            return job(rung), "ok"
        except TimeBudgetExceeded:
            raise
        except PipelineError as e:
            if e.kind == "GATE":
                raise
            kind = e.kind
        except Exception:
            kind = "OTHER"
        ladder = LADDERS.get(kind, [])
        i = used.get(kind, 0)
        if i >= len(ladder):
            log(f"attempt {attempt}: ladder exhausted for {kind} -> needs_review")
            return None, "needs_review"
        used[kind] = i + 1
        rung = ladder[i]
        log(f"attempt {attempt} failed ({kind}); next rung: {rung}")
    return None, "needs_review"


def parse_nvidia_smi(text: str) -> dict:
    """{gpu index: (used MB, total MB)} from `nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits`."""
    out = {}
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 3 and all(p.isdigit() for p in parts):
            out[int(parts[0])] = (int(parts[1]), int(parts[2]))
    return out


def gpu_memory() -> dict:
    """VRAM per GPU from nvidia-smi. Empty when there is no NVIDIA driver (CPU host)."""
    try:
        res = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20,
                             check=False)
    except (OSError, subprocess.SubprocessError):
        return {}
    return parse_nvidia_smi(res.stdout or "")


def vram_line(device: str) -> str:
    """Text for the log: the VRAM in use on a device such as 'cuda:1'."""
    if not str(device).startswith("cuda"):
        return "VRAM not used (CPU)"
    mem = gpu_memory()
    if not mem:
        return "VRAM not reported (no NVIDIA driver)"
    index = int(str(device).split(":")[1]) if ":" in str(device) else 0
    if index not in mem:
        return f"VRAM {device}: not reported"
    used, total = mem[index]
    return f"VRAM {device}: {used}/{total} MB used"
