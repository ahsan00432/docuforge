"""Model downloads for real runs: a manifest of pinned Hugging Face revisions, fetched just before their stage.

Rules (from the spec):
- every entry is a repo ID and revision that were looked up on the Hugging Face API, never guessed;
- files are downloaded into a models folder (Kaggle: /kaggle/temp/models) with resume (HTTP Range), retries,
  a disk-space check before starting, and a checksum when the manifest gives one;
- HF_TOKEN comes from the environment only (Kaggle Secrets are exported into the environment by the notebook);
  it is never printed, written to a file, or put in a URL;
- a download that fails its checks is deleted, not kept.
"""
import hashlib
import json
import os
import shutil
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

HF_BASE = "https://huggingface.co"
DEFAULT_MODELS_DIR = Path("/kaggle/temp/models")
CHECKSUMS_NAME = ".docuforge_hashes.json"   # stored in the models folder, never in the output folder
CHUNK = 1 << 20


class FetchError(RuntimeError):
    pass


@dataclass(frozen=True)
class ModelFile:
    path: str                       # path inside the repo
    size_bytes: int | None = None   # from the manifest when measured; otherwise measured at download
    sha256: str | None = None       # when known; otherwise the measured value is recorded in the report


@dataclass(frozen=True)
class ModelSpec:
    name: str                       # key used by the backend that consumes it
    stage: str                      # pipeline stage that needs it
    repo: str                       # Hugging Face repo ID, checked against the API
    revision: str                   # full commit SHA, checked against the API
    license: str                    # as declared on the repo
    files: tuple = ()
    notes: str = ""
    # measured on the HF API at the time of writing (repo-level totals; file sizes are measured at download)
    repo_total_bytes: int | None = None


MANIFEST = (
    ModelSpec(
        name="kokoro", stage="narration", repo="hexgrad/Kokoro-82M",
        revision="f3ff3571791e39611d31c381e3a41a3af07b4987", license="apache-2.0",
        files=(ModelFile("kokoro-v1_0.pth"), ModelFile("config.json"), ModelFile("voices/af_heart.pt")),
        notes="82M TTS. No voice cloning. Hindi and Urdu are not covered by a verified voice: Urdu TTS NOT VERIFIED.",
        repo_total_bytes=1234555949,
    ),
    ModelSpec(
        name="whisper", stage="narration_check", repo="deepdml/faster-whisper-large-v3-turbo-ct2",
        revision="4df90f75321148c3a29a9e2351b7ddf8f5b115a8", license="mit",
        files=(ModelFile("model.bin"), ModelFile("config.json"), ModelFile("preprocessor_config.json"),
               ModelFile("tokenizer.json"), ModelFile("vocabulary.json")),
        notes="faster-whisper large-v3-turbo in CTranslate2 format. CUDA float16, int8_float16 fallback.",
        repo_total_bytes=1617884929,
    ),
    ModelSpec(
        name="flux2_klein", stage="keyframes", repo="black-forest-labs/FLUX.2-klein-4B",
        revision="e7b7dc27f91deacad38e78976d1f2b499d76a294", license="apache-2.0",
        files=(ModelFile("flux-2-klein-4b.safetensors"), ModelFile("model_index.json"),
               ModelFile("transformer/config.json"), ModelFile("transformer/diffusion_pytorch_model.safetensors"),
               ModelFile("vae/config.json"), ModelFile("vae/diffusion_pytorch_model.safetensors"),
               ModelFile("text_encoder/config.json"), ModelFile("text_encoder/model-00001-of-00002.safetensors"),
               ModelFile("text_encoder/model-00002-of-00002.safetensors"),
               ModelFile("text_encoder/model.safetensors.index.json"),
               ModelFile("scheduler/scheduler_config.json")),
        notes="4B, Apache-2.0 (the 9B variant is non-commercial and is not in this manifest). About 13 GB VRAM.",
        repo_total_bytes=23735489815,
    ),
    ModelSpec(
        name="hunyuan_i2v", stage="video", repo="tencent/HunyuanVideo-1.5",
        revision="9b49404b3f5df2a8f0b31df27a0c7ab872e7b038", license="tencent-hunyuan-community (other)",
        files=(ModelFile("transformer/480p_i2v_step_distilled/config.json"),
               ModelFile("transformer/480p_i2v_step_distilled/diffusion_pytorch_model.safetensors"),
               ModelFile("vae/config.json"), ModelFile("vae/diffusion_pytorch_model.safetensors"),
               ModelFile("scheduler/scheduler_config.json"), ModelFile("config.json")),
        notes="480p image-to-video, step-distilled. LICENCE EXCLUDES EU, UK AND SOUTH KOREA: refuse the download "
              "when the run's location is one of those. 14 GB VRAM minimum with offloading. Never chain more than "
              "2 hops from the last frame.",
        repo_total_bytes=371771397110,
    ),
    ModelSpec(
        name="qwen_llm", stage="script", repo="Qwen/Qwen2.5-7B-Instruct",
        revision="a09a35458c702b33eeacc393d103063234e8bc28", license="apache-2.0",
        files=(ModelFile("model-00001-of-00004.safetensors"), ModelFile("model-00002-of-00004.safetensors"),
               ModelFile("model-00003-of-00004.safetensors"), ModelFile("model-00004-of-00004.safetensors"),
               ModelFile("model.safetensors.index.json"), ModelFile("config.json"),
               ModelFile("generation_config.json"), ModelFile("tokenizer.json"), ModelFile("tokenizer_config.json"),
               ModelFile("vocab.json"), ModelFile("merges.txt")),
        notes="Script and scene-spec writer: 7.6B, bf16 weights (15.2 GB) loaded in 4-bit NF4 (about 5.5 GB VRAM). "
              "Hindi and Urdu output quality is NOT VERIFIED on this model.",
        repo_total_bytes=15231299640,
    ),
    ModelSpec(
        name="realesrgan_x4", stage="upscale", repo="ai-forever/Real-ESRGAN",
        revision="8110204ebf8d25c031b66c26c2d1098aa831157e", license="not declared on the repo (upstream xinntao/Real-ESRGAN is BSD-3)",
        files=(ModelFile("RealESRGAN_x4.pth"),),
        notes="Weights for 4x upscaling. The repo has not changed since 2022. Needs licence review before a release. "
              "Do not use 4x-UltraSharp (CC BY-NC-SA).",
        repo_total_bytes=202421517,
    ),
)


def default_models_dir() -> Path:
    """Where model files go: DOCUFORGE_MODELS if set; the Kaggle scratch folder on Kaggle; otherwise a hidden
    folder in the repository (.cache is never committed). Never the output folder."""
    env = os.environ.get("DOCUFORGE_MODELS", "").strip()
    if env:
        return safe_models_dir(Path(env))
    if Path("/kaggle/temp").exists():
        return DEFAULT_MODELS_DIR
    return Path(__file__).resolve().parents[1] / ".cache" / "models"


KAGGLE_OUTPUT = Path("/kaggle/working")


def safe_models_dir(path, output_dir=KAGGLE_OUTPUT) -> Path:
    """Refuse a models folder inside the output folder (/kaggle/working has a 20 GB limit and is saved).
    Paths are resolved first, so '..' and symlinks cannot get around the check."""
    p = Path(path)
    resolved = p.resolve()
    out = Path(output_dir).resolve()
    if resolved == out or out in resolved.parents:
        raise FetchError(f"models must not go in the output folder ({out}); use /kaggle/temp/models. "
                         f"Got {resolved}")
    return p


def preflight_disk(models_dir, specs) -> None:
    """Check disk once for the whole run, before the first download: the sum of the repo sizes of every
    model in specs (minus nothing; a conservative check). Specs without a measured size are not counted."""
    need = sum(s.repo_total_bytes or 0 for s in specs)
    check_disk(Path(models_dir), need)


def spec_by_name(name: str) -> ModelSpec:
    for s in MANIFEST:
        if s.name == name:
            return s
    raise FetchError(f"no manifest entry named {name!r}")


def file_url(spec: ModelSpec, path: str) -> str:
    return f"{HF_BASE}/{spec.repo}/resolve/{spec.revision}/{path}"


def hf_token() -> str | None:
    """HF_TOKEN from the environment. Never printed, logged or written."""
    tok = os.environ.get("HF_TOKEN", "").strip()
    return tok or None


def _headers(range_from: int = 0) -> dict:
    h = {"User-Agent": "docuforge-model-fetch/1"}
    tok = hf_token()
    if tok:
        h["Authorization"] = "Bearer " + tok
    if range_from:
        h["Range"] = f"bytes={range_from}-"
    return h


def check_disk(target: Path, needed_bytes: int, margin: float = 1.10) -> None:
    target.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(target).free
    need = int(needed_bytes * margin)
    if free < need:
        raise FetchError(f"not enough disk for this download: need {need / 2**30:.2f} GB, "
                         f"free {free / 2**30:.2f} GB at {target}")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def load_checksums(models_dir: Path) -> dict:
    """Measured size and sha256 of every downloaded model file, keyed by '<name>/<file path>'."""
    p = Path(models_dir) / CHECKSUMS_NAME
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return {}


def save_checksums(models_dir: Path, data: dict) -> None:
    from .state import save_json_atomic
    save_json_atomic(Path(models_dir) / CHECKSUMS_NAME, data)


def _file_is_valid(dest: Path, expected_size=None, expected_sha256=None) -> bool:
    if not dest.exists() or not dest.is_file():
        return False
    try:
        if expected_size is not None and dest.stat().st_size != expected_size:
            return False
        if expected_sha256 is not None and _sha256(dest) != expected_sha256:
            return False
    except OSError:
        return False
    return True


def _measure_size(url: str, opener):
    """Size of one file from a HEAD request (Content-Length or the Hugging Face X-Linked-Size). None if unknown."""
    req = urllib.request.Request(url, method="HEAD", headers=_headers())
    try:
        with opener(req) as resp:
            value = resp.headers.get("X-Linked-Size") or resp.headers.get("Content-Length")
    except (urllib.error.URLError, OSError, ValueError):
        return None
    return int(value) if value and str(value).isdigit() else None


class _NoTokenOnRedirect(urllib.request.HTTPRedirectHandler):
    """Drops the Authorization header on every redirect. The token is for the Hugging Face host only; the file
    host a redirect points to (a CDN) must never receive it."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None:
            for name in list(new.headers):
                if name.lower() == "authorization":
                    del new.headers[name]
            new.unredirected_hdrs.pop("Authorization", None)
        return new


_SAFE_OPENER = urllib.request.build_opener(_NoTokenOnRedirect)


def _default_open(req):
    """urlopen equivalent that never forwards HF_TOKEN across a redirect."""
    return _SAFE_OPENER.open(req)


def _get(url: str, range_from: int, opener):
    req = urllib.request.Request(url, headers=_headers(range_from))
    return opener(req)


def fetch_file(url: str, dest: Path, *, expected_size=None, expected_sha256=None, retries=3,
               opener=_default_open, sleep=time.sleep, log=print) -> dict:
    """Download one file to dest. Resumes a partial .part file; retries transient errors; checks size and sha256.

    Returns {"path", "bytes", "seconds", "sha256", "resumed"}. On a failed check the file is removed and FetchError
    is raised."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and (expected_size is None or dest.stat().st_size == expected_size):
        sha = _sha256(dest)
        if expected_sha256 is None or sha == expected_sha256:
            return {"path": str(dest), "bytes": dest.stat().st_size, "seconds": 0.0, "sha256": sha, "resumed": False,
                    "reused": True}
    part = dest.with_suffix(dest.suffix + ".part")
    t0 = time.time()
    resumed = part.exists() and part.stat().st_size > 0
    last_err = None
    for attempt in range(1, retries + 1):
        start = part.stat().st_size if part.exists() else 0
        try:
            with _get(url, start, opener) as resp:
                status = getattr(resp, "status", 200)
                if start and status != 206:        # server ignored Range: start again
                    start = 0
                mode = "ab" if start else "wb"
                with open(part, mode) as out:
                    if not start:
                        out.truncate(0)
                    while True:
                        block = resp.read(CHUNK)
                        if not block:
                            break
                        out.write(block)
            last_err = None
            break
        except (urllib.error.URLError, OSError, ConnectionError) as e:
            last_err = e
            if attempt < retries:
                wait = 2 ** attempt
                log(f"  download interrupted ({type(e).__name__}); retry {attempt} in {wait}s")
                sleep(wait)
    if last_err is not None:
        raise FetchError(f"download failed after {retries} attempts: {type(last_err).__name__}")
    size = part.stat().st_size
    if expected_size is not None and size != expected_size:
        part.unlink(missing_ok=True)
        raise FetchError(f"size check failed for {dest.name}: got {size}, expected {expected_size}")
    sha = _sha256(part)
    if expected_sha256 is not None and sha != expected_sha256:
        part.unlink(missing_ok=True)
        raise FetchError(f"checksum failed for {dest.name}: got {sha[:12]}..., expected {expected_sha256[:12]}...")
    os.replace(part, dest)
    return {"path": str(dest), "bytes": size, "seconds": round(time.time() - t0, 2), "sha256": sha,
            "resumed": resumed, "reused": False}


def fetch_model(spec: ModelSpec, models_dir: Path = DEFAULT_MODELS_DIR, *, opener=_default_open,
                sleep=time.sleep, log=print, allowed_location: str = "", checksums: dict = None) -> dict:
    """Download every file of one manifest entry, resuming partial files and re-downloading corrupt ones.

    Refuses the licence-excluded regions for HunyuanVideo. `checksums` (from load_checksums) is updated and
    saved atomically after each file so a later session can verify files whose manifest sha256 is unknown.
    """
    if spec.name == "hunyuan_i2v" and allowed_location.upper() in ("EU", "UK", "KR", "GB", "EEA"):
        raise FetchError("HunyuanVideo licence excludes the EU, UK and South Korea: not downloaded")
    models_dir = Path(models_dir)
    checksums = load_checksums(models_dir) if checksums is None else checksums
    target = models_dir / spec.name

    def expected_for(f):
        saved = checksums.get(f"{spec.name}/{f.path}")
        if not isinstance(saved, dict):
            saved = {}
        return (f.size_bytes if f.size_bytes is not None else saved.get("size"),
                f.sha256 if f.sha256 is not None else saved.get("sha256"))

    missing = [f for f in spec.files if not _file_is_valid(target / f.path, *expected_for(f))]
    # Disk: only the selected files that still have to be downloaded. The repo total is not charged.
    need, unmeasured = 0, []
    for f in missing:
        size, _sha = expected_for(f)
        if size is None:
            size = _measure_size(file_url(spec, f.path), opener)
        if size is None:
            unmeasured.append(f.path)
            continue
        part = target / f.path
        part = part.with_suffix(part.suffix + ".part")
        need += max(0, size - (part.stat().st_size if part.exists() else 0))
    if unmeasured:
        log(f"  size unknown for {len(unmeasured)} selected file(s): {', '.join(unmeasured)}; "
            "not counted in the disk check")
    if need:
        check_disk(target, need)
    log(f"model {spec.name}: {spec.repo} @ {spec.revision[:12]} "
        f"(auth {'yes' if hf_token() else 'no'}, {len(spec.files) - len(missing)}/{len(spec.files)} files valid)")
    results = []
    for f in spec.files:
        rel = f"{spec.name}/{f.path}"
        exp_size, exp_sha = expected_for(f)
        dest = target / f.path
        corrupt = dest.exists() and not _file_is_valid(dest, exp_size, exp_sha)
        if corrupt:
            log(f"  {rel}: corrupt or changed file; re-downloading")
            dest.unlink()
        r = fetch_file(file_url(spec, f.path), dest, expected_size=exp_size, expected_sha256=exp_sha,
                       opener=opener, sleep=sleep, log=log)
        status = "reused" if r.get("reused") else ("resumed" if r.get("resumed")
                                                   else ("redownloaded" if corrupt else "downloaded"))
        checksums[rel] = {"size": r["bytes"], "sha256": r["sha256"]}
        save_checksums(models_dir, checksums)
        results.append({"file": f.path, "status": status, **r})
    total = sum(r["bytes"] for r in results)
    secs = round(sum(r["seconds"] for r in results), 2)
    log(f"model {spec.name}: {len(results)} files, {total / 2**30:.3f} GB, {secs}s")
    return {"name": spec.name, "stage": spec.stage, "repo": spec.repo, "revision": spec.revision,
            "license": spec.license, "bytes": total, "seconds": secs, "files": results}


def resume_models(specs=MANIFEST, models_dir: Path = DEFAULT_MODELS_DIR, *, only_started: bool = True,
                  opener=_default_open, sleep=time.sleep, log=print, allowed_location: str = "") -> dict:
    """Resume downloads that a previous session started: reuse valid files, resume .part, fix corrupt ones."""
    models_dir = Path(models_dir)
    checksums = load_checksums(models_dir)
    summary = {"reused": [], "resumed": [], "downloaded": [], "redownloaded": []}
    for spec in specs:
        target = models_dir / spec.name
        started = (not only_started) or target.exists() or any(k.startswith(spec.name + "/") for k in checksums)
        if not started:
            continue
        report = fetch_model(spec, models_dir, opener=opener, sleep=sleep, log=log,
                             allowed_location=allowed_location, checksums=checksums)
        for fr in report["files"]:
            summary[fr["status"]].append(f"{spec.name}/{fr['file']}")
    return summary


def check_manifest_shape() -> list:
    """Problems with the manifest itself (no network): empty revisions, non-SHA revisions, missing licence."""
    problems = []
    for s in MANIFEST:
        if len(s.revision) != 40 or any(c not in "0123456789abcdef" for c in s.revision):
            problems.append(f"{s.name}: revision is not a full commit SHA")
        if not s.license:
            problems.append(f"{s.name}: no licence recorded")
        if not s.files:
            problems.append(f"{s.name}: no files")
    return problems
