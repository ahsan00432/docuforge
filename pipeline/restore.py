"""Cross-session restore: find a saved out/ folder for this project and copy it in.

- A saved folder matches only when its recorded prompt hash, language, aspect and sources equal this run's.
- Search order: RESTORE_FROM (if set), then /kaggle/input. The first root with a match wins.
- Only project_bundle*/ and releases*/ are copied. .venv, models, temp folders and partial or .tmp files never are.
- A file already in the output folder is kept when it is newer and readable. A newer unreadable file is replaced
  by a readable copy. Nothing is ever deleted.
"""
import hashlib
import json
import os
import shutil
from pathlib import Path

from .state import sha256_file

MATCH_FIELDS = ("prompt_sha256", "language", "aspect", "sources")
KEEP_PREFIXES = ("project_bundle", "releases")
SKIP_PARTS = {".tmp", "temp", "models", ".venv", "__pycache__"}
SKIP_SUFFIXES = (".tmp", ".part")
MAX_SEARCH_DEPTH = 4


def project_fields(settings: dict) -> dict:
    """The fields that decide whether a saved out/ belongs to this project. The prompt is stored as a hash."""
    prompt = settings.get("prompt") or ""
    return {
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest() if prompt else "",
        "language": settings.get("language") or "en",
        "aspect": settings.get("aspect") or "16:9",
        "sources": [str(s) for s in (settings.get("sources") or [])],
    }


def _manifest_matches(manifest_path: Path, want: dict):
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return False
    saved = data.get("settings") if isinstance(data, dict) else None
    if not isinstance(saved, dict):
        return False
    for f in MATCH_FIELDS:
        got = saved.get(f)
        if f == "language":
            got = got or "en"
        if f == "sources":
            got = [str(s) for s in (got or [])]
        if got != want[f]:
            return False
    return True


def _find_manifests(root: Path, depth: int = 0):
    """project_manifest.json files inside project_bundle*/ folders, at most MAX_SEARCH_DEPTH levels down."""
    if depth > MAX_SEARCH_DEPTH or not root.is_dir():
        return
    try:
        entries = sorted(root.iterdir())
    except OSError:
        return
    for e in entries:
        if e.is_dir() and not e.name.startswith(".") and e.name not in SKIP_PARTS:
            if e.name.startswith("project_bundle") and (e / "project_manifest.json").is_file():
                yield e / "project_manifest.json"
            else:
                yield from _find_manifests(e, depth + 1)


def find_restore_source(roots, fields: dict, log=print):
    """Return (out_dir, bundle_dir) of the first saved out/ whose settings match, searching roots in order."""
    for root in roots:
        root = Path(root)
        if not root.is_dir():
            continue
        candidates = sorted(_find_manifests(root), key=lambda p: p.stat().st_mtime, reverse=True)
        for man in candidates:
            if _manifest_matches(man, fields):
                bundle = man.parent
                log(f"restore: matching saved output found: {bundle}")
                return bundle.parent, bundle
            log(f"restore: {man.parent} is for a different project (settings differ); skipped")
    return None, None


def _readable(path: Path) -> bool:
    try:
        if path.stat().st_size == 0:
            return False
        if path.suffix == ".json":
            json.loads(path.read_text(encoding="utf-8"))
        else:
            with open(path, "rb") as f:
                f.read(1)
        return True
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return False


def _safe_rel(path: Path, src_out: Path):
    rel = path.relative_to(src_out)
    parts = rel.parts
    if not parts or not parts[0].startswith(KEEP_PREFIXES):
        return None
    if any(p in SKIP_PARTS for p in parts) or path.name.endswith(SKIP_SUFFIXES):
        return None
    return rel


def copy_without_overwrite(src_out: Path, dst_out: Path, log=print) -> dict:
    """Copy kept folders from a saved out/ into dst_out. Returns counts: copied, kept_newer, same, skipped."""
    src_out, dst_out = Path(src_out), Path(dst_out)
    stats = {"copied": 0, "kept_newer": 0, "same": 0, "skipped": 0}
    for dirpath, dirnames, filenames in os.walk(src_out):
        dirnames[:] = [d for d in dirnames if d not in SKIP_PARTS and not d.startswith(".")]
        for name in filenames:
            src = Path(dirpath) / name
            rel = _safe_rel(src, src_out)
            if rel is None:
                stats["skipped"] += 1
                continue
            dst = dst_out / rel
            if dst.exists():
                if sha256_file(dst) == sha256_file(src):
                    stats["same"] += 1
                    continue
                if dst.stat().st_mtime > src.stat().st_mtime and _readable(dst):
                    stats["kept_newer"] += 1
                    log(f"restore: kept newer file {rel.as_posix()}")
                    continue
            if not _readable(src):
                stats["skipped"] += 1
                log(f"restore: saved copy of {rel.as_posix()} is unreadable; not restored")
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.name + ".restore.tmp")
            shutil.copy2(src, tmp)
            os.replace(tmp, dst)
            stats["copied"] += 1
    return stats
