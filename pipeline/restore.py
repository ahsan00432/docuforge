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


# ---------------------------------------------------------------- LOG
def resume_line(manifest, restored: int):
    """The one-line resume report: restored N, skipped N, remaining N, and the next step.

    skipped = steps of the saved plan whose recorded files are present (they will not run again).
    remaining = the other steps of the saved plan. With no saved plan the remaining count is unknown.
    """
    plan = list(manifest.data.get("plan", []))
    if not plan:
        nxt = "first step of the pipeline (no saved plan yet)"
        return (f"resume: restored {restored}, skipped 0, remaining unknown; next step: {nxt}",
                {"restored": restored, "skipped": 0, "remaining": None, "next": nxt})
    done = [k for k in plan if isinstance(manifest.steps.get(k), dict)
            and manifest.steps[k].get("status") in ("done", "needs_review")]
    todo = [k for k in plan if k not in done]
    nxt = todo[0] if todo else "none: every saved step is complete (run package or export if needed)"
    line = f"resume: restored {restored}, skipped {len(done)}, remaining {len(todo)}; next step: {nxt}"
    return line, {"restored": restored, "skipped": len(done), "remaining": len(todo), "next": nxt}


# ---------------------------------------------------------------- VERIFY
# Pipeline order of the step families (keys look like "<family>" or "<family>:<item>").
STAGE_ORDER = ("s01_research", "s02_script", "s02b_visual_bible", "s03_narration", "s04_shots",
               "s05_keyframe", "s06_gen", "s06_select", "s07_title", "s07_label", "s08_sound", "s08_line",
               "s09_finish", "s10_export")


def _family(key: str) -> str:
    return key.split(":", 1)[0]


def _rank(key: str) -> int:
    fam = _family(key)
    return STAGE_ORDER.index(fam) if fam in STAGE_ORDER else len(STAGE_ORDER)


def _item(key: str):
    return key.split(":", 1)[1] if ":" in key else None


def _dependants(bad_key: str, keys):
    """Steps that must be redone because bad_key was. A global step (no item) feeds every later step. A per-item
    step (a narration line, a shot) feeds only the later global steps and the later steps for the same item."""
    r, item = _rank(bad_key), _item(bad_key)
    out = {bad_key}
    for k in keys:
        if _rank(k) < r:
            continue
        if _rank(k) == r:
            # same family: only the same item, unless the bad one is global (then the whole family is stale)
            if item is None or _item(k) == item:
                out.add(k)
            continue
        if item is None or _item(k) is None or _item(k) == item:
            out.add(k)
    return out


def verify_restored(manifest, bundle) -> dict:
    """Hash and read back every recorded file. Drop the records of broken steps and of whatever depends on them.

    Files are never deleted here: run_step sees the missing record and rebuilds the item atomically. The
    manifest is saved atomically. Returns {"checked", "invalid": [keys], "dropped": [keys], "kept": n}.
    """
    bundle = Path(bundle)
    checked, invalid = 0, []
    for key, rec in list(manifest.steps.items()):
        if not isinstance(rec, dict) or not rec.get("path"):
            continue                       # no file recorded (e.g. a status-only record): nothing to verify
        checked += 1
        p = bundle / rec["path"]
        ok = p.is_file() and _readable(p) and (not rec.get("file_sha256") or sha256_file(p) == rec["file_sha256"])
        if not ok:
            invalid.append(key)
    dropped = set()
    for bad in invalid:
        dropped |= _dependants(bad, list(manifest.steps))
    for key in dropped:
        manifest.steps.pop(key, None)
    if dropped:
        manifest.save()
    return {"checked": checked, "invalid": sorted(invalid), "dropped": sorted(dropped),
            "kept": len(manifest.steps)}
