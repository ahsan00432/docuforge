"""Resumable state: content hashes, atomic writes, and the run_step contract (spec section 3)."""
import hashlib
import json
import os
from pathlib import Path

from .errors import ValidationError

CODE_VERSION = "0.3.0"  # bump when any step's output logic changes, so cached outputs are rebuilt


def sha256_of(*parts) -> str:
    h = hashlib.sha256()
    for p in parts:
        if isinstance(p, (dict, list, tuple)):
            p = json.dumps(p, sort_keys=True, default=str)
        h.update(str(p).encode("utf-8"))
        h.update(b"\x1f")
    return h.hexdigest()


def sha256_file(path) -> str:
    """SHA-256 of a file's bytes (streamed, so large media does not hit memory limits)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def relative_path(path, root) -> str:
    """Always store paths relative to the bundle root, never absolute or escaping it."""
    path = Path(path).resolve()
    root = Path(root).resolve()
    rel = path.relative_to(root).as_posix()
    if rel.startswith("..") or Path(rel).is_absolute():
        raise ValueError(f"path outside the bundle: {path}")
    return rel


def save_json_atomic(path, obj):
    """Write JSON to a sibling .tmp file, fsync, then os.replace (atomic on one filesystem)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class Manifest:
    """project_manifest.json: one record per step {hash, file_sha256, status, path}, plus per-candidate records."""

    def __init__(self, root):
        self.root = Path(root)
        self.path = self.root / "project_manifest.json"
        self.data = {"version": 1, "steps": {}}
        if self.path.exists():
            try:
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict) and isinstance(loaded.get("steps"), dict):
                    self.data = loaded
            except (json.JSONDecodeError, UnicodeDecodeError):
                # A corrupt manifest must never be trusted; start clean and let steps re-validate.
                self.data = {"version": 1, "steps": {}}
        self.data.setdefault("steps", {})
        self.data.setdefault("candidates", {})
        self.deadline = None          # monotonic deadline for safe stops (set by run.py)

    @property
    def steps(self):
        return self.data["steps"]

    @property
    def candidates(self):
        return self.data.setdefault("candidates", {})

    def save(self):
        save_json_atomic(self.path, self.data)

    def set_candidate(self, key, inputs_hash, path, sha256, size):
        """Atomically record a finished video candidate so a later session does not re-render it."""
        self.candidates[key] = {
            "inputs": inputs_hash, "path": relative_path(path, self.root),
            "file_sha256": sha256, "bytes": size, "status": "done",
        }
        self.save()

    def candidate_valid(self, key, inputs_hash):
        rec = self.candidates.get(key)
        if isinstance(rec, dict) and rec.get("inputs") == inputs_hash and rec.get("status") == "done":
            return rec
        return None


def run_step(m: Manifest, key, inputs, out_path, produce, validate, min_bytes=1, code_version=CODE_VERSION):
    """Produce out_path atomically, or skip it when its recorded hash still matches and it validates.

    inputs: values that determine the output (upstream hashes, prompts, seeds, config slice, model id).
    produce(tmp_path): writes the output to tmp_path (same directory, same extension).
    validate(path) -> bool: media/JSON validation of a candidate file.
    Because upstream hashes are part of `inputs`, changing an upstream step invalidates every dependant.
    The manifest is saved atomically right after each finished step, with a relative path and file hash.
    """
    out = Path(out_path)
    h = sha256_of(*inputs, code_version)
    plan = m.data.setdefault("plan", [])
    if key not in plan:                  # the plan: every step reached, in order; saved before the limit check,
        plan.append(key)                 # so a stop leaves the pending step in the plan as "remaining"
        m.save()
    check_deadline(m)
    rec = m.steps.get(key)
    if rec and rec.get("hash") == h and rec.get("status") in ("done", "needs_review") \
            and out.exists() and out.stat().st_size >= min_bytes and validate(out):
        saved_hash = rec.get("file_sha256")
        if not saved_hash or saved_hash == sha256_file(out):
            if not saved_hash:
                rec["file_sha256"] = sha256_file(out)
                rec["path"] = relative_path(out, m.root)
                m.save()
            return out, "skipped"

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = out.parent / ".tmp"
    tmp_dir.mkdir(exist_ok=True)
    tmp = tmp_dir / out.name
    if tmp.exists():
        tmp.unlink()

    produce(tmp)

    if not tmp.exists() or tmp.stat().st_size < min_bytes:
        raise ValidationError(f"{key}: output missing or smaller than {min_bytes} bytes")
    if not validate(tmp):
        raise ValidationError(f"{key}: output failed validation")

    os.replace(tmp, out)
    m.steps[key] = {"hash": h, "status": "done", "path": relative_path(out, m.root),
                    "file_sha256": sha256_file(out)}
    m.save()
    return out, "done"


def check_deadline(m: Manifest, margin_sec: float = 0.0) -> None:
    """Raise TimeBudgetExceeded before starting a new item when the session deadline is near."""
    import time
    from .errors import TimeBudgetExceeded
    deadline = getattr(m, "deadline", None)
    if deadline is not None and time.monotonic() + margin_sec >= deadline:
        raise TimeBudgetExceeded("session time budget reached; saving state before the limit")



def mark_status(m: Manifest, key, status, note=""):
    rec = m.steps.get(key, {})
    rec["status"] = status
    if note:
        rec["note"] = note
    m.steps[key] = rec
    m.save()
