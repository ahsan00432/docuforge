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
    """project_manifest.json: one record per step {hash, status, path}."""

    def __init__(self, root):
        self.root = Path(root)
        self.path = self.root / "project_manifest.json"
        self.data = {"version": 1, "steps": {}}
        if self.path.exists():
            try:
                self.data = json.loads(self.path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                # A corrupt manifest must never be trusted; start clean and let steps re-validate.
                self.data = {"version": 1, "steps": {}}

    @property
    def steps(self):
        return self.data["steps"]

    def save(self):
        save_json_atomic(self.path, self.data)


def run_step(m: Manifest, key, inputs, out_path, produce, validate, min_bytes=1, code_version=CODE_VERSION):
    """Produce out_path atomically, or skip it when its recorded hash still matches and it validates.

    inputs: values that determine the output (upstream hashes, prompts, seeds, config slice, model id).
    produce(tmp_path): writes the output to tmp_path (same directory, same extension).
    validate(path) -> bool: media/JSON validation of a candidate file.
    Because upstream hashes are part of `inputs`, changing an upstream step invalidates every dependant.
    """
    out = Path(out_path)
    h = sha256_of(*inputs, code_version)
    rec = m.steps.get(key)
    if rec and rec.get("hash") == h and rec.get("status") in ("done", "needs_review") \
            and out.exists() and validate(out):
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
    m.steps[key] = {"hash": h, "status": "done", "path": str(out.relative_to(m.root))}
    m.save()
    return out, "done"


def mark_status(m: Manifest, key, status, note=""):
    rec = m.steps.get(key, {})
    rec["status"] = status
    if note:
        rec["note"] = note
    m.steps[key] = rec
    m.save()
