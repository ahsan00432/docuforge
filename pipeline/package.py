"""Packaging: versioned archive, store mode, integrity test (spec section 12)."""
import hashlib
import os
import re
import shutil
import zipfile
from pathlib import Path

from .errors import DiskLow

EXCLUDE_DIRS = {".tmp", "models", "cache", "__pycache__"}
EXCLUDE_SUFFIXES = {".tmp"}


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bundle_files(bundle: Path):
    out = []
    for p in sorted(bundle.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(bundle)
        if any(part in EXCLUDE_DIRS for part in rel.parts) or p.suffix in EXCLUDE_SUFFIXES:
            continue
        out.append(rel)
    return out


def next_version(releases: Path) -> str:
    releases.mkdir(parents=True, exist_ok=True)
    used = [int(m.group(1)) for p in releases.iterdir()
            for m in [re.match(r"documentary_v(\d+)\.(zip|rar)$", p.name)] if m]
    return f"v{(max(used) if used else 0) + 1:02d}"


def bundle_size(bundle: Path) -> int:
    return sum((bundle / r).stat().st_size for r in bundle_files(bundle))


def make_archive(bundle: Path, releases: Path):
    """Create documentary_vNN.zip (store mode; RAR is not available in this build), then verify it.
    Returns (path, report)."""
    releases.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(releases).free
    need = bundle_size(bundle) * 1.1
    if free < need:
        raise DiskLow(f"need {need/2**20:.0f} MB free, have {free/2**20:.0f} MB")
    version = next_version(releases)
    out = releases / f"documentary_{version}.zip"
    tmp = out.with_suffix(".zip.tmp")
    files = bundle_files(bundle)
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as z:
        for rel in files:
            z.write(bundle / rel, arcname=str(rel))
    os.replace(tmp, out)
    report = verify_archive(out, bundle, files)
    return out, report


def verify_archive(archive: Path, bundle: Path, files):
    with zipfile.ZipFile(archive) as z:
        bad = z.testzip()
        if bad is not None:
            raise RuntimeError(f"archive CRC failed on {bad}")
        names = sorted(z.namelist())
        expected = sorted(str(f) for f in files)
        if names != expected:
            raise RuntimeError("archive file list differs from bundle")
        for name in names:
            with z.open(name) as f:
                h = hashlib.sha256(f.read()).hexdigest()
            if h != sha256_file(bundle / name):
                raise RuntimeError(f"checksum mismatch: {name}")
    return {"files": len(names), "bytes": archive.stat().st_size, "verified": True}
