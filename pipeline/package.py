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


DIGEST_NAME = "RELEASE_DIGEST.txt"   # written into each archive; not part of the bundle
RELEASE_IGNORE_DIRS = {"logs"}       # run logs change on every run; they are not release content
KEEP_ARCHIVES = 2


def release_digest(bundle: Path) -> str:
    """SHA-256 over every release file's path and content (logs excluded)."""
    h = hashlib.sha256()
    for rel in bundle_files(bundle):
        if rel.parts[0] in RELEASE_IGNORE_DIRS:
            continue
        h.update(str(rel).encode("utf-8") + b"\0" + sha256_file(bundle / rel).encode("ascii") + b"\n")
    return h.hexdigest()


def list_archives(releases: Path):
    """[(version number, path)] oldest first."""
    if not releases.exists():
        return []
    found = []
    for p in releases.iterdir():
        m = re.match(r"documentary_v(\d+)\.zip$", p.name)
        if m:
            found.append((int(m.group(1)), p))
    return sorted(found)


def _stored_digest(archive: Path):
    with zipfile.ZipFile(archive) as z:
        return z.read(DIGEST_NAME).decode("ascii") if DIGEST_NAME in z.namelist() else None


def prune(releases: Path):
    """Keep the newest KEEP_ARCHIVES archives. Returns the names removed."""
    old = list_archives(releases)[:-KEEP_ARCHIVES] if KEEP_ARCHIVES else []
    for _, p in old:
        p.unlink()
    return [p.name for _, p in old]


def make_archive(bundle: Path, releases: Path):
    """Create documentary_vNN.zip only when the release contents changed since the newest archive.

    Returns (path, report). report["status"] is "created" or "unchanged". The archive stores the release
    digest, so an unchanged bundle is recognised without rebuilding. Older archives beyond the newest two are
    removed (report["removed"]).
    """
    releases.mkdir(parents=True, exist_ok=True)
    digest = release_digest(bundle)
    existing = list_archives(releases)
    if existing:
        latest = existing[-1][1]
        if _stored_digest(latest) == digest:
            with zipfile.ZipFile(latest) as z:
                if z.testzip() is not None:
                    raise RuntimeError(f"archive CRC failed: {latest.name}")
            return latest, {"status": "unchanged", "verified": True, "removed": prune(releases),
                            "files": len(zipfile.ZipFile(latest).namelist()), "bytes": latest.stat().st_size}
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
        z.writestr(DIGEST_NAME, digest)
    os.replace(tmp, out)
    report = verify_archive(out, bundle, files)
    report["status"] = "created"
    report["removed"] = prune(releases)
    return out, report


def verify_archive(archive: Path, bundle: Path, files):
    with zipfile.ZipFile(archive) as z:
        bad = z.testzip()
        if bad is not None:
            raise RuntimeError(f"archive CRC failed on {bad}")
        names = sorted(z.namelist())
        expected = sorted([str(f) for f in files] + [DIGEST_NAME])
        if names != expected:
            raise RuntimeError("archive file list differs from bundle")
        for name in names:
            if name == DIGEST_NAME:
                continue
            with z.open(name) as f:
                h = hashlib.sha256(f.read()).hexdigest()
            if h != sha256_file(bundle / name):
                raise RuntimeError(f"checksum mismatch: {name}")
    return {"files": len(names), "bytes": archive.stat().st_size, "verified": True}
