"""Bug 10: export and package work on an existing bundle (including a dry-run bundle) without
regenerating media, and fail clearly when the bundle is incomplete.

Uses one real dry run per module (about two minutes); each test works on a copy of it.
"""
import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _run(args, cwd=ROOT, timeout=900):
    return subprocess.run([sys.executable, "run.py", *args], cwd=cwd, capture_output=True, text=True,
                          timeout=timeout)


# Scratch space lives in the workspace, not /tmp: a dry-run bundle is about 270 MB and /tmp is small.
SCRATCH = ROOT / "out" / "test-scratch"


_PROGRESS_BEFORE = {}


@pytest.fixture(scope="module")
def dry_out():
    out = SCRATCH / "dry"
    shutil.rmtree(SCRATCH, ignore_errors=True)
    out.mkdir(parents=True)
    tracked = ROOT / "PROGRESS.md"
    _PROGRESS_BEFORE["sha"] = hashlib.sha256(tracked.read_bytes()).hexdigest()
    r = _run(["dry-run", "--out", str(out)])
    assert r.returncode == 0, r.stdout + r.stderr
    yield out
    shutil.rmtree(SCRATCH, ignore_errors=True)


def test_dry_run_leaves_tracked_progress_md_unchanged(dry_out):
    after = hashlib.sha256((ROOT / "PROGRESS.md").read_bytes()).hexdigest()
    assert after == _PROGRESS_BEFORE["sha"], "a dry run modified the tracked PROGRESS.md"


@pytest.fixture
def copy_of(dry_out, request):
    dst = SCRATCH / request.node.name
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(dry_out, dst)
    yield dst
    shutil.rmtree(dst, ignore_errors=True)


def _manifest(out):
    return json.loads((out / "project_bundle" / "project_manifest.json").read_text())


def _digests(out):
    b = out / "project_bundle"
    return {p.relative_to(b).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (b / "media").rglob("*") if p.is_file()}


def test_export_works_on_dry_run_bundle_without_the_required_inputs(copy_of):
    before = _digests(copy_of)
    r = _run(["export", "--out", str(copy_of)])
    assert "Missing required inputs" not in r.stdout + r.stderr
    assert r.returncode == 0, r.stdout + r.stderr
    assert _digests(copy_of) == before, "export must not regenerate or change any media"


def test_export_skips_unchanged_steps(copy_of):
    r = _run(["export", "--out", str(copy_of)])
    assert r.returncode == 0, r.stdout + r.stderr
    steps = _manifest(copy_of)["steps"]
    assert steps["s10_export:timeline"]["status"] == "done"


def test_package_works_on_existing_bundle_and_verifies(copy_of):
    before = sorted((copy_of / "releases").glob("*.zip"))
    r = _run(["package", "--out", str(copy_of)])
    assert "Missing required inputs" not in r.stdout + r.stderr
    assert r.returncode == 0, r.stdout + r.stderr
    # Unchanged contents: the existing archive is reused, no new version (item 8).
    after = sorted((copy_of / "releases").glob("*.zip"))
    assert after == before
    with zipfile.ZipFile(after[-1]) as z:
        assert z.testzip() is None
        assert "premiere/timeline.xml" in z.namelist()
    # A changed release file gives a new, verified archive.
    (copy_of / "project_bundle" / "docs" / "overrides.json").write_text('{"S001": "c2"}\n', encoding="utf-8")
    r2 = _run(["package", "--out", str(copy_of)])
    assert r2.returncode == 0, r2.stdout + r2.stderr
    newest = sorted((copy_of / "releases").glob("*.zip"))[-1]
    assert newest.name != before[-1].name
    with zipfile.ZipFile(newest) as z:
        assert z.testzip() is None


def test_export_fails_clearly_when_a_selected_clip_is_missing(copy_of):
    (copy_of / "project_bundle/media/video/selected/S002.mp4").unlink()
    r = _run(["export", "--out", str(copy_of)])
    assert r.returncode == 2
    assert "S002.mp4" in r.stdout + r.stderr
    assert "incomplete" in (r.stdout + r.stderr).lower()


def test_package_fails_clearly_without_a_timeline(copy_of):
    (copy_of / "project_bundle/premiere/timeline.xml").unlink()
    r = _run(["package", "--out", str(copy_of)])
    assert r.returncode == 2
    assert "timeline.xml" in r.stdout + r.stderr


def test_export_on_missing_bundle_says_so(tmp_path):
    r = _run(["export", "--out", str(tmp_path / "nothing")])
    assert r.returncode == 2
    assert "no bundle" in (r.stdout + r.stderr).lower() or "incomplete" in (r.stdout + r.stderr).lower()
