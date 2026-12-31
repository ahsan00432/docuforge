"""Item 8: a new archive only when the release contents change; the newest two archives are kept."""
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import package  # noqa: E402


@pytest.fixture
def bundle(tmp_path):
    b = tmp_path / "project_bundle"
    (b / "media").mkdir(parents=True)
    (b / "docs").mkdir(parents=True)
    (b / "logs").mkdir(parents=True)
    (b / "media" / "clip.bin").write_bytes(b"v1" * 500)
    (b / "docs" / "notes.txt").write_text("notes")
    (b / "logs" / "run.log").write_text("first run")
    return b


def _releases(tmp_path):
    return sorted(p.name for p in (tmp_path / "releases").glob("documentary_v*.zip"))


def test_unchanged_contents_do_not_make_a_new_archive(bundle, tmp_path):
    first, rep1 = package.make_archive(bundle, tmp_path / "releases")
    again, rep2 = package.make_archive(bundle, tmp_path / "releases")
    assert again == first
    assert _releases(tmp_path) == ["documentary_v01.zip"]
    assert rep2["status"] == "unchanged" and rep2["verified"]
    assert rep1["status"] == "created"


def test_a_log_change_alone_is_not_a_content_change(bundle, tmp_path):
    package.make_archive(bundle, tmp_path / "releases")
    (bundle / "logs" / "run.log").write_text("second run, different log")
    again, rep = package.make_archive(bundle, tmp_path / "releases")
    assert _releases(tmp_path) == ["documentary_v01.zip"] and rep["status"] == "unchanged"


def test_a_changed_file_makes_a_new_archive(bundle, tmp_path):
    package.make_archive(bundle, tmp_path / "releases")
    (bundle / "media" / "clip.bin").write_bytes(b"v2" * 500)
    new, rep = package.make_archive(bundle, tmp_path / "releases")
    assert new.name == "documentary_v02.zip" and rep["status"] == "created" and rep["verified"]


def test_only_the_latest_two_archives_are_kept(bundle, tmp_path):
    for i in range(4):
        (bundle / "docs" / "notes.txt").write_text(f"version {i}")
        package.make_archive(bundle, tmp_path / "releases")
    assert _releases(tmp_path) == ["documentary_v03.zip", "documentary_v04.zip"]


def test_kept_archives_still_pass_the_integrity_check(bundle, tmp_path):
    package.make_archive(bundle, tmp_path / "releases")
    (bundle / "docs" / "notes.txt").write_text("changed")
    archive, rep = package.make_archive(bundle, tmp_path / "releases")
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert z.read(package.DIGEST_NAME).decode() == package.release_digest(bundle)
    assert rep["verified"]
