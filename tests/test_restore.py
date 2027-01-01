"""Cross-session restore: find a saved out/ folder for this project and copy it in without overwriting newer files."""
import json
import os
import time

import pytest

from pipeline import restore as R


def _settings(prompt="a lighthouse keeper", language="en", aspect="16:9", sources=("notes.txt",)):
    return {"prompt": prompt, "language": language, "aspect": aspect, "sources": list(sources)}


def _make_out(root, settings, files=None):
    """A saved out/ folder: out/project_bundle with a manifest recording the settings, plus some outputs."""
    out = root / "out"
    bundle = out / "project_bundle"
    bundle.mkdir(parents=True)
    rec = {"prompt_sha256": R.project_fields(settings)["prompt_sha256"], "language": settings["language"],
           "aspect": settings["aspect"], "sources": settings["sources"]}
    (bundle / "project_manifest.json").write_text(json.dumps({"version": 1, "steps": {}, "settings": rec}),
                                                  encoding="utf-8")
    for rel, data in (files or {}).items():
        p = bundle / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    return out


def test_project_match_requires_same_prompt_language_aspect_and_sources(tmp_path):
    base = _settings()
    out = _make_out(tmp_path / "prev", base)
    for changed in (_settings(prompt="other"), _settings(language="hi"), _settings(aspect="9:16"),
                    _settings(sources=("other.txt",))):
        found, _ = R.find_restore_source([tmp_path / "prev"], R.project_fields(changed))
        assert found is None, changed
    found, bundle = R.find_restore_source([tmp_path / "prev"], R.project_fields(base))
    assert found == out and bundle.name == "project_bundle"


def test_restore_from_is_searched_before_kaggle_input(tmp_path):
    base = _settings()
    first = tmp_path / "restore_from"
    second = tmp_path / "kaggle_input"
    _make_out(first, base)
    _make_out(second, base)
    found, _ = R.find_restore_source([first, second], R.project_fields(base))
    assert found == first / "out"


def test_copy_never_overwrites_a_newer_valid_file(tmp_path):
    base = _settings()
    src = _make_out(tmp_path / "prev", base, {"docs/script.json": b'{"v": "old"}'})
    dst = tmp_path / "working" / "out"
    (dst / "project_bundle" / "docs").mkdir(parents=True)
    newer = dst / "project_bundle" / "docs" / "script.json"
    newer.write_bytes(b'{"v": "new"}')
    now = time.time()
    os.utime(newer, (now, now))
    os.utime(src / "project_bundle" / "docs" / "script.json", (now - 3600, now - 3600))

    stats = R.copy_without_overwrite(src, dst)
    assert newer.read_bytes() == b'{"v": "new"}'
    assert stats["kept_newer"] >= 1


def test_copy_replaces_a_newer_unreadable_file_with_a_valid_older_copy(tmp_path):
    base = _settings()
    src = _make_out(tmp_path / "prev", base, {"docs/script.json": b'{"v": "good"}'})
    dst = tmp_path / "working" / "out"
    (dst / "project_bundle" / "docs").mkdir(parents=True)
    broken = dst / "project_bundle" / "docs" / "script.json"
    broken.write_bytes(b"{truncated")
    now = time.time()
    os.utime(broken, (now, now))
    os.utime(src / "project_bundle" / "docs" / "script.json", (now - 3600, now - 3600))
    R.copy_without_overwrite(src, dst)
    assert broken.read_bytes() == b'{"v": "good"}'


def test_copy_leaves_out_temp_models_venv_and_partial_files_behind(tmp_path):
    base = _settings()
    src = _make_out(tmp_path / "prev", base, {"media/video/x.mp4": b"v" * 10})
    (src / "temp" / "preview_parts").mkdir(parents=True)
    (src / "temp" / "preview_parts" / "a.mp4").write_bytes(b"x")
    (src / "project_bundle" / ".tmp").mkdir()
    (src / "project_bundle" / ".tmp" / "half.mp4").write_bytes(b"x")
    (src / "project_bundle" / "partial.mp4.part").write_bytes(b"x")
    (src / "models").mkdir()
    (src / "models" / "m.bin").write_bytes(b"x")
    dst = tmp_path / "working" / "out"
    stats = R.copy_without_overwrite(src, dst)
    assert (dst / "project_bundle" / "media" / "video" / "x.mp4").exists()
    assert not (dst / "temp").exists()
    assert not (dst / "models").exists()
    assert not (dst / "project_bundle" / ".tmp").exists()
    assert not (dst / "project_bundle" / "partial.mp4.part").exists()
    assert stats["copied"] >= 2
