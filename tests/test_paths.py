"""Bug 1: fix_paths.py must map media paths for Windows and POSIX, survive moves, and decode URIs correctly."""
import json
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path, PurePosixPath, PureWindowsPath

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def P():
    from pipeline import paths
    return paths


# ---------- URI building and decoding (pure path logic, both platforms) ----------
def test_posix_uri_spaces_and_unicode_roundtrip():
    p = P()
    uri = p.to_uri(PurePosixPath("/home/u/Build Root é/a b.mp4"))
    assert uri == "file://localhost/home/u/Build%20Root%20%C3%A9/a%20b.mp4"
    assert p.from_uri(uri) == "/home/u/Build Root é/a b.mp4"


def test_windows_uri_spaces_and_unicode_roundtrip():
    p = P()
    win = r"C:\Users\Ali Khan\Doc é\media\x.mp4"
    uri = p.to_uri(PureWindowsPath(win))
    assert uri == "file://localhost/C%3A/Users/Ali%20Khan/Doc%20%C3%A9/media/x.mp4"
    assert p.from_uri(uri) == win, "Windows URIs must decode to a Windows path, not '/C:/...'"


def test_remap_windows_root_to_windows_root():
    p = P()
    old = r"C:\Build\project_bundle"
    new = r"D:\Films\Doc Forge\project_bundle"
    uri = p.to_uri(PureWindowsPath(r"C:\Build\project_bundle\media\video\selected\S001.mp4"))
    out = p.remap_uri(uri, old, new)
    assert p.from_uri(out) == r"D:\Films\Doc Forge\project_bundle\media\video\selected\S001.mp4"


def test_remap_linux_build_to_windows_install():
    p = P()
    uri = p.to_uri(PurePosixPath("/kaggle/working/project_bundle/media/graphics/title_C1.png"))
    out = p.remap_uri(uri, "/kaggle/working/project_bundle", r"C:\Users\Ali\My Films\project_bundle")
    assert p.from_uri(out) == r"C:\Users\Ali\My Films\project_bundle\media\graphics\title_C1.png"


def test_remap_refuses_paths_outside_the_bundle():
    p = P()
    uri = p.to_uri(PurePosixPath("/elsewhere/clip.mp4"))
    assert p.remap_uri(uri, "/kaggle/working/project_bundle", "/tmp/x/project_bundle") is None


# ---------- the generated fix_paths.py, run for real ----------
def _make_bundle(base: Path) -> Path:
    from pipeline import xml_export as X
    b = base / "project_bundle"
    (b / "media/video/selected").mkdir(parents=True)
    (b / "premiere").mkdir(parents=True)
    clip = b / "media/video/selected/S001.mp4"
    clip.write_bytes(b"x" * 600)
    seq = {"name": "t", "total_frames": 24,
           "video": {"V1": [{"id": "c", "name": "c", "start": 0, "end": 24, "in": 0, "out": 24,
                             "media_frames": 24, "path": clip, "file_id": "f"}]},
           "audio": {"A1": []}}
    X.write_timeline(seq, b / "premiere/timeline.xml")
    (b / "project_manifest.json").write_text(json.dumps({"built_root": str(b)}), encoding="utf-8")
    (b / "premiere/fix_paths.py").write_text(X.fix_paths_script(), encoding="utf-8")
    return b


def _run_fixer(bundle: Path):
    r = subprocess.run([sys.executable, str(bundle / "premiere/fix_paths.py"), str(bundle)],
                       capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def _uris(bundle: Path):
    return [e.text for e in ET.parse(bundle / "premiere/timeline.xml").getroot().iter("pathurl")]


def test_fixer_survives_two_moves_and_reruns(tmp_path):
    b1 = _make_bundle(tmp_path / "Build Root é")
    b2 = tmp_path / "moved one" / "project_bundle"
    b2.parent.mkdir()
    shutil.move(str(b1), str(b2))
    code, out = _run_fixer(b2)
    assert code == 0, out
    assert all(str(b2) in u or "project_bundle" in u for u in _uris(b2))

    b3 = tmp_path / "moved two" / "project_bundle"
    b3.parent.mkdir()
    shutil.move(str(b2), str(b3))
    code, out = _run_fixer(b3)
    assert code == 0, f"second move must still resolve: {out}"
    assert "missing after fix: 0" in out

    before = _uris(b3)
    code, out = _run_fixer(b3)   # running twice must be a no-op
    assert code == 0 and _uris(b3) == before


def test_fixer_fails_loudly_when_media_is_gone(tmp_path):
    b = _make_bundle(tmp_path)
    (b / "media/video/selected/S001.mp4").unlink()
    code, out = _run_fixer(b)
    assert code != 0 and "missing" in out


def test_fixer_handles_spaces_and_unicode_in_moved_path(tmp_path):
    b1 = _make_bundle(tmp_path / "x")
    b2 = tmp_path / "Mes Films é" / "project_bundle"
    b2.parent.mkdir()
    shutil.move(str(b1), str(b2))
    code, out = _run_fixer(b2)
    assert code == 0, out
    assert "missing after fix: 0" in out
