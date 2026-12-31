"""Item 7: runs and tests must not modify the tracked PROGRESS.md in the repository.

The run status goes to the bundle (<out>/project_bundle/logs/PROGRESS.md); the repo file is maintained by hand.
"""
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import run  # noqa: E402
from pipeline.state import Manifest  # noqa: E402


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_write_progress_does_not_touch_repo_progress(tmp_path):
    repo_progress = ROOT / "PROGRESS.md"
    before = _sha(repo_progress)
    bundle = tmp_path / "project_bundle"
    bundle.mkdir()
    run.write_progress(bundle, Manifest(bundle), "packaged", "archive documentary_v01.zip")
    assert _sha(repo_progress) == before, "a run changed the tracked PROGRESS.md"
    assert (bundle / "logs" / "PROGRESS.md").exists()
    assert "packaged" in (bundle / "logs" / "PROGRESS.md").read_text(encoding="utf-8")
