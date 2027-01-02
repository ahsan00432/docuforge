"""STOP SAFELY before MAX_HOURS, and the resume log line: restored N, skipped N, remaining N, next step."""
import importlib.util
import json
import time
from pathlib import Path

from pipeline import restore as R
from pipeline.state import Manifest

ROOT = Path(__file__).resolve().parents[1]


def _run_module():
    spec = importlib.util.spec_from_file_location("run_mod", ROOT / "run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_resume_line_counts_restored_skipped_remaining_and_names_the_next_step(tmp_path):
    bundle = tmp_path / "project_bundle"
    bundle.mkdir()
    (bundle / "docs").mkdir()
    (bundle / "docs" / "claims.json").write_text("{}", encoding="utf-8")
    m = Manifest(bundle)
    m.steps["s01_research"] = {"hash": "h", "status": "done", "path": "docs/claims.json",
                               "file_sha256": R.sha256_file(bundle / "docs" / "claims.json")}
    m.data["plan"] = ["s01_research", "s02_script", "s03_narration:L01"]
    m.save()
    line, info = R.resume_line(Manifest(bundle), restored=3)
    assert line == "resume: restored 3, skipped 1, remaining 2; next step: s02_script"
    assert info == {"restored": 3, "skipped": 1, "remaining": 2, "next": "s02_script"}


def test_resume_line_without_a_saved_plan_says_so(tmp_path):
    bundle = tmp_path / "project_bundle"
    bundle.mkdir()
    line, info = R.resume_line(Manifest(bundle), restored=0)
    assert line.startswith("resume: restored 0, skipped 0, remaining unknown")
    assert info["next"] == "first step of the pipeline (no saved plan yet)"


def test_dry_run_stops_before_the_session_limit_and_saves_state(tmp_path, monkeypatch):
    run = _run_module()
    monkeypatch.setattr(run, "MAX_HOURS", 11.0)
    monkeypatch.setattr(run, "SESSION_START", time.monotonic() - 11.0 * 3600)   # the limit is already here
    out = tmp_path / "out"
    rc = run.main(["dry-run", "--out", str(out)])
    assert rc == 4                                                    # 4: stopped safely, run again to continue
    bundle = out / "project_bundle"
    progress = (bundle / "logs" / "PROGRESS.md").read_text(encoding="utf-8")
    assert "stopped safely" in progress
    json.loads((bundle / "project_manifest.json").read_text(encoding="utf-8"))   # saved, valid JSON
    log = (bundle / "logs" / "run.log").read_text(encoding="utf-8")
    assert "stopped safely" in log and "next step" in log
    assert not list((bundle).rglob("*.tmp"))                           # no half-written file left behind


def test_the_limit_is_not_reached_so_the_run_is_not_stopped(tmp_path, monkeypatch):
    run = _run_module()
    monkeypatch.setattr(run, "MAX_HOURS", 11.0)
    monkeypatch.setattr(run, "SESSION_START", time.monotonic())
    assert run.session_deadline() > time.monotonic() + 3600


def test_kaggle_cell_tells_the_user_how_to_continue_after_a_safe_stop(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("kr", ROOT / "tools" / "kaggle_run.py")
    K = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(K)
    logs = []
    monkeypatch.setattr(K, "log", logs.append)
    monkeypatch.setattr(K, "PROMPT", "idea")
    monkeypatch.setattr(K, "check_settings", lambda *a, **k: [])
    monkeypatch.setattr(K, "load_secrets", lambda: [])
    monkeypatch.setattr(K, "ensure_repo", lambda *a: "abc123")
    monkeypatch.setattr(K, "prepare_venv", lambda *a, **kw: ("py", "reused", "ok"))
    monkeypatch.setattr(K, "torch_report", lambda py: {"cuda": False})
    monkeypatch.setattr(K, "run_pipeline", lambda *a, **kw: 4)
    assert K.main() == 4
    assert any("RESTORE_FROM" in l for l in logs)
