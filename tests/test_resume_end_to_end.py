"""End-to-end resume, as the spec's test: stop a dry run midway, copy out/ to a fake Kaggle input folder, delete
the original output and the temp folder, rerun. Finished steps must not run again."""
import importlib.util
import json
import shutil
from pathlib import Path

from pipeline import stages as S
from pipeline.state import Manifest

ROOT = Path(__file__).resolve().parents[1]
STOP_AFTER_STEPS = 15


def _run_module():
    spec = importlib.util.spec_from_file_location("run_e2e", ROOT / "run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _recording_run_step(real, executed, stop_after=None):
    """Wraps run_step: records each key whose produce() actually runs. Optionally stops the run after N steps."""
    calls = {"n": 0}

    def wrapped(m, key, inputs, out_path, produce, validate, min_bytes=1, **kw):
        calls["n"] += 1
        if stop_after is not None and calls["n"] > stop_after:
            m.deadline = 0.0                       # the session limit is reached: no new item starts
        def counting(tmp):
            executed.append(key)
            return produce(tmp)
        return real(m, key, inputs, out_path, counting, validate, min_bytes=min_bytes, **kw)
    return wrapped


def test_stop_midway_copy_delete_and_rerun_does_not_repeat_finished_steps(tmp_path, monkeypatch):
    run = _run_module()
    work = tmp_path / "working"
    kaggle_temp = tmp_path / "kaggle_temp"
    monkeypatch.setenv("DOCUFORGE_TEMP", str(kaggle_temp))
    monkeypatch.delenv("RESTORE_FROM", raising=False)
    monkeypatch.setattr(run, "RESTORE_FROM", None)
    out = work / "out"
    real = S.run_step

    # --- run 1: stop midway
    first_executed = []
    monkeypatch.setattr(S, "run_step", _recording_run_step(real, first_executed, STOP_AFTER_STEPS))
    rc1 = run.main(["dry-run", "--out", str(out)])
    assert rc1 == run.STOPPED_EXIT
    saved = json.loads((out / "project_bundle" / "project_manifest.json").read_text(encoding="utf-8"))
    finished_1 = sorted(k for k, v in saved["steps"].items() if v.get("status") == "done")
    assert 0 < len(finished_1) < len(saved["plan"])                # really midway
    assert (out / "project_bundle" / "logs" / "PROGRESS.md").read_text(encoding="utf-8").count("stopped safely")

    # --- copy out/ to a fake Kaggle input folder, delete the original and the temp folder
    fake_input = tmp_path / "kaggle_input" / "previous_run"
    shutil.copytree(out, fake_input / "out")
    shutil.rmtree(out)
    shutil.rmtree(kaggle_temp, ignore_errors=True)
    assert not out.exists()

    # --- run 2: rerun with the previous output attached
    monkeypatch.setenv("RESTORE_FROM", str(fake_input))
    second_executed = []
    monkeypatch.setattr(S, "run_step", _recording_run_step(real, second_executed))
    rc2 = run.main(["dry-run", "--out", str(out)])
    assert rc2 == 0

    rerun = set(second_executed) & set(finished_1)
    assert not rerun, f"finished steps ran again: {sorted(rerun)}"
    assert len(second_executed) > 0                       # the pending step(s) really ran in run 2
    logs = (out / "project_bundle" / "logs" / "run.log").read_text(encoding="utf-8")
    assert "restore: from" in logs and "verify: checked" in logs
    assert "resume: restored" in logs
    # every step in the saved plan is now done, and the scratch folder stayed out of the output
    final = Manifest(out / "project_bundle")
    assert all(final.steps[k]["status"] == "done" for k in final.data["plan"] if k in final.steps)
    assert not (out / "temp").exists()
