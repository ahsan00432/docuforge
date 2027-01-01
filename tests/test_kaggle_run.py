"""tools/kaggle_run.py: settings check, requirement filter, run.py command, secrets never printed."""
import importlib.util
import io
import json
import os
import re
import sys
from contextlib import redirect_stdout
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("kaggle_run", ROOT / "tools" / "kaggle_run.py")
K = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(K)


def test_empty_prompt_is_refused():
    assert any("PROMPT is empty" in p for p in K.check_settings("  ", "en", "16:9", "360p"))


def test_settings_are_checked_against_the_allowed_values():
    assert K.check_settings("idea", "en", "16:9", "360p") == []
    probs = K.check_settings("idea", "fr", "4:3", "720p")
    assert len(probs) == 3


def test_torch_is_dropped_from_the_requirements_when_kaggle_torch_is_reused(tmp_path):
    req = tmp_path / "requirements.txt"
    req.write_text("numpy==1.26.4\ntorch==2.4.0\ntorchvision>=0.19\nPillow==10.4.0\ntorchaudio\n")
    kept = K.requirements_without_torch(req)
    assert kept == ["numpy==1.26.4", "Pillow==10.4.0"]


def test_run_pipeline_calls_run_py_in_the_venv_with_cli_flags(tmp_path, monkeypatch):
    calls = []

    class R:
        returncode = 0

    monkeypatch.setattr(K, "OUT_DIR", tmp_path / "out")
    monkeypatch.setattr(K.subprocess, "run", lambda cmd, **kw: calls.append(cmd) or R())
    rc = K.run_pipeline("/kaggle/temp/.venv/bin/python", Path("/repo"), "two\nlines", "hi", "9:16", Path("/o"))
    assert rc == 0
    cmd = calls[0]
    assert cmd[0] == "/kaggle/temp/.venv/bin/python" and cmd[1] == "/repo/run.py"
    assert cmd[2:] == ["run", "--prompt-file", str(tmp_path / "out" / "prompt.txt"),
                       "--language", "hi", "--aspect", "9:16", "--out", "/o"]
    assert (tmp_path / "out" / "prompt.txt").read_text(encoding="utf-8") == "two\nlines"


def test_secrets_are_read_from_env_without_printing(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_SECRETVALUE999")
    buf = io.StringIO()
    with redirect_stdout(buf):
        found = K.load_secrets()
    assert found == ["HF_TOKEN"]
    assert "SECRETVALUE" not in buf.getvalue()


def test_no_print_in_the_script_shows_a_secret():
    src = (ROOT / "tools" / "kaggle_run.py").read_text()
    for line in src.splitlines():
        if "print(" in line or "log(" in line:
            assert "HF_TOKEN" not in line.split("#")[0] or "secrets found" in line, line


def test_the_script_never_puts_a_token_in_a_url_or_file():
    src = (ROOT / "tools" / "kaggle_run.py").read_text()
    assert "@github.com" not in src and "x-access-token" not in src
    assert not re.search(r"github_pat_|hf_[A-Za-z0-9]{20,}", src)


# ---------- cross-session .venv reuse ----------
def _fake_repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "requirements.txt").write_text("numpy==2.3.5\nPyYAML==6.0.4\n", encoding="utf-8")
    return repo


def _valid_venv(tmp_path, repo):
    """A venv whose python is the running interpreter (no pip install needed for the test)."""
    venv = tmp_path / "temp" / ".venv"
    (venv / "bin").mkdir(parents=True)
    py = venv / "bin" / "python"
    py.write_text(f"#!/bin/sh\nexec {sys.executable} \"$@\"\n", encoding="utf-8")
    py.chmod(0o755)
    K.write_env_state(venv, repo, str(py))
    return venv


def test_venv_fingerprint_tracks_requirements_and_python_version(tmp_path):
    repo = _fake_repo(tmp_path)
    a = K.env_fingerprint(repo, "3.11.2")
    b = K.env_fingerprint(repo, "3.12.0")
    (repo / "requirements.txt").write_text("numpy==2.4.0\nPyYAML==6.0.4\n", encoding="utf-8")
    c = K.env_fingerprint(repo, "3.11.2")
    assert len({a, b, c}) == 3


def test_venv_is_reused_only_when_python_imports_and_state_match(tmp_path, monkeypatch):
    monkeypatch.setattr(K, "KEY_IMPORTS", ("numpy", "PIL", "yaml"))
    repo = _fake_repo(tmp_path)
    venv = _valid_venv(tmp_path, repo)
    ok, reason = K.venv_usable(venv, repo)
    assert ok, reason
    assert "imports" in reason or "verified" in reason

    # Changed requirements.txt invalidates the saved hash.
    (repo / "requirements.txt").write_text("numpy==2.4.0\n", encoding="utf-8")
    ok, reason = K.venv_usable(venv, repo)
    assert not ok and ("requirements" in reason or "changed" in reason)

    (repo / "requirements.txt").write_text("numpy==2.3.5\nPyYAML==6.0.4\n", encoding="utf-8")
    monkeypatch.setattr(K, "imports_work", lambda *a, **kw: False)
    ok, reason = K.venv_usable(venv, repo)
    assert not ok and "import" in reason


def test_venv_is_rejected_when_python_does_not_run_or_state_is_corrupt(tmp_path):
    repo = _fake_repo(tmp_path)
    venv = _valid_venv(tmp_path, repo)
    state = venv / K.ENV_STATE_NAME
    state.write_text("{not json", encoding="utf-8")
    ok, reason = K.venv_usable(venv, repo)
    assert not ok and "state" in reason

    K.write_env_state(venv, repo, str(venv / "bin" / "python"))
    (venv / "bin" / "python").unlink()
    (venv / "bin" / "python").write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    ok, reason = K.venv_usable(venv, repo)
    assert not ok and ("version" in reason or "run" in reason)


def test_prepare_venv_skips_pip_install_on_reuse_and_rebuilds_on_failure(tmp_path, monkeypatch):
    repo = _fake_repo(tmp_path)
    venv = _valid_venv(tmp_path, repo)
    calls = []
    monkeypatch.setattr(K, "KEY_IMPORTS", ("numpy", "PIL", "yaml"))
    monkeypatch.setattr(K, "install_requirements", lambda *a, **kw: calls.append("install"))
    monkeypatch.setattr(K, "make_venv", lambda *a: calls.append("make"))
    monkeypatch.setattr(K, "rebuild_venv", lambda *a: calls.append("rebuild"))

    py, status, reason = K.prepare_venv(repo, venv, log=lambda m: calls.append("log:" + m))
    assert status == "reused"
    assert calls == ["log:" + reason] or all(c.startswith("log:") for c in calls)
    assert "install" not in calls and "make" not in calls and "rebuild" not in calls
    assert K.python_version(py) == K.python_version(sys.executable)

    (repo / "requirements.txt").write_text("numpy==9.9.9\n", encoding="utf-8")
    calls.clear()
    py, status, reason = K.prepare_venv(repo, venv, log=lambda m: calls.append("log:" + m))
    assert status == "rebuilt"
    assert calls.index("rebuild") < calls.index("make") < calls.index("install")
    assert (venv / K.ENV_STATE_NAME).exists()
    assert json.loads((venv / K.ENV_STATE_NAME).read_text())["fingerprint"] == K.env_fingerprint(repo, K.python_version(py))


def test_rebuilding_venv_never_touches_the_output_folder(tmp_path, monkeypatch):
    out = tmp_path / "working" / "out"
    out.mkdir(parents=True)
    (out / "project_manifest.json").write_text('{"steps": {}}', encoding="utf-8")
    temp = tmp_path / "temp"
    venv = temp / ".venv"
    venv.mkdir(parents=True)
    (venv / "broken").write_text("x", encoding="utf-8")
    monkeypatch.setattr(K, "KAGGLE_TEMP", temp)
    K.rebuild_venv(venv)
    assert not venv.exists()
    assert (out / "project_manifest.json").read_text() == '{"steps": {}}'


def test_model_resume_uses_temp_models_and_logs_reused_restored_rebuilt(tmp_path, monkeypatch):
    monkeypatch.setattr(K, "MODELS_DIR", tmp_path / "temp" / "models")
    assert K.OUT_DIR not in K.MODELS_DIR.parents
    seen = {}
    class FakeFetch:
        @staticmethod
        def resume_models(**kw):
            seen.update(kw)
            return {"reused": ["kokoro/config.json"], "resumed": ["kokoro/kokoro-v1_0.pth"],
                    "downloaded": [], "redownloaded": []}
    monkeypatch.setitem(sys.modules, "pipeline.model_fetch", FakeFetch)
    monkeypatch.setitem(sys.modules, "pipeline", type(sys)("pipeline"))
    logs = []
    summary = K.resume_model_downloads(log=logs.append)
    assert summary["resumed"] == ["kokoro/kokoro-v1_0.pth"]
    assert seen["models_dir"] == tmp_path / "temp" / "models"
    joined = " ".join(logs)
    assert "reused" in joined and "resumed" in joined
