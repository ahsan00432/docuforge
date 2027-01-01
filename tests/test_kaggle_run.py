"""tools/kaggle_run.py: settings check, requirement filter, run.py command, secrets never printed."""
import importlib.util
import io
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
