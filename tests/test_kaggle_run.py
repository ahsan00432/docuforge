"""tools/kaggle_run.py: settings check, requirement filter, run.py command, secrets never printed."""
import importlib.util
import io
import json
import os
import re
import sys
from types import SimpleNamespace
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


@pytest.fixture(autouse=True)
def _venv_target_is_the_running_python(monkeypatch):
    """Tests build venvs from the running interpreter, so the target is its major.minor (3.12 on Kaggle)."""
    monkeypatch.setattr(K, "PY_TARGET", ".".join(sys.version.split()[0].split(".")[:2]))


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
    monkeypatch.setattr(K, "install_spacy_model", lambda *a, **kw: calls.append("spacy"))
    monkeypatch.setattr(K, "make_venv", lambda *a: calls.append("make"))
    monkeypatch.setattr(K, "rebuild_venv", lambda *a: calls.append("rebuild"))

    py, status, reason = K.prepare_venv(repo, venv, log=lambda m: calls.append("log:" + m))
    assert status == "reused"
    assert calls == ["log:" + reason] or all(c.startswith("log:") for c in calls)
    assert "install" not in calls and "make" not in calls and "rebuild" not in calls and "spacy" not in calls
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


# ---------- Phase 1, item 1: this branch, MODE, empty PROMPT in dry-run ----------
def test_the_cell_clones_this_branch_and_defaults_to_dry_run():
    assert K.BRANCH == "arena/fd353ad5-docuforge"
    assert K.MODE == "dry-run"
    assert K.MODES == ("dry-run", "run", "gpu-check")     # gpu-check added in Phase 2 (fix 1)


def test_empty_prompt_is_allowed_in_dry_run_and_refused_in_run():
    assert K.check_settings("", "en", "16:9", "360p", mode="dry-run") == []
    probs = K.check_settings("", "en", "16:9", "360p", mode="run")
    assert any("PROMPT is empty" in p for p in probs)


def test_unknown_mode_is_refused():
    probs = K.check_settings("idea", "en", "16:9", "360p", mode="fast")
    assert any("MODE" in p for p in probs)


def test_dry_run_mode_calls_the_dry_run_command(tmp_path, monkeypatch):
    calls = []

    class R:
        returncode = 0

    monkeypatch.setattr(K, "OUT_DIR", tmp_path / "out")
    monkeypatch.setattr(K.subprocess, "run", lambda cmd, **kw: calls.append(cmd) or R())
    K.run_pipeline("/venv/bin/python", Path("/repo"), "", "en", "16:9", Path("/o"), command="dry-run")
    assert calls[0][2] == "dry-run"
    assert "--prompt-file" in calls[0]


def _git(cwd, *args):
    import subprocess
    subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", *args], cwd=cwd, check=True,
                   capture_output=True)


def test_ensure_repo_fetches_a_non_main_branch_and_updates_it(tmp_path):
    """A clone of main followed by a run for another branch used to fail: origin/<branch> did not exist."""
    src = tmp_path / "src"
    src.mkdir()
    _git(src, "init", "-q", "-b", "main")
    (src / "a.txt").write_text("main", encoding="utf-8")
    _git(src, "add", ".")
    _git(src, "commit", "-q", "-m", "main")
    _git(src, "checkout", "-q", "-b", "arena/x")
    (src / "a.txt").write_text("branch 1", encoding="utf-8")
    _git(src, "commit", "-q", "-am", "branch 1")
    url = "file://" + str(src)
    dest = tmp_path / "repo"
    K.ensure_repo(url, "main", dest)                   # an earlier session cloned main...
    assert (dest / "a.txt").read_text(encoding="utf-8") == "main"
    K.ensure_repo(url, "arena/x", dest)                # ...then this session uses the branch
    assert (dest / "a.txt").read_text(encoding="utf-8") == "branch 1"
    (src / "a.txt").write_text("branch 2", encoding="utf-8")
    _git(src, "commit", "-q", "-am", "branch 2")
    K.ensure_repo(url, "arena/x", dest)                # the second run updates the same clone
    assert (dest / "a.txt").read_text(encoding="utf-8") == "branch 2"


def test_gpu_packages_are_pinned_in_their_own_file_and_not_in_the_cpu_requirements():
    gpu_req = (ROOT / "requirements-gpu.txt").read_text(encoding="utf-8")
    assert "kokoro==0.9.4" in gpu_req and "faster-whisper==1.1.1" in gpu_req
    assert "kokoro==" not in (ROOT / "requirements.txt").read_text(encoding="utf-8")


def test_install_also_installs_the_gpu_requirements(tmp_path, monkeypatch):
    """Rewritten for fix 1: both files go in one uv install into the venv (not two pip calls)."""
    repo = _fake_repo(tmp_path)
    (repo / "requirements-gpu.txt").write_text("kokoro==0.9.4\n", encoding="utf-8")
    calls = []
    monkeypatch.setattr(K, "uv_command", lambda: ["uv"])
    monkeypatch.setattr(K.subprocess, "run", lambda cmd, **kw: calls.append(cmd) or SimpleNamespace(returncode=0))
    K.install_requirements("py", repo)
    assert len(calls) == 1
    targets = [calls[0][i + 1] for i, x in enumerate(calls[0]) if x == "-r"]
    assert [t.split("/")[-1] for t in targets] == ["requirements.txt", "requirements-gpu.txt"]


def test_fingerprint_changes_when_the_gpu_requirements_change(tmp_path):
    repo = _fake_repo(tmp_path)
    a = K.env_fingerprint(repo, "3.11.2")
    (repo / "requirements-gpu.txt").write_text("kokoro==0.9.4\n", encoding="utf-8")
    b = K.env_fingerprint(repo, "3.11.2")
    (repo / "requirements-gpu.txt").write_text("kokoro==0.9.5\n", encoding="utf-8")
    c = K.env_fingerprint(repo, "3.11.2")
    assert len({a, b, c}) == 3


# ---- Phase 2 fix 1: Python 3.12 venv built by uv, torch pinned, NVIDIA libraries on LD_LIBRARY_PATH



def test_the_venv_is_built_by_uv_with_python_312(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(K, "uv_command", lambda: ["uv"])
    monkeypatch.setattr(K.subprocess, "run", lambda cmd, **kw: calls.append(cmd) or SimpleNamespace(returncode=0))
    K.make_venv(tmp_path / "temp" / ".venv")
    assert calls[0][:3] == ["uv", "venv", "--python"] and calls[0][3] == K.PY_TARGET


def test_the_kaggle_target_python_is_312():
    text = (ROOT / "tools" / "kaggle_run.py").read_text(encoding="utf-8")
    assert 'PY_TARGET = "3.12"' in text


def test_a_venv_on_another_python_is_refused_for_the_gpu_packages(tmp_path, monkeypatch):
    monkeypatch.setattr(K, "PY_TARGET", "3.13")          # this sandbox runs 3.11: refused, as a 3.13 venv would be
    repo = _fake_repo(tmp_path)
    venv = _valid_venv(tmp_path, repo)
    ok, reason = K.venv_usable(venv, repo)
    assert not ok and "3.13" in reason


def test_python_version_is_compared_by_major_and_minor_only(tmp_path, monkeypatch):
    monkeypatch.setattr(K, "PY_TARGET", ".".join(sys.version.split()[0].split(".")[:2]))
    repo = _fake_repo(tmp_path)
    venv = _valid_venv(tmp_path, repo)
    monkeypatch.setattr(K, "imports_work", lambda *a, **kw: True)
    ok, reason = K.venv_usable(venv, repo)
    assert ok, reason


def test_install_uses_uv_with_both_requirement_files_and_the_venv_python(tmp_path, monkeypatch):
    repo = _fake_repo(tmp_path)
    (repo / "requirements-gpu.txt").write_text("torch==2.8.0\nkokoro==0.9.4\n", encoding="utf-8")
    calls = []
    monkeypatch.setattr(K, "uv_command", lambda: ["uv"])
    monkeypatch.setattr(K.subprocess, "run", lambda cmd, **kw: calls.append(cmd) or SimpleNamespace(returncode=0))
    K.install_requirements("/v/bin/python", repo)
    installs = [c for c in calls if c[:3] == ["uv", "pip", "install"]]
    assert len(installs) == 1
    cmd = installs[0]
    assert cmd[cmd.index("--python") + 1] == "/v/bin/python"
    assert [cmd[i + 1].split("/")[-1] for i, x in enumerate(cmd) if x == "-r"] == ["requirements.txt",
                                                                              "requirements-gpu.txt"]


def test_gpu_requirements_pin_torch_2_8_0():
    assert "torch==2.8.0" in (ROOT / "requirements-gpu.txt").read_text(encoding="utf-8")


def test_nvidia_libraries_of_the_venv_are_first_on_ld_library_path(tmp_path, monkeypatch):
    venv = tmp_path / "temp" / ".venv"
    lib = venv / "lib" / "python3.12" / "site-packages" / "nvidia" / "cublas" / "lib"
    lib.mkdir(parents=True)
    monkeypatch.setenv("LD_LIBRARY_PATH", "/usr/local/lib")
    env = K.run_env(venv)
    parts = env["LD_LIBRARY_PATH"].split(":")
    assert parts[0] == str(lib) and "/usr/local/lib" in parts


def test_run_pipeline_gives_run_py_the_nvidia_libraries(tmp_path, monkeypatch):
    venv = tmp_path / "temp" / ".venv"
    lib = venv / "lib" / "python3.12" / "site-packages" / "nvidia" / "cudnn" / "lib"
    lib.mkdir(parents=True)
    seen = {}
    monkeypatch.setattr(K, "OUT_DIR", tmp_path / "out")
    monkeypatch.setattr(K.subprocess, "run", lambda cmd, **kw: seen.update(env=kw["env"]) or SimpleNamespace(returncode=0))
    K.run_pipeline(str(venv / "bin" / "python"), tmp_path, "", "en", "16:9", tmp_path / "out", command="dry-run")
    assert str(lib) in seen["env"]["LD_LIBRARY_PATH"].split(":")


def test_gpu_check_mode_runs_the_smoke_check_in_the_venv_and_needs_no_prompt(tmp_path, monkeypatch):
    assert K.check_settings("", "en", "16:9", "360p", "gpu-check") == []
    seen = []
    monkeypatch.setattr(K.subprocess, "run", lambda cmd, **kw: seen.append(cmd) or SimpleNamespace(returncode=0))
    K.run_gpu_check("/v/bin/python", tmp_path)
    assert seen[0][0] == "/v/bin/python" and seen[0][1].endswith("tools/gpu_smoke.py")


# --- fix (Kaggle setup): spaCy English model installed into the venv with uv; UV_SYSTEM_PYTHON removed ---

def test_spacy_model_is_pinned_to_the_3_8_0_wheel():
    assert K.SPACY_MODEL_WHEEL == ("https://github.com/explosion/spacy-models/releases/download/"
                                   "en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl")


def test_spacy_itself_is_pinned_in_requirements_to_a_3_8_release():
    text = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    assert "spacy==3.8.7" in text.splitlines()


def test_spacy_model_is_installed_into_the_venv_with_uv(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(K, "uv_command", lambda: ["uv"])
    monkeypatch.setattr(K.subprocess, "run", lambda cmd, **kw: calls.append((cmd, kw)) or SimpleNamespace(returncode=0))
    K.install_spacy_model("/venv/bin/python")
    cmd, kw = calls[0]
    assert cmd == ["uv", "pip", "install", "--python", "/venv/bin/python", K.SPACY_MODEL_WHEEL]
    assert "UV_SYSTEM_PYTHON" not in kw["env"]


def test_uv_calls_never_see_uv_system_python(monkeypatch):
    monkeypatch.setenv("UV_SYSTEM_PYTHON", "1")
    assert "UV_SYSTEM_PYTHON" not in K.uv_env()
    assert K.uv_env()["PATH"] == os.environ["PATH"]          # everything else is kept
    monkeypatch.setenv("LD_LIBRARY_PATH", "/x")
    assert "UV_SYSTEM_PYTHON" not in K.run_env(Path("/nonexistent"))


def test_the_venv_is_built_and_uv_installs_run_without_uv_system_python(tmp_path, monkeypatch):
    monkeypatch.setenv("UV_SYSTEM_PYTHON", "1")
    envs = []
    monkeypatch.setattr(K, "uv_command", lambda: ["uv"])
    monkeypatch.setattr(K.subprocess, "run", lambda cmd, **kw: envs.append(kw.get("env")) or SimpleNamespace(returncode=0))
    K.make_venv(tmp_path / "temp" / ".venv")
    assert envs and all(e is not None and "UV_SYSTEM_PYTHON" not in e for e in envs)


def test_prepare_venv_installs_the_spacy_model_after_the_requirements(tmp_path, monkeypatch):
    repo = _fake_repo(tmp_path)
    order = []
    venv = tmp_path / "temp" / ".venv"
    monkeypatch.setattr(K, "venv_usable", lambda v, r: (False, "test"))
    monkeypatch.setattr(K, "rebuild_venv", lambda v: order.append("rebuild"))
    monkeypatch.setattr(K, "make_venv", lambda v: order.append("make"))
    monkeypatch.setattr(K, "install_requirements", lambda py, r: order.append("requirements"))
    monkeypatch.setattr(K, "install_spacy_model", lambda py: order.append("spacy-model"))
    monkeypatch.setattr(K, "torch_report", lambda py: {"version": "test"})
    monkeypatch.setattr(K, "write_env_state", lambda v, r, py: order.append("state"))
    K.prepare_venv(repo, venv, log=lambda *_: None)
    assert order == ["rebuild", "make", "requirements", "spacy-model", "state"]


def test_a_reused_venv_must_have_spacy_and_its_model(tmp_path):
    assert "spacy" in K.KEY_IMPORTS and "en_core_web_sm" in K.KEY_IMPORTS


def test_the_saved_fingerprint_changes_when_the_spacy_model_changes(tmp_path, monkeypatch):
    repo = _fake_repo(tmp_path)
    before = K.env_fingerprint(repo, "3.12.3")
    monkeypatch.setattr(K, "SPACY_MODEL_WHEEL", K.SPACY_MODEL_WHEEL + "?v2")
    assert K.env_fingerprint(repo, "3.12.3") != before
