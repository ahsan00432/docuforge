"""DocuForge on Kaggle: one cell. Clones or updates the repo, builds /kaggle/temp/.venv, checks the GPU, installs the
requirements into that venv and runs run.py in it.

Paste this whole file into one Kaggle notebook cell (or run it as a script). Edit the settings at the top only.
Secrets: HF_TOKEN is read from Kaggle Secrets (or the environment). It is never printed and never written to a file.
"""

# ---------------- settings: edit here ----------------
MODE = "dry-run"               # dry-run: CPU stub run, PROMPT may be empty | run: real run, PROMPT required | gpu-check: Kaggle GPU check (Kokoro + Whisper)
PROMPT = """"""                 # the documentary idea; an empty PROMPT is allowed only in dry-run
LANGUAGE = "en"                # en | hi | ur
ASPECT = "16:9"                # 16:9 | 9:16 | 1:1
GEN_RES = "360p"               # 360p | 480p  (generated footage; recorded in the run log)
REPO_URL = "https://github.com/ahsan00432/docuforge.git"
BRANCH = "arena/fd353ad5-docuforge"   # the branch this work lives on (not main)
RESTORE_FROM = ""              # optional: path to an attached previous output (its out/ folder); searched first
SAMPLE = ""                    # dry-run fixture set: "" | "pump" | "lighthouse" (placeholder facts, no sources)
SOURCES = []                   # files or URLs the facts come from (paths inside the session)
LENGTH_MINUTES = None          # length in minutes; None = config.yaml
# -----------------------------------------------------

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

KAGGLE_TEMP = Path("/kaggle/temp")
REPO_DIR = Path("/kaggle/working/docuforge")
VENV_DIR = KAGGLE_TEMP / ".venv"
MODELS_DIR = KAGGLE_TEMP / "models"
OUT_DIR = Path("/kaggle/working/out")
MODES = ("dry-run", "run", "gpu-check")
PY_TARGET = "3.12"             # kokoro 0.9.4 needs Python < 3.13; the venv is built by uv on this version
SAMPLES = ("pump", "lighthouse")
VALID_RES = ("360p", "480p")
VALID_LANG = ("en", "hi", "ur")
VALID_ASPECT = ("16:9", "9:16", "1:1")
SECRET_NAMES = ("HF_TOKEN",)
ENV_STATE_NAME = ".docuforge_env.json"
KEY_IMPORTS = ("numpy", "PIL", "scipy", "soundfile", "cv2", "yaml", "psutil", "pytest", "static_ffmpeg",
               "spacy", "en_core_web_sm")
# spaCy's English model, pinned; installed into the venv with uv (the venv has no pip)
SPACY_MODEL_WHEEL = ("https://github.com/explosion/spacy-models/releases/download/"
                     "en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl")


def log(msg: str) -> None:
    print(f"[docuforge] {msg}", flush=True)


def check_settings(prompt: str, language: str, aspect: str, gen_res: str, mode: str = "run",
                   sample: str = "", length=None) -> list:
    problems = []
    if sample not in ("", *SAMPLES):
        problems.append(f"SAMPLE must be empty or one of {SAMPLES}, not {sample!r}")
    if length is not None and (isinstance(length, bool) or not isinstance(length, (int, float)) or length <= 0):
        problems.append(f"LENGTH_MINUTES must be a positive number of minutes, not {length!r}")
    if mode not in MODES:
        problems.append(f"MODE must be one of {MODES}, not {mode!r}")
    if not prompt.strip() and mode == "run":
        problems.append("PROMPT is empty: write the documentary idea at the top of this cell "
                        "(an empty PROMPT is allowed only in dry-run)")
    if language not in VALID_LANG:
        problems.append(f"LANGUAGE must be one of {VALID_LANG}, not {language!r}")
    if aspect not in VALID_ASPECT:
        problems.append(f"ASPECT must be one of {VALID_ASPECT}, not {aspect!r}")
    if gen_res not in VALID_RES:
        problems.append(f"GEN_RES must be one of {VALID_RES}, not {gen_res!r}")
    return problems


def load_secrets() -> list:
    """Copy Kaggle Secrets into the environment. Returns the names that were found (never the values)."""
    found = []
    try:
        from kaggle_secrets import UserSecretsClient     # only exists inside Kaggle
    except Exception:
        return [n for n in SECRET_NAMES if os.environ.get(n)]
    client = UserSecretsClient()
    for name in SECRET_NAMES:
        try:
            value = client.get_secret(name)
        except Exception:
            value = None
        if value:
            os.environ[name] = value
            found.append(name)
    return found


def ensure_repo(url: str, branch: str, dest: Path) -> str:
    """Clone on the first run; on later runs fetch and reset to the latest branch. Returns the commit."""
    if (dest / ".git").exists():
        # An explicit refspec: a clone made for another branch has no origin/<branch> ref yet.
        subprocess.run(["git", "-C", str(dest), "fetch", "--depth", "1", "origin",
                        f"+refs/heads/{branch}:refs/remotes/origin/{branch}"], check=True)
        subprocess.run(["git", "-C", str(dest), "checkout", "-q", "-B", branch, f"origin/{branch}"], check=True)
        subprocess.run(["git", "-C", str(dest), "reset", "--hard", f"origin/{branch}"], check=True)
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", "--branch", branch, url, str(dest)], check=True)
    return subprocess.run(["git", "-C", str(dest), "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True, check=True).stdout.strip()


def uv_env() -> dict:
    """The environment for uv calls: everything except UV_SYSTEM_PYTHON (it would point uv at the host Python)."""
    return {k: v for k, v in os.environ.items() if k != "UV_SYSTEM_PYTHON"}


def uv_command() -> list:
    """The uv tool (installs Python 3.12 venvs and pip packages quickly). Installed with pip if missing."""
    found = shutil.which("uv")
    if found:
        return [found]
    log("uv not found: installing it with pip")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
    return [sys.executable, "-m", "uv"]


def make_venv(venv: Path) -> None:
    """A fresh venv on Python PY_TARGET (3.12), built by uv. Nothing from the host Python is reused."""
    if (venv / "bin" / "python").exists():
        return
    venv.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([*uv_command(), "venv", "--python", PY_TARGET, str(venv)], check=True, env=uv_env())


def short_version(version: str) -> str:
    """'3.12.3' -> '3.12': the venv is compared by major and minor version only."""
    return ".".join(str(version).split(".")[:2])


def gpu_library_dirs(venv) -> list:
    """The NVIDIA library folders that the venv's torch wheels install (nvidia/*/lib)."""
    return [str(d) for d in sorted(Path(venv).glob("lib/python*/site-packages/nvidia/*/lib")) if d.is_dir()]


def run_env(venv) -> dict:
    """The environment for a venv's Python: its NVIDIA libraries first on LD_LIBRARY_PATH."""
    env = uv_env()
    old = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = ":".join(gpu_library_dirs(venv) + ([old] if old else []))
    return env


def venv_python(venv: Path) -> str:
    return str(venv / "bin" / "python")


def env_fingerprint(repo: Path, py_version: str) -> str:
    """Hash of the pinned requirements and the Python version (major.minor); stored in the venv after a good install."""
    req = (Path(repo) / "requirements.txt").read_bytes()
    gpu = Path(repo) / "requirements-gpu.txt"
    if gpu.exists():
        req += b"\n--requirements-gpu--\n" + gpu.read_bytes()
    req += b"\n--spacy-model--\n" + SPACY_MODEL_WHEEL.encode("utf-8")
    return hashlib.sha256(short_version(py_version).encode("utf-8") + b"\0" + req).hexdigest()


def python_version(py: str) -> str | None:
    try:
        out = subprocess.run([py, "-c", "import sys; print(sys.version.split()[0])"],
                             capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    version = out.stdout.strip()
    return version if out.returncode == 0 and version else None


def imports_work(py: str, names=None) -> bool:
    """One short interpreter call to check that the venv's key packages actually import."""
    names = KEY_IMPORTS if names is None else names
    code = "import " + ", ".join(names)
    try:
        out = subprocess.run([py, "-c", code], capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return False
    return out.returncode == 0


def write_env_state(venv: Path, repo: Path, py: str) -> dict:
    version = python_version(py)
    state = {"fingerprint": env_fingerprint(repo, version), "python_version": version,
             "imports": list(KEY_IMPORTS)}
    venv = Path(venv)
    venv.mkdir(parents=True, exist_ok=True)
    tmp = venv / (ENV_STATE_NAME + ".tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, venv / ENV_STATE_NAME)
    return state


def venv_usable(venv: Path, repo: Path, base_version: str = None, imports=None):
    """(usable, reason): python runs, key imports work, saved requirements+Python hash matches."""
    imports = KEY_IMPORTS if imports is None else imports
    venv = Path(venv)
    py = venv_python(venv)
    if not Path(py).exists():
        return False, "venv python is missing"
    version = python_version(py)
    if not version:
        return False, "venv python does not run"
    expected = base_version or PY_TARGET
    if short_version(version) != short_version(expected):
        return False, f"python version {version} != {expected}"
    state_file = venv / ENV_STATE_NAME
    if not state_file.exists():
        return False, "no saved environment state"
    try:
        state = json.loads(state_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return False, "corrupt environment state"
    if state.get("fingerprint") != env_fingerprint(repo, expected):
        return False, "saved requirements.txt + Python hash does not match"
    if not imports_work(py, imports):
        return False, "key imports fail"
    return True, f"python {version}, requirements hash and {len(imports)} key imports verified"


def rebuild_venv(venv: Path) -> None:
    """Clear a broken venv under KAGGLE_TEMP only. Never touches the output folder."""
    venv = Path(venv).resolve()
    temp = Path(KAGGLE_TEMP).resolve()
    if temp not in venv.parents or venv == temp:
        raise ValueError(f"refusing to clear {venv}: not inside {temp}")
    if venv.exists():
        shutil.rmtree(venv)


def prepare_venv(repo: Path, venv: Path, log=log):
    """Reuse a verified .venv and skip pip install; otherwise rebuild it from scratch.

    Returns (venv_python, "reused" | "rebuilt", reason).
    """
    ok, reason = venv_usable(venv, repo)
    if ok:
        log("reused .venv (" + reason + "); skipping pip install")
        return venv_python(venv), "reused", reason
    log("rebuilding .venv (" + reason + ")")
    rebuild_venv(venv)
    make_venv(venv)
    py = venv_python(venv)
    install_requirements(py, repo)
    install_spacy_model(py)
    log(f"torch: {torch_report(py)}")
    write_env_state(venv, repo, py)
    log("rebuilt .venv and installed requirements")
    return py, "rebuilt", reason


def torch_report(py: str) -> dict:
    code = ("import json\n"
            "try:\n"
            "    import torch\n"
            "    print(json.dumps({'version': torch.__version__, 'cuda': torch.cuda.is_available(),\n"
            "                      'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,\n"
            "                      'vram_gb': round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)\n"
            "                      if torch.cuda.is_available() else None}))\n"
            "except Exception as e:\n"
            "    print(json.dumps({'error': repr(e)[:200]}))\n")
    out = subprocess.run([py, "-c", code], capture_output=True, text=True)
    import json
    try:
        return json.loads(out.stdout.strip().splitlines()[-1])
    except Exception:
        return {"error": (out.stderr or out.stdout)[-200:]}


def requirements_without_torch(req_file: Path) -> list:
    keep = []
    for line in req_file.read_text().splitlines():
        name = line.strip().split("==")[0].split(">=")[0].split("[")[0].lower()
        if name in ("torch", "torchvision", "torchaudio"):
            continue
        keep.append(line)
    return keep


def install_requirements(py: str, repo: Path) -> None:
    """One uv install into the venv: requirements.txt and, when present, requirements-gpu.txt (pins torch)."""
    files = [Path(repo) / "requirements.txt"]
    gpu = Path(repo) / "requirements-gpu.txt"
    if gpu.exists():
        files.append(gpu)
    log("installing " + ", ".join(f.name for f in files) + " with uv into the venv")
    cmd = [*uv_command(), "pip", "install", "--python", py]
    for f in files:
        cmd += ["-r", str(f)]
    subprocess.run(cmd, check=True, env=uv_env())


def install_spacy_model(py: str) -> None:
    """The pinned en_core_web_sm wheel into the venv (uv, no pip, no UV_SYSTEM_PYTHON)."""
    log("installing spaCy English model " + SPACY_MODEL_WHEEL.rsplit("/", 1)[-1] + " with uv into the venv")
    subprocess.run([*uv_command(), "pip", "install", "--python", py, SPACY_MODEL_WHEEL], check=True, env=uv_env())


def resume_model_downloads(models_dir: Path = None, log=log) -> dict:
    """Resume partial model downloads in /kaggle/temp/models; never put models in the output folder."""
    models_dir = Path(models_dir) if models_dir is not None else MODELS_DIR
    repo = str(REPO_DIR)
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from pipeline import model_fetch
    summary = model_fetch.resume_models(models_dir=models_dir, log=log)
    log(f"models reused: {len(summary['reused'])}, resumed: {len(summary['resumed'])}, "
        f"downloaded: {len(summary['downloaded'])}, re-downloaded (corrupt): {len(summary['redownloaded'])}")
    return summary


def parse_cli(argv) -> dict:
    """Command-line overrides for the settings block. Only the four settings the block names; None = not given."""
    ap = argparse.ArgumentParser(description="DocuForge Kaggle cell: optional overrides of the settings block.")
    ap.add_argument("--sample", choices=list(SAMPLES), default=None, help="pump | lighthouse (dry-run fixtures)")
    ap.add_argument("--sources", nargs="*", default=None, help="files or URLs the facts come from")
    ap.add_argument("--length", type=float, default=None, help="length in minutes")
    ap.add_argument("--gen-res", choices=list(VALID_RES), default=None, help="360p | 480p generated footage")
    return vars(ap.parse_args(list(argv)))


def run_flags(sample: str, sources, length, gen_res: str) -> list:
    """The run.py flags for the four settings, in the order run.py expects them."""
    flags = []
    if sample:
        flags += ["--sample", sample]
    if sources:
        flags += ["--sources", *[str(x) for x in sources]]
    if length is not None:
        flags += ["--length", str(length)]
    if gen_res:
        flags += ["--gen-res", gen_res]
    return flags


def run_pipeline(py: str, repo: Path, prompt: str, language: str, aspect: str, out: Path,
                 command: str = "run", extra_args=()) -> int:
    """Calls run.py with its CLI flags, in the venv. The prompt is passed by file, so multi-line text is safe."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prompt_file = OUT_DIR / "prompt.txt"
    prompt_file.write_text(prompt, encoding="utf-8")
    cmd = [py, str(repo / "run.py"), command, "--prompt-file", str(prompt_file),
           "--language", language, "--aspect", aspect, "--out", str(out), *extra_args]
    log(f"running: run.py {command} --language " + language + " --aspect " + aspect)
    env = run_env(Path(py).parents[1])              # the venv's NVIDIA libraries on LD_LIBRARY_PATH
    if RESTORE_FROM:
        env["RESTORE_FROM"] = RESTORE_FROM          # run.py searches this first, then /kaggle/input
    return subprocess.run(cmd, cwd=str(repo), env=env).returncode


def run_gpu_check(py: str, repo: Path) -> int:
    """Runs tools/gpu_smoke.py (Kokoro and Whisper on the GPU, one take) in the venv."""
    log("GPU check: tools/gpu_smoke.py (Kokoro, then Whisper, one take)")
    cmd = [py, str(Path(repo) / "tools" / "gpu_smoke.py")]
    return subprocess.run(cmd, cwd=str(repo), env=run_env(Path(py).parents[1])).returncode


def main(argv=None) -> int:
    """argv: command-line overrides (--sample, --sources, --length, --gen-res). A notebook cell passes none."""
    cli = parse_cli(argv or [])
    sample = cli["sample"] if cli["sample"] is not None else SAMPLE
    sources = cli["sources"] if cli["sources"] is not None else SOURCES
    length = cli["length"] if cli["length"] is not None else LENGTH_MINUTES
    gen_res = cli["gen_res"] if cli["gen_res"] is not None else GEN_RES
    problems = check_settings(PROMPT, LANGUAGE, ASPECT, gen_res, MODE, sample=sample, length=length)
    if problems:
        for p in problems:
            log("setting error: " + p)
        return 2
    found = load_secrets()
    log("secrets found: " + (", ".join(found) if found else "none") + " (values not shown)")
    commit = ensure_repo(REPO_URL, BRANCH, REPO_DIR)
    log(f"repo at {commit}")
    py, _status, _reason = prepare_venv(REPO_DIR, VENV_DIR, log=log)
    if MODE == "gpu-check":
        return run_gpu_check(py, REPO_DIR)
    report = torch_report(py)
    if not report.get("cuda"):
        log("no CUDA GPU visible to torch: this run cannot use the GPU models")
    else:
        log(f"GPU visible: {report['gpu']} ({report['vram_gb']} GB)")
    log(f"mode: {MODE}")
    rc = run_pipeline(py, REPO_DIR, PROMPT, LANGUAGE, ASPECT, OUT_DIR,
                      command="dry-run" if MODE == "dry-run" else "run",
                      extra_args=run_flags(sample, sources, length, gen_res))
    if rc == 4:
        log("stopped safely before the session limit. Nothing is half-written. Start a new session with this "
            "output attached (set RESTORE_FROM to its folder) and run the cell again to continue.")
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
