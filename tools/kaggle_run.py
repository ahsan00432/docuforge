"""DocuForge on Kaggle: one cell. Clones or updates the repo, builds /kaggle/temp/.venv, checks the GPU, installs the
requirements into that venv and runs run.py in it.

Paste this whole file into one Kaggle notebook cell (or run it as a script). Edit the settings at the top only.
Secrets: HF_TOKEN is read from Kaggle Secrets (or the environment). It is never printed and never written to a file.
"""

# ---------------- settings: edit here ----------------
PROMPT = """"""                 # the documentary idea; empty means the run cannot start
LANGUAGE = "en"                # en | hi | ur
ASPECT = "16:9"                # 16:9 | 9:16 | 1:1
GEN_RES = "360p"               # 360p | 480p  (generated footage; recorded in the run log)
REPO_URL = "https://github.com/ahsan00432/docuforge.git"
BRANCH = "main"
# -----------------------------------------------------

import os
import subprocess
import sys
from pathlib import Path

KAGGLE_TEMP = Path("/kaggle/temp")
REPO_DIR = Path("/kaggle/working/docuforge")
VENV_DIR = KAGGLE_TEMP / ".venv"
OUT_DIR = Path("/kaggle/working/out")
VALID_RES = ("360p", "480p")
VALID_LANG = ("en", "hi", "ur")
VALID_ASPECT = ("16:9", "9:16", "1:1")
SECRET_NAMES = ("HF_TOKEN",)


def log(msg: str) -> None:
    print(f"[docuforge] {msg}", flush=True)


def check_settings(prompt: str, language: str, aspect: str, gen_res: str) -> list:
    problems = []
    if not prompt.strip():
        problems.append("PROMPT is empty: write the documentary idea at the top of this cell")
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
        subprocess.run(["git", "-C", str(dest), "fetch", "--depth", "1", "origin", branch], check=True)
        subprocess.run(["git", "-C", str(dest), "reset", "--hard", f"origin/{branch}"], check=True)
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", "--branch", branch, url, str(dest)], check=True)
    return subprocess.run(["git", "-C", str(dest), "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True, check=True).stdout.strip()


def make_venv(venv: Path) -> None:
    """Python's venv with the system packages visible (so Kaggle's CUDA torch can be reused). virtualenv if venv fails."""
    if (venv / "bin" / "python").exists():
        return
    venv.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run([sys.executable, "-m", "venv", "--system-site-packages", str(venv)], check=True)
    except subprocess.CalledProcessError:
        log("venv failed; installing virtualenv and retrying")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "virtualenv"], check=True)
        subprocess.run([sys.executable, "-m", "virtualenv", "--system-site-packages", str(venv)], check=True)


def venv_python(venv: Path) -> str:
    return str(venv / "bin" / "python")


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


def install_requirements(py: str, repo: Path, reuse_torch: bool) -> None:
    req = repo / "requirements.txt"
    if reuse_torch:
        tmp = VENV_DIR / "requirements.no-torch.txt"
        tmp.write_text("\n".join(requirements_without_torch(req)) + "\n")
        target = tmp
        log("reusing the Kaggle torch; installing the other requirements")
    else:
        target = req
        log("installing torch with the requirements (no usable CUDA torch found)")
    subprocess.run([py, "-m", "pip", "install", "-q", "--upgrade", "pip"], check=True)
    subprocess.run([py, "-m", "pip", "install", "-q", "-r", str(target)], check=True)


def run_pipeline(py: str, repo: Path, prompt: str, language: str, aspect: str, out: Path) -> int:
    """Calls run.py with its CLI flags, in the venv. The prompt is passed by file, so multi-line text is safe."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prompt_file = OUT_DIR / "prompt.txt"
    prompt_file.write_text(prompt, encoding="utf-8")
    cmd = [py, str(repo / "run.py"), "run", "--prompt-file", str(prompt_file),
           "--language", language, "--aspect", aspect, "--out", str(out)]
    log("running: run.py run --language " + language + " --aspect " + aspect)
    return subprocess.run(cmd, cwd=str(repo)).returncode


def main() -> int:
    problems = check_settings(PROMPT, LANGUAGE, ASPECT, GEN_RES)
    if problems:
        for p in problems:
            log("setting error: " + p)
        return 2
    found = load_secrets()
    log("secrets found: " + (", ".join(found) if found else "none") + " (values not shown)")
    commit = ensure_repo(REPO_URL, BRANCH, REPO_DIR)
    log(f"repo at {commit}")
    make_venv(VENV_DIR)
    py = venv_python(VENV_DIR)
    report = torch_report(py)
    log(f"torch: {report}")
    reuse = bool(report.get("cuda")) and "error" not in report
    install_requirements(py, REPO_DIR, reuse_torch=reuse)
    if not report.get("cuda"):
        log("no CUDA GPU visible to torch: this run cannot use the GPU models")
    else:
        log(f"GPU visible: {report['gpu']} ({report['vram_gb']} GB)")
    return run_pipeline(py, REPO_DIR, PROMPT, LANGUAGE, ASPECT, OUT_DIR)


if __name__ == "__main__":
    sys.exit(main())
