"""Fix 1 (Kaggle: "No module named 'click'" at `import spacy`).

A clean venv built only from the requirements files must import spaCy. typer no longer pulls click in
(typer 0.35 does not require it), and spacy.cli needs click, so click is pinned in requirements.txt.
"""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _pins(path: Path) -> set:
    out = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line and not line.startswith("-"):
            out.add(line.replace(" ", ""))
    return out


def test_click_is_pinned_in_requirements_to_8_5_1():
    assert "click==8.5.1" in _pins(ROOT / "requirements.txt")


def test_spacy_is_pinned_and_click_is_pinned_with_it():
    pins = _pins(ROOT / "requirements.txt")
    assert "spacy==3.8.7" in pins and "click==8.5.1" in pins


def test_import_spacy_in_a_clean_venv_built_only_from_the_requirements_files(tmp_path):
    venv = tmp_path / "venv"
    subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True, timeout=300)
    py = venv / "bin" / "python"
    subprocess.run([str(py), "-m", "pip", "install", "-q", "--upgrade", "pip"], check=True, timeout=600)
    subprocess.run([str(py), "-m", "pip", "install", "-q", "-r", str(ROOT / "requirements.txt")],
                   check=True, timeout=2400)
    r = subprocess.run([str(py), "-c", "import spacy, click; print(spacy.__version__, click.__version__)"],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-800:]
    assert r.stdout.split() == ["3.8.7", "8.5.1"]
