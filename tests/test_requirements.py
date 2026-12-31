"""Item 6: requirements.txt pins every package the code imports at top level, with an exact version."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQ = ROOT / "requirements.txt"

# import name -> distribution name
IMPORT_TO_DIST = {"numpy": "numpy", "PIL": "pillow", "scipy": "scipy", "soundfile": "soundfile",
                  "cv2": "opencv-python", "psutil": "psutil", "yaml": "pyyaml", "pytest": "pytest"}


def _pins():
    pins = {}
    for line in REQ.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        m = re.fullmatch(r"([A-Za-z0-9_.\-]+)==([A-Za-z0-9_.+\-]+)", line)
        assert m, f"not an exact pin: {line!r}"
        pins[m.group(1).lower().replace("_", "-")] = m.group(2)
    return pins


def _top_level_imports():
    names = set()
    files = list((ROOT / "pipeline").glob("*.py")) + [ROOT / "run.py"] + list((ROOT / "tests").glob("*.py"))
    for f in files:
        for m in re.finditer(r"^(?:import|from)\s+([A-Za-z_][A-Za-z0-9_]*)", f.read_text(encoding="utf-8"), re.M):
            names.add(m.group(1))
    stdlib = set(sys.stdlib_module_names) | {"pipeline", "run", "conftest"}
    return {n for n in names if n not in stdlib}


def test_requirements_file_exists_and_pins_exactly():
    assert REQ.exists(), "requirements.txt is missing"
    assert _pins(), "requirements.txt has no pins"


def test_every_third_party_import_is_pinned():
    pins = _pins()
    missing = []
    for name in sorted(_top_level_imports()):
        dist = IMPORT_TO_DIST.get(name)
        if dist is None:
            missing.append(f"{name} (no distribution mapping)")
        elif dist not in pins:
            missing.append(name)
    assert not missing, f"imported but not pinned: {missing}"


def test_pins_match_the_versions_the_tests_ran_with():
    import importlib.metadata as md
    pins = _pins()
    for dist, version in pins.items():
        try:
            installed = md.version(dist)
        except md.PackageNotFoundError:
            continue  # not installed here; the pin still applies on a fresh install
        assert installed == version, f"{dist}: pinned {version}, installed {installed}"
