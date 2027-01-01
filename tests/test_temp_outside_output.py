"""Temp files never go into the output folder on Kaggle: they go to /kaggle/temp (or DOCUFORGE_TEMP)."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run():
    spec = importlib.util.spec_from_file_location("run_mod2", ROOT / "run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_local_runs_keep_temp_inside_the_chosen_output_folder(tmp_path, monkeypatch):
    run = _run()
    monkeypatch.delenv("DOCUFORGE_TEMP", raising=False)
    default = tmp_path / "out" / "temp"
    assert run.temp_dir_for(tmp_path / "out", default) == default


def test_kaggle_output_sends_temp_to_kaggle_temp(monkeypatch):
    run = _run()
    monkeypatch.delenv("DOCUFORGE_TEMP", raising=False)
    got = run.temp_dir_for(Path("/kaggle/working"), Path("/kaggle/working/temp"))
    assert got == Path("/kaggle/temp/temp")


def test_env_override_sets_the_temp_root(tmp_path, monkeypatch):
    run = _run()
    monkeypatch.setenv("DOCUFORGE_TEMP", str(tmp_path / "scratch"))
    got = run.temp_dir_for(tmp_path / "out", tmp_path / "out" / "temp_hi")
    assert got == tmp_path / "scratch" / "temp_hi"
