"""Phase 1, item 4: --sample, --sources, --length and --gen-res on run.py and on the Kaggle cell.

Precedence is the same as the other settings: command line > the block at the top > config.yaml > default."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


import run as R  # noqa: E402
from pipeline import stages as S  # noqa: E402
from pipeline.state import Manifest  # noqa: E402

K = _load("kaggle_cli", "tools/kaggle_run.py")
NO_CLI = {"prompt": None, "prompt_file": None, "language": None}
EMPTY_BLOCK = {"PROMPT": "", "LANGUAGE": None, "SOURCES": [], "LENGTH_MINUTES": None, "GEN_RES": None,
               "SAMPLE": None}


def test_run_py_accepts_the_four_flags():
    ns = R.build_parser().parse_args(["dry-run", "--sample", "pump", "--sources", "a.txt", "https://x.org/b",
                                      "--length", "1.5", "--gen-res", "480p"])
    assert (ns.sample, ns.sources, ns.length, ns.gen_res) == ("pump", ["a.txt", "https://x.org/b"], 1.5, "480p")


def test_run_py_rejects_an_unknown_sample_or_gen_res():
    with pytest.raises(SystemExit):
        R.build_parser().parse_args(["dry-run", "--sample", "moon"])
    with pytest.raises(SystemExit):
        R.build_parser().parse_args(["dry-run", "--gen-res", "720p"])


def test_command_line_beats_the_block_and_config_for_the_four_settings(tmp_path):
    src = tmp_path / "a.txt"
    src.write_text("x", encoding="utf-8")
    cli = {"sources": [str(src)], "length": 2.0, "gen_res": "480p", "sample": "pump"}
    block = {"SOURCES": ["other.txt"], "LENGTH_MINUTES": 5, "GEN_RES": "360p", "SAMPLE": "lighthouse"}
    s = R.resolve_settings({**NO_CLI, **cli}, block, {"sources": [], "length_minutes": 9, "gen_res": "360p"})
    assert s["sources"] == [str(src)] and s["length_minutes"] == 2.0
    assert s["gen_res"] == "480p" and s["sample"] == "pump"
    assert s["origin"]["gen_res"] == "command line" and s["origin"]["sources"] == "command line"


def test_gen_res_falls_back_block_then_config_then_default():
    s = R.resolve_settings(NO_CLI, {**EMPTY_BLOCK}, {})
    assert s["gen_res"] == "360p" and s["origin"]["gen_res"] == "default"
    s = R.resolve_settings(NO_CLI, {**EMPTY_BLOCK, "GEN_RES": "480p"}, {"gen_res": "360p"})
    assert s["gen_res"] == "480p" and s["origin"]["gen_res"] == "run.py block"
    s = R.resolve_settings(NO_CLI, EMPTY_BLOCK, {"gen_res": "480p"})
    assert s["gen_res"] == "480p" and s["origin"]["gen_res"] == "config.yaml"


def test_check_settings_refuses_a_bad_gen_res_sample_or_length():
    base = {"prompt": "x", "language": "en", "aspect": "16:9", "sources": [], "length_minutes": None,
            "gen_res": "360p", "sample": None, "origin": {}}
    assert R.check_settings(base) == []
    assert any("gen_res" in p for p in R.check_settings({**base, "gen_res": "720p"}))
    assert any("sample" in p for p in R.check_settings({**base, "sample": "moon"}))
    assert any("length" in p for p in R.check_settings({**base, "length_minutes": 0}))


def test_each_sample_has_its_own_fixture_folder():
    assert R.fixtures_for_sample("pump") == ROOT / "fixtures" / "pump"
    assert R.fixtures_for_sample("lighthouse") == ROOT / "fixtures"
    assert R.fixtures_for_sample(None) == ROOT / "fixtures"
    assert (R.fixtures_for_sample("pump") / "sample_claims.json").exists()
    with pytest.raises(ValueError):
        R.fixtures_for_sample("moon")


def test_pump_sample_placeholder_facts_are_flagged_not_silent(tmp_path):
    b = tmp_path / "project_bundle"
    (b / "docs").mkdir(parents=True)
    ctx = S.Ctx(bundle=b, temp=tmp_path / "temp", cfg={}, manifest=Manifest(b),
                fixtures=R.fixtures_for_sample("pump"), dry_run=True, auto_approve=True,
                log=lambda *_: None, settings={"sources": []})
    S.s01_research(ctx)
    claims = json.loads((b / "docs" / "claims.json").read_text(encoding="utf-8"))["claims"]
    assert claims and all(c["source"].startswith("DRY-RUN PLACEHOLDER") for c in claims)
    assert any(stage == "research" and "placeholder" in msg for stage, msg in ctx.flags)


def test_kaggle_cell_parses_the_flags_and_builds_the_run_flags():
    cli = K.parse_cli(["--sample", "pump", "--sources", "a.txt", "b.pdf", "--length", "1.5", "--gen-res", "480p"])
    assert cli == {"sample": "pump", "sources": ["a.txt", "b.pdf"], "length": 1.5, "gen_res": "480p"}
    assert K.parse_cli([]) == {"sample": None, "sources": None, "length": None, "gen_res": None}
    assert K.run_flags("pump", ["a.txt"], 1.5, "480p") == \
        ["--sample", "pump", "--sources", "a.txt", "--length", "1.5", "--gen-res", "480p"]
    assert K.run_flags("", [], None, "360p") == ["--gen-res", "360p"]


def test_kaggle_cell_refuses_a_bad_sample_or_length_before_running():
    assert any("SAMPLE" in p for p in K.check_settings("", "en", "16:9", "360p", mode="dry-run", sample="moon"))
    assert any("LENGTH" in p for p in K.check_settings("", "en", "16:9", "360p", mode="dry-run", length=-2))
    assert K.check_settings("", "en", "16:9", "360p", mode="dry-run", sample="pump", length=1.5) == []


def test_kaggle_main_forwards_the_command_line_overrides_to_run_py(monkeypatch):
    captured = {}
    monkeypatch.setattr(K, "load_secrets", lambda: [])
    monkeypatch.setattr(K, "ensure_repo", lambda *a: "abc123")
    monkeypatch.setattr(K, "prepare_venv", lambda *a, **kw: ("py", "reused", "ok"))
    monkeypatch.setattr(K, "torch_report", lambda py: {"cuda": False})
    monkeypatch.setattr(K, "run_pipeline", lambda *a, **kw: captured.update(kw) or 0)
    assert K.main(["--sample", "pump", "--gen-res", "480p"]) == 0
    assert captured["extra_args"] == ["--sample", "pump", "--gen-res", "480p"]
