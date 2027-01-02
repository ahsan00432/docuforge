"""Section 1: PROMPT / LANGUAGE / SOURCES / LENGTH_MINUTES block in run.py and the precedence rules.

Precedence: command line > the block in run.py > config.yaml. Empty values do not override.
"""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import run  # noqa: E402
from pipeline import stages as S  # noqa: E402
from pipeline.state import Manifest  # noqa: E402

CFG = {"language": "en", "sources": ["cfg_source.pdf"], "length_minutes": 2.0}
EMPTY_BLOCK = {"PROMPT": "", "LANGUAGE": None, "SOURCES": [], "LENGTH_MINUTES": None}
NO_CLI = {"prompt": None, "prompt_file": None, "language": None}


def test_block_constants_exist_with_the_documented_names():
    for name in ("PROMPT", "LANGUAGE", "SOURCES", "LENGTH_MINUTES"):
        assert hasattr(run, name), name


def test_command_line_beats_block_and_config():
    cli = {"prompt": "from cli", "prompt_file": None, "language": "hi"}
    block = {"PROMPT": "from block", "LANGUAGE": "ur", "SOURCES": ["block.txt"], "LENGTH_MINUTES": 3}
    s = run.resolve_settings(cli, block, CFG)
    assert (s["prompt"], s["language"]) == ("from cli", "hi")
    assert s["sources"] == ["block.txt"] and s["length_minutes"] == 3


def test_block_beats_config_when_no_command_line():
    block = {"PROMPT": "from block", "LANGUAGE": "ur", "SOURCES": [], "LENGTH_MINUTES": None}
    s = run.resolve_settings(NO_CLI, block, CFG)
    assert (s["prompt"], s["language"]) == ("from block", "ur")


def test_empty_block_values_do_not_override_config():
    s = run.resolve_settings(NO_CLI, EMPTY_BLOCK, CFG)
    assert s["language"] == "en"
    assert s["sources"] == ["cfg_source.pdf"]
    assert s["length_minutes"] == 2.0


def test_provenance_is_recorded_for_each_value():
    s = run.resolve_settings({"prompt": None, "prompt_file": None, "language": "hi"}, EMPTY_BLOCK, CFG)
    assert s["origin"]["language"] == "command line"
    assert s["origin"]["sources"] == "config.yaml"
    assert s["origin"]["prompt"] == "default"


def test_prompt_file_is_read_and_may_be_multiline(tmp_path):
    f = tmp_path / "idea.txt"
    f.write_text("A lighthouse keeper.\nA quiet, honest tone.\n", encoding="utf-8")
    s = run.resolve_settings({"prompt": None, "prompt_file": str(f), "language": None}, EMPTY_BLOCK, CFG)
    assert s["prompt"] == "A lighthouse keeper.\nA quiet, honest tone."


def test_invalid_language_is_rejected_with_the_valid_values():
    s = run.resolve_settings({"prompt": None, "prompt_file": None, "language": "fr"}, EMPTY_BLOCK, CFG)
    errors = run.check_settings(s)
    assert any("language" in e and "en, hi, ur" in e for e in errors), errors


@pytest.mark.parametrize("bad", [0, -1, "abc"])
def test_length_must_be_a_positive_number(bad):
    block = {"PROMPT": "", "LANGUAGE": None, "SOURCES": [], "LENGTH_MINUTES": bad}
    errors = run.check_settings(run.resolve_settings(NO_CLI, block, CFG))
    assert any("length" in e for e in errors), errors


def test_missing_source_file_is_rejected_and_a_url_is_accepted(tmp_path):
    missing = run.resolve_settings(NO_CLI, {**EMPTY_BLOCK, "SOURCES": [str(tmp_path / "nope.pdf")]}, CFG)
    assert any("nope.pdf" in e for e in run.check_settings(missing))
    url = run.resolve_settings(NO_CLI, {**EMPTY_BLOCK, "SOURCES": ["https://example.org/report"]}, CFG)
    assert run.check_settings(url) == []


def test_prompt_note_says_what_a_real_run_does_with_the_prompt():
    s = run.resolve_settings(NO_CLI, {**EMPTY_BLOCK, "PROMPT": "A story"}, CFG)
    text = "\n".join(run.describe_settings(s))
    assert "a real run writes the script from PROMPT" in text     # changed in item 10: the LLM uses PROMPT
    assert "language: en" in text and "sources: 1" in text


def test_settings_are_printed_at_startup(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "run.py"), "export", "--out", str(tmp_path / "none"),
                        "--language", "hi", "--prompt", "A short test idea"],
                       capture_output=True, text=True, timeout=120)
    assert "language: hi (command line)" in r.stdout, r.stdout + r.stderr
    assert "prompt:" in r.stdout


def test_settings_are_recorded_in_the_manifest(tmp_path):
    m = Manifest(tmp_path)
    run.record_settings(m, run.resolve_settings({"prompt": "x", "prompt_file": None, "language": "ur"},
                                                EMPTY_BLOCK, CFG))
    m.save()
    again = Manifest(tmp_path)
    assert again.data["settings"]["language"] == "ur"
    assert again.data["settings"]["prompt_sha256"]


def _ctx(bundle, settings):
    import yaml
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    for d in ("docs", "media"):
        (bundle / d).mkdir(parents=True, exist_ok=True)
    return S.Ctx(bundle=bundle, temp=bundle.parent / "temp", cfg=cfg, manifest=Manifest(bundle),
                 fixtures=ROOT / "fixtures", dry_run=True, auto_approve=True, log=lambda *_: None,
                 settings=settings)


def _claims():
    import json
    data = json.loads((ROOT / "fixtures" / "sample_claims.json").read_text(encoding="utf-8"))
    return {c["id"]: c for c in data["claims"] if c.get("claim") and c.get("source")}


def test_prompt_change_changes_the_script_step_hash(tmp_path):
    a = _ctx(tmp_path / "a", {"prompt": "first idea", "language": "en", "sources": []})
    b = _ctx(tmp_path / "b", {"prompt": "second idea", "language": "en", "sources": []})
    S.s02_script(a, _claims())
    S.s02_script(b, _claims())
    assert a.manifest.steps["s02_script"]["hash"] != b.manifest.steps["s02_script"]["hash"]


def test_language_change_changes_the_script_step_hash(tmp_path):
    a = _ctx(tmp_path / "a", {"prompt": "", "language": "en", "sources": []})
    b = _ctx(tmp_path / "b", {"prompt": "", "language": "hi", "sources": []})
    S.s02_script(a, _claims())
    S.s02_script(b, _claims())
    assert a.manifest.steps["s02_script"]["hash"] != b.manifest.steps["s02_script"]["hash"]
