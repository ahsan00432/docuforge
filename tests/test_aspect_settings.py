"""Aspect ratio setting: ASPECT in the run.py block, --aspect on the command line, config.yaml as the fallback.

Aspect is recorded in the manifest and included in the hash of every step whose output depends on the frame size.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import run  # noqa: E402
from pipeline import aspect as A  # noqa: E402
from pipeline import stages as S  # noqa: E402
from pipeline.state import Manifest  # noqa: E402

CFG = {"language": "en", "sources": [], "length_minutes": 1.0, "aspect": "16:9"}
EMPTY_BLOCK = {"PROMPT": "", "LANGUAGE": None, "SOURCES": [], "LENGTH_MINUTES": None, "ASPECT": None}
NO_CLI = {"prompt": None, "prompt_file": None, "language": None, "aspect": None}


def test_frame_sizes_for_each_aspect():
    assert A.frame_size("16:9") == (1920, 1080)
    assert A.frame_size("9:16") == (1080, 1920)
    assert A.frame_size("1:1") == (1080, 1080)


def test_unknown_aspect_is_an_error_with_the_valid_values():
    with pytest.raises(ValueError) as e:
        A.frame_size("4:3")
    assert "16:9" in str(e.value) and "9:16" in str(e.value) and "1:1" in str(e.value)


def test_block_constant_exists():
    assert hasattr(run, "ASPECT")


def test_cli_flag_parses_and_unknown_value_is_rejected():
    args = run.build_parser().parse_args(["dry-run", "--aspect", "9:16"])
    assert args.aspect == "9:16"
    with pytest.raises(SystemExit):
        run.build_parser().parse_args(["dry-run", "--aspect", "4:3"])


def test_aspect_precedence_is_cli_then_block_then_config_then_default():
    s = run.resolve_settings({"prompt": None, "prompt_file": None, "language": None, "aspect": "9:16"},
                             {**EMPTY_BLOCK, "ASPECT": "1:1"}, CFG)
    assert s["aspect"] == "9:16" and s["origin"]["aspect"] == "command line"
    s = run.resolve_settings(NO_CLI, {**EMPTY_BLOCK, "ASPECT": "1:1"}, CFG)
    assert s["aspect"] == "1:1" and s["origin"]["aspect"] == "run.py block"
    s = run.resolve_settings(NO_CLI, EMPTY_BLOCK, CFG)
    assert s["aspect"] == "16:9" and s["origin"]["aspect"] == "config.yaml"
    s = run.resolve_settings(NO_CLI, EMPTY_BLOCK, {**CFG, "aspect": None})
    assert s["aspect"] == "16:9" and s["origin"]["aspect"] == "default"


def test_invalid_aspect_in_the_block_is_rejected_before_any_work():
    s = run.resolve_settings(NO_CLI, {**EMPTY_BLOCK, "ASPECT": "4:3"}, CFG)
    problems = run.check_settings(s)
    assert any("aspect" in p and "9:16" in p for p in problems), problems


def test_aspect_is_printed_and_recorded_in_the_manifest(tmp_path):
    s = run.resolve_settings({"prompt": None, "prompt_file": None, "language": None, "aspect": "9:16"},
                             EMPTY_BLOCK, CFG)
    assert any(line.strip().startswith("aspect: 9:16 (command line)") for line in run.describe_settings(s))
    m = Manifest(tmp_path)
    run.record_settings(m, s)
    assert m.data["settings"]["aspect"] == "9:16"


def _captured_inputs(monkeypatch):
    seen = {}

    def fake_run_step(manifest, key, inputs, out_path, produce, validate, min_bytes=1, code_version=None):
        seen[key] = inputs
        return out_path, "skipped"

    monkeypatch.setattr(S, "run_step", fake_run_step)
    return seen


def test_aspect_is_in_the_title_and_label_step_hashes(tmp_path, monkeypatch):
    seen = _captured_inputs(monkeypatch)
    cfg = {"min_bytes": {"png": 1}, "language": "en"}
    for aspect in ("16:9", "9:16"):
        ctx = S.Ctx(bundle=tmp_path / aspect, temp=tmp_path / "t", cfg=cfg, manifest=Manifest(tmp_path / aspect),
                    fixtures=ROOT / "fixtures", dry_run=True, auto_approve=True, log=lambda *_: None,
                    settings={"language": "en", "aspect": aspect})
        script = {"title": "T", "chapters": [{"id": "C1", "title": "One"}]}
        S.s07_graphics(ctx, script)
        seen[aspect] = (seen["s07_title:C1"], seen["s07_label"])
    assert seen["16:9"] != seen["9:16"]
    assert "9:16" in seen["9:16"][0] and "9:16" in seen["9:16"][1]


def test_aspect_is_in_the_preview_and_export_step_hashes(tmp_path):
    import yaml
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    ctx = S.Ctx(bundle=tmp_path, temp=tmp_path, cfg=cfg, manifest=Manifest(tmp_path),
                fixtures=ROOT / "fixtures", dry_run=True, auto_approve=True, log=lambda *_: None,
                settings={"aspect": "1:1", "language": "en"})
    (tmp_path / "media" / "audio").mkdir(parents=True)
    (tmp_path / "media" / "audio" / "mix_master.wav").write_bytes(b"x")
    (tmp_path / "media" / "video" / "selected").mkdir(parents=True)
    assert "1:1" in S.finish_inputs(ctx, [], 0)
    assert "1:1" in S.export_inputs(ctx, {"video": {}, "audio": {}})


def test_non_16_9_dry_run_is_refused_clearly_until_layout_exists(tmp_path, capsys):
    rc = run.main(["dry-run", "--aspect", "9:16", "--out", str(tmp_path / "o")])
    assert rc == 2
    assert "recorded" in capsys.readouterr().out
    assert not (tmp_path / "o").exists() or not any((tmp_path / "o").iterdir())
