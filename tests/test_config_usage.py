"""Item 2: shot and candidate settings come from config.yaml; every config key is used or removed."""
import re
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import stages as S, timing  # noqa: E402
from pipeline.errors import ValidationError  # noqa: E402
from pipeline.state import Manifest  # noqa: E402

CFG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))

CHAPTERS = [{"id": "C1", "title": "A"}]
LINES = [{"id": "L1", "chapter": "C1", "visual_idea": "x", "is_reconstruction": False}]


def test_shot_length_limit_comes_from_config():
    settings = timing.settings_from_config(dict(CFG, max_shot_sec=2.0))
    shots, _ = timing.build_plan(CHAPTERS, LINES, {"L1": 7.0}, **settings)
    line_shots = [s for s in shots if s["kind"] == "line"]
    assert len(line_shots) >= 4
    assert all(s["len_frames"] <= 2 * 24 for s in line_shots)


def test_silent_shot_length_comes_from_config():
    settings = timing.settings_from_config(dict(CFG, silent_shot_sec=1.5))
    shots, _ = timing.build_plan(CHAPTERS, LINES, {"L1": 3.0}, **settings)
    assert all(s["len_frames"] == 36 for s in shots if s["kind"] == "silent")


def test_handle_length_comes_from_config():
    settings = timing.settings_from_config(dict(CFG, handle_sec=1.0))
    shots, _ = timing.build_plan(CHAPTERS, LINES, {"L1": 3.0}, **settings)
    for s in shots:
        assert s["gen_frames"] >= s["len_frames"] + 24   # at least 1.0 s of handle, from config


def _fake_render(calls):
    def render(ffmpeg, img, out, n, variant, size=None):
        calls.append(variant)
        out.write_bytes(b"x" * 100)
    return render


def _all_fail(path, n):
    return {"path": path, "pass": False, "motion": 0.0, "sharp": 0.0, "reason": "forced failure"}


def _ctx(tmp_path, cfg):
    b = tmp_path / "project_bundle"
    (b / "media/keyframes").mkdir(parents=True)
    (b / "docs").mkdir(parents=True)
    return S.Ctx(bundle=b, temp=tmp_path / "temp", cfg=cfg, manifest=Manifest(b), fixtures=ROOT / "fixtures",
                 dry_run=True, auto_approve=True, log=lambda *_: None)


SHOT = {"id": "S001", "gen_frames": 49, "len_frames": 24, "seed": 1010}


@pytest.mark.parametrize("default,maximum,expected", [(2, 3, [1, 2, 3]), (1, 2, [1, 2]), (2, 2, [1, 2])])
def test_candidate_counts_come_from_config(tmp_path, monkeypatch, default, maximum, expected):
    calls = []
    monkeypatch.setattr(S, "render_candidate", _fake_render(calls))
    monkeypatch.setattr(S, "_gate_candidate", _all_fail)
    monkeypatch.setattr(S, "render_still", lambda ffmpeg, img, out, n, size=None: out.write_bytes(b"s" * 100))
    monkeypatch.setattr(S.qa, "validate_video", lambda *a, **k: True)
    ctx = _ctx(tmp_path, dict(CFG, candidates_default=default, candidates_max=maximum))
    S._generate_candidates(ctx, "ffmpeg", SHOT, tmp_path / "kf.png")
    assert calls == expected


def test_renderer_settings_that_differ_from_the_build_are_refused():
    S.check_renderer_settings(CFG)   # the shipped config is accepted
    with pytest.raises(ValidationError, match="delivery"):
        S.check_renderer_settings(dict(CFG, delivery=[1280, 720]))
    with pytest.raises(ValidationError, match="fps"):
        S.check_renderer_settings(dict(CFG, fps=25))


def test_chapter_count_must_match_config():
    script = {"chapters": [{"id": "C1"}, {"id": "C2"}]}
    S.check_chapters(script, dict(CFG, chapters=2))
    with pytest.raises(ValidationError, match="chapters"):
        S.check_chapters(script, dict(CFG, chapters=3))


# Keys that are inputs the user must supply (checked in run.py), and keys read by name in code.
def _leaf_keys(d, prefix=""):
    for k, v in d.items():
        if isinstance(v, dict) and k not in ("models",):
            yield from _leaf_keys(v, f"{prefix}{k}.")
        else:
            yield f"{prefix}{k}"


def test_every_config_key_is_read_by_the_code():
    # package.py is excluded: its folder-exclusion list contains the word "models", which is not config.
    code = "\n".join(p.read_text(encoding="utf-8") for p in
                     [f for f in (ROOT / "pipeline").glob("*.py") if f.name != "package.py"] + [ROOT / "run.py"])
    unused = []
    for dotted in _leaf_keys(CFG):
        leaf = dotted.split(".")[-1]
        if not re.search(rf'["\']{re.escape(leaf)}["\']', code):
            unused.append(dotted)
    assert not unused, f"config keys never read by the code: {unused}"
