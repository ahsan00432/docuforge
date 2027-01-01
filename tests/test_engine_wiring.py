"""Item 1: code-drawn scenes in the shot pipeline.

A script line may carry a `scene` (an engine spec). It is validated at the script stage, it must fit one shot,
it is approved with the script (the facts_and_script digest covers script.json), and its shot is rendered by
engines.render_clip as candidate c1 so the existing selection, the candidates gate and the XML use it unchanged."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import engines, stages as S, timing  # noqa: E402
from pipeline.errors import ValidationError  # noqa: E402
from pipeline.resources import find_bin  # noqa: E402
from pipeline.state import Manifest  # noqa: E402
from pipeline import qa  # noqa: E402

FLOW = {"kind": "flow", "idea": "Water leaves the pump.", "stages": ["Intake", "Pump", "Outlet"]}
CHAPTERS = [{"id": "C1", "title": "Inside"}]


def _lines(scene=None, text="Water enters the pump."):
    ln = {"id": "L01", "chapter": "C1", "text": text, "claim_ids": [], "visual_idea": "a pump",
          "is_reconstruction": False}
    if scene is not None:
        ln["scene"] = scene
    return [ln]


def _ctx(tmp_path, script):
    b = tmp_path / "bundle"
    b.mkdir(parents=True, exist_ok=True)
    cfg = {"fps": 24, "handle_sec": 0.5, "silent_shot_sec": 3.0, "max_shot_sec": 4.0, "line_pad_sec": 0.5,
           "min_bytes": {"json": 2}, "aspect": "16:9", "delivery": [1920, 1080], "transitions": {
               "dissolve_sec": 0.5, "dip_sec": 1.0, "fade_sec": 1.0}, "tts": {}}
    (b / "docs").mkdir(exist_ok=True)
    (b / "docs" / "script.json").write_text(json.dumps(script), encoding="utf-8")
    return S.Ctx(bundle=b, temp=tmp_path / "temp", cfg=cfg, manifest=Manifest(b),
                 fixtures=ROOT / "fixtures", dry_run=True, auto_approve=True, log=lambda *_: None,
                 settings={"language": "en", "aspect": "16:9"})


def test_a_scene_is_carried_onto_its_line_shot():
    shots, _ = timing.build_plan(CHAPTERS, _lines(FLOW), {"L01": 2.5})
    line_shots = [s for s in shots if s["kind"] == "line"]
    assert len(line_shots) == 1
    assert line_shots[0]["engine"]["kind"] == "flow"


def test_lines_without_a_scene_have_no_engine():
    shots, _ = timing.build_plan(CHAPTERS, _lines(None), {"L01": 2.5})
    assert all(s.get("engine") is None for s in shots)


def test_a_scene_line_longer_than_one_shot_is_refused():
    with pytest.raises(ValidationError, match="one shot"):
        timing.build_plan(CHAPTERS, _lines(FLOW), {"L01": 9.0})


def test_a_bad_scene_is_refused_at_the_script_stage(tmp_path):
    bad = dict(FLOW, kind="blender")
    ctx = _ctx(tmp_path, {"title": "T", "chapters": CHAPTERS, "lines": _lines(bad)})
    with pytest.raises(ValidationError, match="scene"):
        S.check_scenes(ctx, {"title": "T", "chapters": CHAPTERS, "lines": _lines(bad)})


def test_a_good_scene_passes_the_script_stage_check(tmp_path):
    script = {"title": "T", "chapters": CHAPTERS, "lines": _lines(FLOW)}
    ctx = _ctx(tmp_path, script)
    S.check_scenes(ctx, script)   # must not raise


def test_changing_a_scene_voids_the_facts_and_script_approval(tmp_path):
    script = {"title": "T", "chapters": CHAPTERS, "lines": _lines(FLOW)}
    ctx = _ctx(tmp_path, script)
    before = S.review_digest(ctx, "facts_and_script")
    changed = dict(FLOW, stages=["Intake", "Pump", "Pipe"])
    (ctx.p("docs") / "script.json").write_text(json.dumps({"title": "T", "chapters": CHAPTERS,
                                                           "lines": _lines(changed)}), encoding="utf-8")
    assert S.review_digest(ctx, "facts_and_script") != before


def test_engine_candidate_is_a_real_clip_named_c1(tmp_path):
    script = {"title": "T", "chapters": CHAPTERS, "lines": _lines(FLOW)}
    ctx = _ctx(tmp_path, script)
    shots, _ = timing.build_plan(CHAPTERS, _lines(FLOW), {"L01": 2.5})
    shot = [s for s in shots if s["kind"] == "line"][0]
    cands = S.engine_candidates(ctx, find_bin("ffmpeg"), shot)
    assert [c["name"] for c in cands] == ["c1"]
    assert cands[0]["pass"] is True
    assert qa.validate_video(cands[0]["path"], expect_frames=shot["gen_frames"], expect_size=(1920, 1080))


def test_engine_shot_selects_its_scene_clip(tmp_path):
    script = {"title": "T", "chapters": CHAPTERS, "lines": _lines(FLOW)}
    ctx = _ctx(tmp_path, script)
    shots, _ = timing.build_plan(CHAPTERS, _lines(FLOW), {"L01": 2.5})
    shot = [s for s in shots if s["kind"] == "line"][0]
    cands = S.engine_candidates(ctx, find_bin("ffmpeg"), shot)
    S._stash_pool(ctx, shot["id"], cands)
    idx = {"shot": shot["id"], "candidates": [{"name": "c1", "pass": True, "score": 1.0}]}
    winner, _reason = S.select_candidate(ctx, shot["id"], idx, None)
    assert winner == "c1"
    assert (ctx.p("media", "video", "selected", f"{shot['id']}.mp4")).exists()


def test_engine_shot_input_hash_follows_the_spec_not_the_ai_inputs(tmp_path):
    script = {"title": "T", "chapters": CHAPTERS, "lines": _lines(FLOW)}
    ctx = _ctx(tmp_path, script)
    shots, _ = timing.build_plan(CHAPTERS, _lines(FLOW), {"L01": 2.5})
    shot = [s for s in shots if s["kind"] == "line"][0]
    a = S.generation_inputs(ctx, shot, kf_hash="k1")
    b = S.generation_inputs(ctx, dict(shot, engine=dict(FLOW, stages=["A", "B"])), kf_hash="k1")
    assert a != b


def test_xml_clip_name_shows_the_scene_kind(tmp_path):
    script = {"title": "T", "chapters": CHAPTERS, "lines": _lines(FLOW)}
    shots, starts = timing.build_plan(CHAPTERS, _lines(FLOW), {"L01": 2.5})
    shots_by = [s for s in shots]
    seq = S.build_sequence(tmp_path / "bundle", shots_by, starts, script, {"L01": 2.5},
                           timing.total_frames(shots))
    names = [c["name"] for c in seq["video"]["V1"]]
    assert any("engine flow" in n for n in names), names
