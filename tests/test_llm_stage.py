"""Item 10 in the pipeline: a real run's script comes from the LLM; a dry run keeps the fixture. Test first."""
import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import stages as S  # noqa: E402
from pipeline.errors import ValidationError  # noqa: E402
from pipeline.state import Manifest  # noqa: E402

CLAIMS = {
    "C001": {"id": "C001", "claim": "A water pump moves water from a low place to a high place.",
             "quote": "A water pump moves water from a low place to a high place.", "source": "notes.txt",
             "location": "line 1", "status": "ok"},
    "C002": {"id": "C002", "claim": "The first pump was built in 1868 by Henry Ross.",
             "quote": "The first pump was built in 1868 by Henry Ross.", "source": "notes.txt",
             "location": "line 2", "status": "ok"},
}


class FakeEngine:
    def __init__(self, outputs, events):
        self.outputs, self.events = list(outputs), events

    def generate(self, prompt):
        self.events.append(("generate", len(prompt)))
        return self.outputs.pop(0) if len(self.outputs) > 1 else self.outputs[0]


def _good_script(cfg_chapters):
    chapters = [{"id": f"C{i}", "title": f"Part {i}"} for i in range(1, cfg_chapters + 1)]
    def line(lid, text, role, claims=(), **extra):
        d = {"id": lid, "chapter": "C1", "text": text, "claim_ids": list(claims), "mood": "plain",
             "visual_idea": "water rising", "is_reconstruction": False, "role": role,
             "is_framing": role in ("hook", "transition", "ending")}
        d.update(extra)
        return d
    return {"title": "Pumps", "chapters": chapters, "lines": [
        line("L01", "Every day, millions of people turn on a tap and water flows.", "hook"),
        line("L02", "A water pump moves water from a low place to a high place.", "context", ["C001"],
             scene={"kind": "flow", "idea": "Water moves from the well to the tank.", "stages": ["Well", "Pump", "Tank"]}),
        line("L03", "The first pump was built in 1868 by Henry Ross.", "step", ["C002"], visual_idea="an old workshop"),
        line("L04", "So the next time water flows from a tap, think of the pump.", "ending"),
    ]}


def _ctx(tmp_path, dry_run, factory, prompt="A documentary about water pumps."):
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    bundle = tmp_path / "en"
    bundle.mkdir(parents=True, exist_ok=True)
    ctx = S.Ctx(bundle=bundle, temp=tmp_path / "temp", cfg=cfg, manifest=Manifest(bundle),
                fixtures=ROOT / "fixtures", dry_run=dry_run, auto_approve=False, log=lambda *a: None,
                settings={"language": "en", "prompt": prompt, "sources": ["notes.txt"]},
                recordings_dir=tmp_path / "none", models_dir=tmp_path / "models")
    ctx.llm_factory = factory
    return ctx


def test_a_real_run_writes_the_script_from_the_llm_and_records_every_attempt(tmp_path):
    events = []
    cfg_chapters = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))["chapters"]
    answer = json.dumps(_good_script(cfg_chapters))

    def factory(models_dir, device, log=print):
        events.append(("load", device))
        return FakeEngine([answer], events)

    ctx = _ctx(tmp_path, dry_run=False, factory=factory)
    script = S.s02_script(ctx, CLAIMS)
    assert [ln["id"] for ln in script["lines"]] == ["L01", "L02", "L03", "L04"]
    saved = json.loads((ctx.bundle / "docs" / "script.json").read_text(encoding="utf-8"))
    assert saved["lines"][2]["claim_ids"] == ["C002"]
    attempts = json.loads((ctx.bundle / "docs" / "script_attempts.json").read_text(encoding="utf-8"))
    assert attempts["model"].startswith("Qwen") or attempts["model"] == "llm"
    assert attempts["attempts"][0]["rejected"] == []
    assert [e[0] for e in events] == ["load", "generate"]          # one load, one generation


def test_the_llm_is_unloaded_after_the_script_even_when_it_is_refused(tmp_path, monkeypatch):
    from pipeline import llm
    unloaded = []
    monkeypatch.setattr(llm, "unload_llm", lambda engine: unloaded.append(engine))
    bad = json.dumps({"title": "x", "chapters": [{"id": "C1", "title": "a"}],
                      "lines": [{"id": "L01", "chapter": "C1", "text": "The pump was built in 1900.",
                                 "claim_ids": ["C001"], "visual_idea": "x", "is_reconstruction": False}]})
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    ctx = _ctx(tmp_path, dry_run=False, factory=lambda m, d, log=print: FakeEngine([bad], []))
    ctx.cfg = dict(cfg, chapters=1)
    with pytest.raises(ValidationError, match="L01"):
        S.s02_script(ctx, CLAIMS)
    assert len(unloaded) == 1
    assert not (ctx.bundle / "docs" / "script.json").exists()


def test_a_dry_run_never_calls_the_llm(tmp_path):
    def factory(*a, **k):
        raise AssertionError("the LLM must not load in a dry run")
    ctx = _ctx(tmp_path, dry_run=True, factory=factory)
    claims = S.s01_research(ctx)                  # the dry run's own facts, as run_all passes them
    script = S.s02_script(ctx, claims)
    assert script["lines"]


def test_a_refused_script_keeps_every_refused_attempt_in_the_log(tmp_path):
    bad = json.dumps({"title": "x", "chapters": [{"id": "C1", "title": "a"}],
                      "lines": [{"id": "L01", "chapter": "C1", "text": "The pump was built in 1900.",
                                 "claim_ids": ["C001"], "visual_idea": "x", "is_reconstruction": False}]})
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    ctx = _ctx(tmp_path, dry_run=False, factory=lambda m, d, log=print: FakeEngine([bad], []))
    ctx.cfg = dict(cfg, chapters=1, llm={"max_attempts": 2})
    with pytest.raises(ValidationError):
        S.s02_script(ctx, CLAIMS)
    log = json.loads((ctx.bundle / "docs" / "script_attempts.json").read_text(encoding="utf-8"))
    assert len(log["attempts"]) == 2
    assert log["attempts"][0]["rejected"][0]["id"] == "L01"


def test_a_dropped_scene_is_flagged_in_the_run_not_silent(tmp_path):
    cfg_chapters = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))["chapters"]
    script = _good_script(cfg_chapters)
    script["lines"][1]["scene"] = {"idea": "Water moves.", "stages": ["A", "B"]}      # no kind
    answer = json.dumps(script)
    ctx = _ctx(tmp_path, dry_run=False, factory=lambda m, d, log=print: FakeEngine([answer], []))
    out = S.s02_script(ctx, CLAIMS)
    assert [ln["id"] for ln in out["lines"]] == ["L01", "L02", "L03", "L04"]
    assert out["lines"][1]["scene"] is None
    assert any(stage == "script" and "L02" in msg and "scene" in msg for stage, msg in ctx.flags)


def test_the_gate_reviews_a_script_review_file_beside_the_sources(tmp_path):
    """The reviewer sees each line beside its sources; the gate digests that file, so a change voids approval."""
    cfg_chapters = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))["chapters"]
    answer = json.dumps(_good_script(cfg_chapters))
    ctx = _ctx(tmp_path, dry_run=False, factory=lambda m, d, log=print: FakeEngine([answer], []))
    S.s02_script(ctx, CLAIMS)
    review = (ctx.bundle / "docs" / "script_review.md").read_text(encoding="utf-8")
    assert "L03" in review and "Henry Ross" in review and "notes.txt" in review and "line 2" in review
    assert "COPIES C001" in review                          # L02 copies its claim: flagged at the gate
    assert ("docs", "script_review.md") in S.REVIEW_FILES["facts_and_script"]
