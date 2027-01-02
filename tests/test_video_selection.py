"""Bugs 5-7: video candidates. Each candidate lives in exactly one place; overrides reselect without
regenerating; a third candidate is tried before the still fallback."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import stages as S  # noqa: E402
from pipeline.state import Manifest  # noqa: E402

SID = "S001"


def _shot():
    return {"id": SID, "gen_frames": 49, "len_frames": 24, "seed": 1010, "visual_idea": "lamp room",
            "is_reconstruction": False, "type": "medium", "camera_move": "slow push-in",
            "chapter": "C1", "line_id": "L01", "kind": "line", "start": 0, "end": 24}


@pytest.fixture
def ctx(tmp_path):
    b = tmp_path / "project_bundle"
    (b / "media/keyframes").mkdir(parents=True)
    (b / "docs").mkdir(parents=True)
    S.render_keyframe(_shot(), b / "media/keyframes" / f"{SID}.png")
    # Same candidate settings as config.yaml (the test checks behaviour, not these values).
    cfg = {"tts": {}, "min_bytes": {"mp4": 1000, "png": 1000, "json": 2}, "seed_base": 1,
           "candidates_default": 2, "candidates_max": 3}
    return S.Ctx(bundle=b, temp=tmp_path / "temp", cfg=cfg, manifest=Manifest(b), fixtures=ROOT / "fixtures",
                 dry_run=True, auto_approve=True, log=lambda *_: None)


def _run(ctx, override=None):
    if override is not None:
        (ctx.p("docs")).mkdir(parents=True, exist_ok=True)
        ctx.p("docs", "overrides.json").write_text(json.dumps({SID: override}))
    S.s06_video(ctx, [_shot()], {SID: "kf-digest"})
    idx = json.loads(ctx.p("media", "video", "index", f"{SID}.json").read_text())
    placed = json.loads(ctx.p("media", "video", "index", f"{SID}.placement.json").read_text())
    return {"winner": placed["placed"], "candidates": idx["candidates"]}


def _placement(ctx):
    sel = ctx.p("media", "video", "selected")
    rej = ctx.p("media", "video", "rejected")
    selected = sorted(p.name for p in sel.glob(f"{SID}*.mp4"))
    rejected = sorted(p.name for p in rej.glob(f"{SID}_*.mp4"))
    return selected, rejected


def test_each_candidate_is_in_exactly_one_place_after_override(ctx):
    idx1 = _run(ctx)
    winner1 = idx1["winner"]
    pool = [c["name"] for c in idx1["candidates"]]
    sel, rej = _placement(ctx)
    assert sel == [f"{SID}.mp4"]
    assert rej == sorted(f"{SID}_{c}.mp4" for c in pool if c != winner1), "rejected holds every loser, not the winner"

    other = next(c for c in pool if c != winner1)
    idx2 = _run(ctx, override=other)
    assert idx2["winner"] == other
    sel, rej = _placement(ctx)
    assert sel == [f"{SID}.mp4"]
    assert f"{SID}_{other}.mp4" not in rej, "the new winner must not also stay in rejected/"
    assert f"{SID}_{winner1}.mp4" in rej, "the old winner must move to rejected/"
    assert rej == sorted(f"{SID}_{c}.mp4" for c in pool if c != other)


def test_staging_folder_is_empty_after_selection(ctx):
    _run(ctx)
    staged = list(ctx.p("media", "video", "candidates").glob("*.mp4"))
    assert staged == [], f"candidates/ must not keep duplicate copies: {[p.name for p in staged]}"


def _digest(p):
    import hashlib
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def test_override_reselects_without_regenerating(ctx, monkeypatch):
    idx1 = _run(ctx)
    other = next(c["name"] for c in idx1["candidates"] if c["name"] != idx1["winner"])
    before = _digest(ctx.p("media", "video", "selected", f"{SID}.mp4"))

    rendered = []
    real = S.render_candidate
    monkeypatch.setattr(S, "render_candidate", lambda *a, **k: (rendered.append(a[2]), real(*a, **k))[1])
    idx2 = _run(ctx, override=other)

    assert rendered == [], f"an override must only reselect; it re-rendered {rendered}"
    assert idx2["winner"] == other
    assert _digest(ctx.p("media", "video", "selected", f"{SID}.mp4")) != before, "selected/ must change"
    manifest = json.loads(ctx.p("project_manifest.json").read_text())
    assert manifest["steps"][f"s06_gen:{SID}"]["status"] == "done"


def test_changing_the_shot_inputs_does_regenerate(ctx, monkeypatch):
    _run(ctx)
    rendered = []
    real = S.render_candidate
    monkeypatch.setattr(S, "render_candidate", lambda *a, **k: (rendered.append(a[2]), real(*a, **k))[1])
    S.s06_video(ctx, [dict(_shot(), seed=2020)], {SID: "kf-digest"})
    assert rendered, "a changed seed is a real input change and must regenerate"


def _freeze_variants(monkeypatch, frozen):
    """Make the candidates with the given variant numbers frozen (no motion); others render normally."""
    real = S.render_candidate

    def render(ffmpeg, img, out, n, variant, size=None):
        if variant in frozen:
            S.render_still(ffmpeg, img, out, n, size)
        else:
            real(ffmpeg, img, out, n, variant, size)

    monkeypatch.setattr(S, "render_candidate", render)


def test_third_candidate_is_tried_before_still(ctx, monkeypatch):
    _freeze_variants(monkeypatch, frozen={1, 2})
    idx = _run(ctx)
    names = [c["name"] for c in idx["candidates"]]
    assert names == ["c1", "c2", "c3"], f"a third candidate must be generated when the first two fail: {names}"
    assert idx["winner"] == "c3", "the passing third candidate must win, not the still"


def test_still_is_used_only_when_third_candidate_also_fails(ctx, monkeypatch):
    _freeze_variants(monkeypatch, frozen={1, 2, 3})
    idx = _run(ctx)
    names = [c["name"] for c in idx["candidates"]]
    assert names == ["c1", "c2", "c3", "still"]
    assert idx["winner"] == "still"
    assert any("still fallback" in m for _, m in ctx.flags)


def test_manifest_is_saved_atomically_after_each_video_candidate(ctx, monkeypatch):
    """A kill during the second candidate must leave the first candidate recorded in the manifest."""
    snapshots = []
    real_set = ctx.manifest.set_candidate
    def tracking_set(*a, **kw):
        real_set(*a, **kw)
        m = json.loads(ctx.p("project_manifest.json").read_text())
        snapshots.append(dict(m.get("candidates", {})))
    monkeypatch.setattr(ctx.manifest, "set_candidate", tracking_set)
    real = S.render_candidate
    def cut(ffmpeg, img, out, n, variant, size=None):
        if variant == 2:
            raise KeyboardInterrupt("simulated session cut")   # mid-item stop
        real(ffmpeg, img, out, n, variant, size)
    monkeypatch.setattr(S, "render_candidate", cut)
    with pytest.raises(KeyboardInterrupt):
        S.s06_video(ctx, [_shot()], {SID: "kf-digest"})
    assert len(snapshots) == 1
    assert snapshots[0][f"{SID}:c1"]["path"] == f"media/video/candidates/{SID}_c1.mp4"
    assert len(snapshots[0][f"{SID}:c1"]["file_sha256"]) == 64
    assert f"{SID}:c2" not in snapshots[-1]


def test_finished_candidates_are_not_rendered_again_after_an_interruption(ctx, monkeypatch):
    _run(ctx)
    winner = json.loads(ctx.p("media", "video", "index", f"{SID}.placement.json").read_text())["placed"]
    def candidate_bytes(name):
        p = ctx.p("media", "video", "rejected", f"{SID}_{name}.mp4")
        return p.read_bytes() if p.exists() else ctx.p("media", "video", "selected", f"{SID}.mp4").read_bytes()
    before = {c["name"]: candidate_bytes(c["name"])
              for c in json.loads(ctx.p("media", "video", "index", f"{SID}.json").read_text())["candidates"]}
    assert winner in before
    m = Manifest(ctx.bundle)                        # s06_gen record lost, candidate records kept
    m.steps.pop(f"s06_gen:{SID}")
    m.save()
    ctx.manifest = m
    rendered = []
    real = S.render_candidate
    monkeypatch.setattr(S, "render_candidate", lambda *a, **k: (rendered.append(a[2]), real(*a, **k))[1])
    S.s06_video(ctx, [_shot()], {SID: "kf-digest"})
    assert rendered == [], "candidates already recorded in the manifest must be reused, not rendered again"
    for name, data in before.items():
        assert candidate_bytes(name) == data
