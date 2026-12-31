"""Bug 4: an approval covers the exact content that was reviewed. Any change requires approval again."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import stages as S  # noqa: E402
from pipeline.errors import GateRequired  # noqa: E402
from pipeline.state import Manifest  # noqa: E402


def _ctx(bundle: Path, dry_run=False):
    return S.Ctx(bundle=bundle, temp=bundle.parent / "temp", cfg={"tts": {}, "min_bytes": {}, "seed_base": 1},
                 manifest=Manifest(bundle), fixtures=ROOT / "fixtures", dry_run=dry_run,
                 auto_approve=dry_run, log=lambda *_: None)


@pytest.fixture
def bundle(tmp_path):
    b = tmp_path / "project_bundle"
    (b / "docs").mkdir(parents=True)
    (b / "docs/claims.json").write_text('{"claims": [1]}')
    (b / "docs/script.json").write_text('{"lines": ["a"]}')
    (b / "docs/visual_bible.json").write_text('{"palette": []}')
    (b / "media/video/selected").mkdir(parents=True)
    (b / "media/video/selected/S001.mp4").write_bytes(b"clip-A")
    return b


def _approve(ctx, gate_name):
    """What `python run.py approve <gate>` writes: the current content digest."""
    ctx.p("approvals").mkdir(parents=True, exist_ok=True)
    ctx.p("approvals", f"{gate_name}.ok").write_text(
        json.dumps({"gate": gate_name, "content_sha256": S.review_digest(ctx, gate_name)}))


def test_valid_approval_passes(bundle):
    ctx = _ctx(bundle)
    _approve(ctx, "facts_and_script")
    S.gate(ctx, "facts_and_script")          # must not raise


def test_changed_script_invalidates_approval(bundle):
    ctx = _ctx(bundle)
    _approve(ctx, "facts_and_script")
    (bundle / "docs/script.json").write_text('{"lines": ["edited"]}')
    with pytest.raises(GateRequired):
        S.gate(ctx, "facts_and_script")


def test_changed_claims_invalidates_approval(bundle):
    ctx = _ctx(bundle)
    _approve(ctx, "facts_and_script")
    (bundle / "docs/claims.json").write_text('{"claims": [2]}')
    with pytest.raises(GateRequired):
        S.gate(ctx, "facts_and_script")


def test_legacy_plain_text_approval_is_not_trusted(bundle):
    ctx = _ctx(bundle)
    ctx.p("approvals").mkdir(parents=True)
    ctx.p("approvals", "facts_and_script.ok").write_text("ok")   # no content hash recorded
    with pytest.raises(GateRequired):
        S.gate(ctx, "facts_and_script")


def test_candidates_approval_invalidated_by_selection_change(bundle):
    ctx = _ctx(bundle)
    _approve(ctx, "candidates")
    S.gate(ctx, "candidates")
    (bundle / "media/video/selected/S001.mp4").write_bytes(b"clip-B")   # an override swapped the clip
    with pytest.raises(GateRequired):
        S.gate(ctx, "candidates")


def test_dry_run_reapproves_when_content_changes_and_says_so(bundle):
    ctx = _ctx(bundle, dry_run=True)
    S.gate(ctx, "visual_bible")                                         # auto-approves, writes a hash
    rec = json.loads(ctx.p("approvals", "visual_bible.ok").read_text())
    assert rec["content_sha256"] == S.review_digest(ctx, "visual_bible")
    (bundle / "docs/visual_bible.json").write_text('{"palette": ["#fff"]}')
    S.gate(ctx, "visual_bible")
    assert any("NOT a human approval" in m for _, m in ctx.flags)
    assert json.loads(ctx.p("approvals", "visual_bible.ok").read_text())["content_sha256"] == \
        S.review_digest(ctx, "visual_bible")
