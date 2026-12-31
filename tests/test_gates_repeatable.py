"""Bug: a second dry run changed the release, so it made a new archive for no real change.

Two causes: (1) docs/overrides.json was first written after the candidates gate, so the first run digested
a missing file and the second digested '{}'; (2) a matching dry-run approval logged nothing, so
docs/qa_report.md differed between runs. Both must be stable from the first run on.
"""
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import stages as S  # noqa: E402
from pipeline.state import Manifest  # noqa: E402


def _ctx(bundle: Path):
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    for d in ("docs", "approvals", "logs"):
        (bundle / d).mkdir(parents=True, exist_ok=True)
    return S.Ctx(bundle=bundle, temp=bundle.parent / "temp", cfg=cfg, manifest=Manifest(bundle),
                 fixtures=ROOT / "fixtures", dry_run=True, auto_approve=True, log=lambda *_: None)


class _Stop(Exception):
    pass


def test_overrides_file_exists_before_the_first_gate(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path / "project_bundle")
    seen = []
    monkeypatch.setattr(S, "s01_research", lambda ctx: {})
    monkeypatch.setattr(S, "s02_script", lambda ctx, claims: {})

    def fake_gate(ctx, name):
        seen.append((name, ctx.p("docs", "overrides.json").exists()))
        raise _Stop

    monkeypatch.setattr(S, "gate", fake_gate)
    with pytest.raises(_Stop):
        S.run_all(ctx)
    assert seen == [("facts_and_script", True)]


def test_repeated_matching_gate_leaves_approval_and_flags_unchanged(tmp_path):
    bundle = tmp_path / "project_bundle"
    first = _ctx(bundle)
    S.gate(first, "visual_bible")                      # first run: writes the approval
    approval = first.p("approvals", "visual_bible.ok").read_bytes()
    second = _ctx(bundle)                              # second run: a fresh context on the same bundle
    S.gate(second, "visual_bible")
    assert second.p("approvals", "visual_bible.ok").read_bytes() == approval
    assert second.flags == first.flags                 # the report must say the same thing both times
