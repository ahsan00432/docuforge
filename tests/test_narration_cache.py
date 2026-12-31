"""Bug: a cached narration step rewrote docs/narration.json without its take records (seed, attempts, status).

The report must be byte-identical whether the takes were produced or came from the cache. Otherwise a
second run changes the bundle, and a new archive and a new approval hash are made for no audio change.
"""
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import stages as S  # noqa: E402
from pipeline.state import Manifest  # noqa: E402

SCRIPT = {"chapters": [{"id": "C1"}], "lines": [
    {"id": "L01", "chapter": "C1", "text": "Every night, a light turns over the water.", "claim_ids": []},
    {"id": "L02", "chapter": "C1", "text": "The lighthouse was built on a rocky headland.", "claim_ids": []},
]}


def _ctx(bundle: Path):
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    return S.Ctx(bundle=bundle, temp=bundle.parent / "temp", cfg=cfg, manifest=Manifest(bundle),
                 fixtures=ROOT / "fixtures", dry_run=True, auto_approve=True, log=lambda *_: None)


def test_cached_narration_report_matches_fresh_report(tmp_path):
    bundle = tmp_path / "project_bundle"
    (bundle / "docs").mkdir(parents=True)
    (bundle / "media/audio/narration").mkdir(parents=True)
    ctx = _ctx(bundle)
    S.s03_narration(ctx, SCRIPT)
    fresh = (bundle / "docs/narration.json").read_bytes()
    S.s03_narration(ctx, SCRIPT)                       # second call: every take comes from the cache
    cached = (bundle / "docs/narration.json").read_bytes()
    assert cached == fresh
    assert b'"cached"' not in cached
    assert b'"attempts"' in cached and b'"chosen_seed"' in cached
