"""VERIFY after restore: each restored step's file is hashed and read back; only broken steps and the steps
that depend on them are dropped from the manifest, so run_step redoes exactly those."""
import json

from pipeline import restore as R
from pipeline.state import Manifest, sha256_file


def _bundle_with_steps(tmp_path, steps):
    """steps: {key: (relative_path, bytes)} written and recorded the way run_step records them."""
    bundle = tmp_path / "project_bundle"
    bundle.mkdir(parents=True)
    m = Manifest(bundle)
    for key, (rel, data) in steps.items():
        p = bundle / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        m.steps[key] = {"hash": "h-" + key, "status": "done", "path": rel, "file_sha256": sha256_file(p)}
    m.save()
    return bundle, Manifest(bundle)


STEPS = {
    "s01_research": ("docs/claims.json", b'{"claims": []}'),
    "s02_script": ("docs/script.json", b'{"lines": []}'),
    "s03_narration:L01": ("media/audio/narration/L01.wav", b"RIFFxxxxWAVEdata" * 10),
    "s03_narration:L02": ("media/audio/narration/L02.wav", b"RIFFyyyyWAVEdata" * 10),
    "s04_shots": ("docs/shot_plan.json", b'{"shots": []}'),
    "s05_keyframe:S001": ("media/keyframes/S001.png", b"\x89PNG" + b"k" * 50),
    "s05_keyframe:S002": ("media/keyframes/S002.png", b"\x89PNG" + b"q" * 50),
    "s06_gen:S001": ("media/video/index/S001.json", b'{"shot": "S001"}'),
    "s06_gen:S002": ("media/video/index/S002.json", b'{"shot": "S002"}'),
}


def test_all_intact_files_are_kept(tmp_path):
    bundle, m = _bundle_with_steps(tmp_path, STEPS)
    rep = R.verify_restored(m, bundle)
    assert rep["invalid"] == [] and rep["dropped"] == []
    assert set(m.steps) == set(STEPS)


def test_a_corrupt_narration_line_redoes_only_itself_and_the_global_steps_after_it(tmp_path):
    bundle, m = _bundle_with_steps(tmp_path, STEPS)
    (bundle / "media/audio/narration/L01.wav").write_bytes(b"RIFF")      # truncated: hash no longer matches
    rep = R.verify_restored(Manifest(bundle), bundle)
    m2 = Manifest(bundle)
    assert rep["invalid"] == ["s03_narration:L01"]
    assert "s03_narration:L01" not in m2.steps
    assert "s03_narration:L02" in m2.steps                   # another line does not depend on L01
    assert "s04_shots" not in m2.steps                        # shot timing depends on every line
    assert "s02_script" in m2.steps and "s01_research" in m2.steps   # upstream is untouched


def test_a_changed_file_is_treated_like_a_corrupt_one(tmp_path):
    bundle, _ = _bundle_with_steps(tmp_path, STEPS)
    (bundle / "docs/script.json").write_bytes(b'{"lines": [1]}')    # same size or not, the hash differs
    rep = R.verify_restored(Manifest(bundle), bundle)
    m2 = Manifest(bundle)
    assert "s02_script" in rep["invalid"]
    assert "s01_research" in m2.steps
    assert not any(k in m2.steps for k in ("s02_script", "s04_shots", "s06_gen:S001"))


def test_a_missing_keyframe_redoes_only_that_shots_video(tmp_path):
    bundle, _ = _bundle_with_steps(tmp_path, STEPS)
    (bundle / "media/keyframes/S001.png").unlink()
    R.verify_restored(Manifest(bundle), bundle)
    m2 = Manifest(bundle)
    assert "s05_keyframe:S001" not in m2.steps and "s06_gen:S001" not in m2.steps
    assert "s05_keyframe:S002" in m2.steps and "s06_gen:S002" in m2.steps
    assert "s04_shots" in m2.steps


def test_verify_never_deletes_files_and_saves_the_manifest_atomically(tmp_path):
    bundle, _ = _bundle_with_steps(tmp_path, STEPS)
    (bundle / "docs/script.json").write_bytes(b"garbage")
    R.verify_restored(Manifest(bundle), bundle)
    assert (bundle / "docs/script.json").read_bytes() == b"garbage"   # left for the reviewer; not deleted
    assert json.loads((bundle / "project_manifest.json").read_text())["steps"]      # still valid JSON
    assert not (bundle / "project_manifest.json.tmp").exists()


def test_restore_then_verify_redoes_only_the_corrupt_step(tmp_path):
    import importlib.util
    from pathlib import Path as P
    spec = importlib.util.spec_from_file_location("run_mod", P(__file__).resolve().parents[1] / "run.py")
    run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run)
    settings = {"prompt": "idea", "language": "en", "aspect": "16:9", "sources": []}
    src = tmp_path / "prev" / "out"
    bundle_src, _ = _bundle_with_steps(src.parent, {k: v for k, v in STEPS.items() if k.startswith("s0")})
    (bundle_src / "project_manifest.json").write_text(json.dumps({
        "version": 1, "steps": json.loads((bundle_src / "project_manifest.json").read_text())["steps"],
        "settings": {"prompt_sha256": R.project_fields(settings)["prompt_sha256"], "language": "en",
                     "aspect": "16:9", "sources": []}}), encoding="utf-8")
    (bundle_src / "docs/script.json").write_bytes(b"truncated")   # damaged in the saved copy
    out = tmp_path / "working" / "out"
    lines = []
    run.restore_previous_output(out, settings, lines.append, roots=[tmp_path / "prev"])
    assert any("copied" in l for l in lines)
    assert any("verify" in l and "invalid 1" in l for l in lines), lines
    m = Manifest(out / "project_bundle")
    assert "s02_script" not in m.steps and "s01_research" in m.steps
