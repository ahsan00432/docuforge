"""Required tests from spec section 14: shot formula, WER allowance, hash invalidation,
atomic write under kill, OOM ladder, XML frame math, missing-file detection, archive integrity."""
import hashlib
import json
import os
import subprocess
import sys
import textwrap
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import package, qa, timing, xml_export  # noqa: E402
from pipeline.errors import LADDERS, OutOfMemory, BadJson, TimeBudgetExceeded  # noqa: E402
from pipeline.resources import pick_profile, run_with_ladder, within_time_budget  # noqa: E402
from pipeline.state import Manifest, run_step, sha256_of  # noqa: E402
from pipeline.errors import ValidationError  # noqa: E402


# ---------- shot-count formula: 3, 3.5, 3.6, 7, 11, 15 s ----------
@pytest.mark.parametrize("dur,expected_n", [(3, 1), (3.5, 1), (3.6, 2), (7, 2), (11, 3), (15, 4)])
def test_shot_count(dur, expected_n):
    assert timing.shot_count(dur) == expected_n


@pytest.mark.parametrize("dur", [3, 3.5, 3.6, 7, 11, 15, 0.7, 22.3])
def test_shots_sum_to_span_and_fit_max(dur):
    lengths = timing.split_span(dur)
    assert sum(lengths) == round((dur + 0.5) * 24)
    assert max(lengths) <= 4 * 24
    assert all(isinstance(x, int) for x in lengths)


def test_gen_frames_follow_4k_plus_1_and_cover_handle():
    for shot in (24, 48, 72, 96):
        g = timing.gen_frames(shot)
        assert (g - 1) % 4 == 0
        assert g >= shot + 12


def test_build_plan_is_contiguous():
    chapters = [{"id": "C1", "title": "A"}]
    lines = [{"id": "L1", "chapter": "C1", "visual_idea": "x", "is_reconstruction": False},
             {"id": "L2", "chapter": "C1", "visual_idea": "y", "is_reconstruction": True}]
    shots, starts = timing.build_plan(chapters, lines, {"L1": 3.0, "L2": 7.0})
    for a, b in zip(shots, shots[1:]):
        assert a["end"] == b["start"]
    assert starts["L1"] < starts["L2"]


# ---------- WER allowance ----------
@pytest.mark.parametrize("n,allowed", [(0, 0), (2, 0), (3, 1), (6, 1), (7, 1), (10, 1), (14, 2), (20, 3)])
def test_wer_allowance(n, allowed):
    assert qa.allowed_errors(n) == allowed


def test_word_errors_levenshtein():
    assert qa.word_errors("a b c".split(), "a c".split()) == 1
    assert qa.word_errors("a b c".split(), "a x c".split()) == 1
    assert qa.word_errors("a b".split(), "a b c d".split()) == 2


def test_number_normalization():
    assert qa.normalize_for_speech("In 1969, 3.5 percent") == "In nineteen sixty nine, three point five percent"
    assert "twenty" in qa.normalize_for_speech("20 keepers")


# ---------- hash invalidation & resume ----------
def test_hash_invalidation_and_skip(tmp_path):
    m = Manifest(tmp_path)
    calls = []

    def produce(tmp):
        calls.append(1)
        tmp.write_text('{"v": 1}')

    out = tmp_path / "a.json"
    v = lambda p: qa.validate_json(p)
    run_step(m, "k", ["in1"], out, produce, v, min_bytes=2)
    run_step(m, "k", ["in1"], out, produce, v, min_bytes=2)
    assert len(calls) == 1, "unchanged inputs must skip"
    run_step(m, "k", ["in2"], out, produce, v, min_bytes=2)
    assert len(calls) == 2, "changed input must rerun"
    assert sha256_of("a", 1) != sha256_of("a", 2)


def test_manifest_survives_reload(tmp_path):
    m = Manifest(tmp_path)
    run_step(m, "k", ["x"], tmp_path / "o.json", lambda t: t.write_text("{}"), qa.validate_json, min_bytes=2)
    m2 = Manifest(tmp_path)
    assert m2.steps["k"]["status"] == "done"


# ---------- atomic write under kill ----------
def test_atomic_write_under_kill(tmp_path):
    out = tmp_path / "final.json"
    out.write_text('{"old": true}')
    script = textwrap.dedent(f"""
        import sys, os, time, signal
        sys.path.insert(0, {str(ROOT)!r})
        from pathlib import Path
        from pipeline.state import Manifest, run_step
        from pipeline import qa
        m = Manifest(Path({str(tmp_path)!r}))
        def produce(tmp):
            tmp.write_text('{{"partial": ')
            os.kill(os.getpid(), signal.SIGKILL)   # die mid-write
        run_step(m, "k2", ["new"], Path({str(out)!r}), produce, qa.validate_json, min_bytes=2)
    """)
    r = subprocess.run([sys.executable, "-c", script], capture_output=True)
    assert r.returncode != 0
    assert json.loads(out.read_text()) == {"old": True}, "killed run must not corrupt the output"
    assert not Manifest(tmp_path).steps.get("k2"), "killed run must not record a success"


# ---------- OOM ladder with simulated errors ----------
def test_oom_ladder_walks_rungs_then_needs_review():
    seen = []

    def job(rung):
        seen.append(rung)
        raise OutOfMemory("simulated", device="gpu")

    res, status = run_with_ladder(job, log=lambda *_: None, max_attempts=20)
    assert status == "needs_review" and res is None
    assert seen[0] is None
    assert seen[1:] == LADDERS["OOM_GPU"]          # every rung used in order, no loops
    assert len(seen) <= 1 + len(LADDERS["OOM_GPU"])


def test_ladder_recovers_on_rung():
    def job(rung):
        if rung != "cpu_offload":
            raise OutOfMemory("x")
        return "ok-result"

    res, status = run_with_ladder(job, log=lambda *_: None)
    assert (res, status) == ("ok-result", "ok")


def test_bad_json_ladder_then_fixed_template():
    def job(rung):
        raise BadJson("bad")

    res, status = run_with_ladder(job, log=lambda *_: None)
    assert status == "needs_review"


def test_time_budget_propagates():
    def job(rung):
        raise TimeBudgetExceeded("late")

    with pytest.raises(TimeBudgetExceeded):
        run_with_ladder(job, log=lambda *_: None)


def test_profile_selection_and_budget():
    peaks = {"HIGH": {"peak_vram_gb": 14.5}, "MEDIUM": {"peak_vram_gb": 11.0}, "LOW": {"peak_vram_gb": 6.0}}
    assert pick_profile(peaks, 15.0, 1.5) == "MEDIUM"
    assert pick_profile(peaks, 40.0, 1.5) == "HIGH"
    assert within_time_budget(10, 1, 45, 30) is True
    assert within_time_budget(0.5, 1, 45, 30) is False


# ---------- XML frame math ----------
def _seq(tmp_path, total=72, bad_in=False):
    f = tmp_path / "clip.mp4"
    f.write_bytes(b"x" * 600)
    clip = lambda i, s, e: {"id": f"c{i}", "name": f"c{i}", "start": s, "end": e, "in": 0,
                            "out": e - s, "media_frames": 96, "path": f, "file_id": f"f{i}"}
    seq = {"name": "t", "total_frames": total,
           "video": {"V1": [clip(1, 0, 48), clip(2, 48, 72)]}, "audio": {"A1": []}}
    if bad_in:
        seq["video"]["V1"][1]["out"] = 200
    return seq


def test_xml_valid_and_frames_integer(tmp_path):
    seq = _seq(tmp_path)
    p = xml_export.write_timeline(seq, tmp_path / "t.xml")
    assert xml_export.validate_timeline(p, seq, 72)
    text = p.read_text()
    assert "<timebase>24</timebase>" in text and "<ntsc>FALSE</ntsc>" in text and "<xmeml version=\"5\"" in text


def test_xml_detects_overlap_and_duration_mismatch(tmp_path):
    seq = _seq(tmp_path)
    seq["video"]["V1"][1]["start"] = 40  # overlap with clip 1
    seq["video"]["V1"][1]["end"] = 64
    seq["video"]["V1"][1]["out"] = 24
    p = xml_export.write_timeline(seq, tmp_path / "t.xml")
    with pytest.raises(ValidationError, match="overlap"):
        xml_export.validate_timeline(p, seq, 72)


def test_xml_detects_out_of_range(tmp_path):
    seq = _seq(tmp_path, bad_in=True)
    p = xml_export.write_timeline(seq, tmp_path / "t.xml")
    with pytest.raises(ValidationError, match="beyond media"):
        xml_export.validate_timeline(p, seq, 72)


def test_xml_detects_missing_file(tmp_path):
    seq = _seq(tmp_path)
    seq["video"]["V1"][0]["path"] = tmp_path / "gone.mp4"
    p = xml_export.write_timeline(seq, tmp_path / "t.xml")
    with pytest.raises(ValidationError, match="missing media"):
        xml_export.validate_timeline(p, seq, 72)


def test_srt_timecodes():
    assert timing.srt_time(0) == "00:00:00,000"
    assert timing.srt_time(24) == "00:00:01,000"
    assert timing.srt_time(36) == "00:00:01,500"


# ---------- archive integrity ----------
def test_archive_integrity_and_version(tmp_path):
    bundle = tmp_path / "project_bundle"
    (bundle / "docs").mkdir(parents=True)
    (bundle / "docs" / "a.txt").write_text("hello")
    (bundle / ".tmp").mkdir()
    (bundle / ".tmp" / "junk.txt").write_text("skip me")
    (bundle / "docs" / "b.json").write_text("{}")
    rel = package.bundle_files(bundle)
    assert "docs/a.txt" in [str(r) for r in rel]
    assert not any(".tmp" in str(r) for r in rel)
    rel_dir = tmp_path / "releases"
    archive, rep = package.make_archive(bundle, rel_dir)
    assert archive.name == "documentary_v01.zip" and rep["verified"]
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert z.getinfo("docs/a.txt").compress_type == zipfile.ZIP_STORED
    # Unchanged contents: the same archive is reused (item 8). A changed file gives the next version.
    archive2, rep2 = package.make_archive(bundle, rel_dir)
    assert archive2 == archive and rep2["status"] == "unchanged"
    (bundle / "docs" / "a.txt").write_text("changed")
    archive3, _ = package.make_archive(bundle, rel_dir)
    assert archive3.name == "documentary_v02.zip"


def test_archive_detects_tampering(tmp_path):
    bundle = tmp_path / "b"
    (bundle / "d").mkdir(parents=True)
    (bundle / "d" / "x.txt").write_text("original")
    files = package.bundle_files(bundle)
    archive, _ = package.make_archive(bundle, tmp_path / "rel")
    (bundle / "d" / "x.txt").write_text("changed!")   # bundle changed after packaging
    with pytest.raises(RuntimeError, match="checksum"):
        package.verify_archive(archive, bundle, files)


def test_missing_media_flag_via_validators(tmp_path):
    assert qa.validate_png(tmp_path / "nope.png") is False
    assert qa.validate_video(tmp_path / "nope.mp4") is False


# ---------- cross-session save: relative paths, file hashes, per-item atomic saves ----------
def test_step_record_uses_relative_path_and_file_hash(tmp_path):
    m = Manifest(tmp_path)
    out = tmp_path / "docs" / "a.json"
    run_step(m, "s01", ["in"], out, lambda t: t.write_text('{"v": 1}'), qa.validate_json, min_bytes=2)
    rec = Manifest(tmp_path).steps["s01"]
    assert rec["path"] == "docs/a.json" and not Path(rec["path"]).is_absolute()
    assert rec["file_sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()


def test_a_corrupted_output_file_is_rebuilt_even_when_the_step_hash_matches(tmp_path):
    m = Manifest(tmp_path)
    out = tmp_path / "a.json"
    calls = []
    def produce(t):
        calls.append(1)
        t.write_text('{"v": 1}')
    run_step(m, "k", ["same"], out, produce, qa.validate_json, min_bytes=2)
    run_step(m, "k", ["same"], out, produce, qa.validate_json, min_bytes=2)
    assert len(calls) == 1
    out.write_text('{"v": 2}')   # valid JSON, but changed content
    run_step(m, "k", ["same"], out, produce, qa.validate_json, min_bytes=2)
    assert len(calls) == 2 and json.loads(out.read_text()) == {"v": 1}


def test_candidate_record_is_atomic_relative_and_reloadable(tmp_path):
    m = Manifest(tmp_path)
    p = tmp_path / "media" / "video" / "candidates" / "S001_c1.mp4"
    p.parent.mkdir(parents=True)
    p.write_bytes(b"12345")
    m.set_candidate("S001:c1", "inputs-hash", p, hashlib.sha256(b"12345").hexdigest(), 5)
    assert m.data["candidates"]["S001:c1"]["path"] == "media/video/candidates/S001_c1.mp4"
    assert not list(tmp_path.rglob("*.tmp"))
    assert Manifest(tmp_path).candidate_valid("S001:c1", "inputs-hash")
    assert not Manifest(tmp_path).candidate_valid("S001:c1", "other-hash")
