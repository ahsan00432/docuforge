"""Item 5: the Premiere project. One narration clip per line, labelled tracks, shot-named clips, bins (including
alternate takes), chapter markers, transitions and SRT. Structure is checked here; Premiere's import is NOT verified."""
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import stages as S  # noqa: E402
from pipeline import xml_export as X  # noqa: E402
from pipeline.state import Manifest  # noqa: E402

SR, FPS = S.SR, S.timing.FPS
TOTAL = 240
STARTS = {"L1": 24, "L2": 144}
DURS = {"L1": 2.0, "L2": 2.0}
SCRIPT = {"title": "The Lamp", "chapters": [{"id": "C1", "title": "One"}, {"id": "C2", "title": "Two"}],
          "lines": [{"id": "L1", "text": "a", "chapter": "C1"}, {"id": "L2", "text": "b", "chapter": "C2"}]}
SHOTS = [
    {"id": "S001", "kind": "silent", "chapter": "C1", "line_id": None, "start": 0, "end": 120, "len_frames": 120,
     "gen_frames": 145, "media_in": 12, "is_reconstruction": False, "visual_idea": "the lamp room, establishing"},
    {"id": "S002", "kind": "line", "chapter": "C2", "line_id": "L2", "start": 120, "end": 240, "len_frames": 120,
     "gen_frames": 145, "media_in": 12, "is_reconstruction": False, "visual_idea": "the beam crosses the sea"},
]


def _bundle(tmp_path, with_alternates=True):
    b = tmp_path / "project_bundle"
    for d in ("media/video/selected", "media/video/rejected", "media/audio/takes", "media/graphics", "media/audio/music",
              "media/audio/ambience"):
        (b / d).mkdir(parents=True, exist_ok=True)
    for s in SHOTS:
        (b / "media/video/selected" / f"{s['id']}.mp4").write_bytes(b"v")
    (b / "media/graphics/title_C1.png").write_bytes(b"p")
    (b / "media/graphics/title_C2.png").write_bytes(b"p")
    (b / "media/graphics/label_ai_reconstruction.png").write_bytes(b"p")
    for f in ("media/audio/narration_mix.wav", "media/audio/music/music_ducked.wav", "media/audio/ambience/ambience.wav",
              "media/audio/narration_lines/L1.wav", "media/audio/narration_lines/L2.wav"):
        (b / f).parent.mkdir(parents=True, exist_ok=True)
        (b / f).write_bytes(b"a")
    if with_alternates:
        (b / "media/video/rejected/S001_c1.mp4").write_bytes(b"alt")
        (b / "media/video/rejected/S001_c2.mp4").write_bytes(b"alt")
        (b / "media/audio/takes/L1_take1.wav").write_bytes(b"alt")
    return b


def _seq(tmp_path, with_alternates=True):
    b = _bundle(tmp_path, with_alternates)
    return b, S.build_sequence(b, SHOTS, STARTS, SCRIPT, DURS, TOTAL, size=(1920, 1080))


def test_each_line_has_its_own_narration_clip(tmp_path):
    _, seq = _seq(tmp_path)
    a1 = seq["audio"]["A1"]
    assert [c["id"] for c in a1] == ["a1_L1", "a1_L2"]
    assert [c["start"] for c in a1] == [STARTS["L1"], STARTS["L2"]]
    assert all(c["path"].name in ("L1.wav", "L2.wav") for c in a1)


def test_clips_are_named_for_their_shot_and_their_track(tmp_path):
    _, seq = _seq(tmp_path)
    assert seq["video"]["V1"][0]["name"].startswith("V1 · S001 · the lamp room")
    assert seq["video"]["V1"][1]["name"].startswith("V1 · S002 · the beam crosses the sea")
    assert all(c["name"].startswith("A1 · L") for c in seq["audio"]["A1"])
    assert all(c["name"].startswith("V2 · ") for c in seq["video"]["V2"])


def test_chapter_markers_sit_at_chapter_starts(tmp_path):
    b, seq = _seq(tmp_path)
    root = X.build_xml_tree(seq).getroot()
    markers = root.findall(".//sequence/marker")
    assert [m.findtext("name") for m in markers] == ["One", "Two"]
    assert [int(m.findtext("in")) for m in markers] == [0, 120]


def test_project_has_bins_and_the_alternate_takes_are_in_them(tmp_path):
    b, seq = _seq(tmp_path)
    root = X.build_xml_tree(seq).getroot()
    assert root.find("project") is not None and root.find("project/children/sequence") is not None
    bins = {bn.findtext("name"): bn for bn in root.findall("project/children/bin")}
    for name in ("Shots", "Titles and labels", "Narration lines", "Music and ambience", "Alternate takes"):
        assert name in bins, sorted(bins)
    alt = bins["Alternate takes"]
    alt_names = [c.findtext("name") for c in alt.iter("clip")]
    assert any("S001_c1" in n for n in alt_names) and any("S001_c2" in n for n in alt_names)
    assert any("L1_take1" in n for n in alt_names)


def test_the_timeline_with_bins_still_validates(tmp_path):
    b, seq = _seq(tmp_path)
    out = b / "premiere" / "timeline.xml"
    X.write_timeline(seq, out)
    assert X.validate_timeline(out, seq, TOTAL)


def test_narration_line_files_are_exact_slices_of_the_mix(tmp_path):
    cfg = {"min_bytes": {"wav": 1000}, "tts": {"min_rms": 0.005},
           "transitions": {"dissolve_sec": 0.5, "dip_sec": 1.0, "fade_sec": 1.0}}
    b = tmp_path / "project_bundle"
    (b / "media/audio/narration").mkdir(parents=True)
    t = np.arange(int(2.0 * SR)) / SR
    for lid, amp in (("L1", 0.31), ("L2", 0.12)):
        sf.write(b / "media/audio/narration" / f"{lid}.wav", (amp * np.sin(2 * np.pi * 180 * t)).astype(np.float32),
                 SR, subtype="FLOAT")
    ctx = S.Ctx(bundle=b, temp=tmp_path / "temp", cfg=cfg, manifest=Manifest(b), fixtures=ROOT / "fixtures",
                dry_run=True, auto_approve=True, log=lambda *_: None)
    S.s08_sound(ctx, STARTS, TOTAL, DURS)
    mix, _ = sf.read(b / "media/audio/narration_mix.wav", dtype="float32")
    for lid, start in STARTS.items():
        line, _ = sf.read(b / "media/audio/narration_lines" / f"{lid}.wav", dtype="float32")
        want = mix[start * S.SPS:start * S.SPS + len(line)]
        assert len(line) > 0 and np.max(np.abs(line - want)) < 1e-6, lid


def test_alternate_narration_takes_go_in_the_takes_folder(tmp_path):
    """The stub recogniser fails attempt 1 for L03, so the unchosen take must be kept as an alternate."""
    tts = {"max_attempts": 5, "seed_step": 17, "max_wer": 0.15, "min_rms": 0.005, "max_peak": 0.99}
    speech = "Every night a light turns over the water."
    kept = []
    _, rec = S.best_take("L03", speech, 2, tts, 1000, "en", keep=kept)
    assert len(kept) == len(rec["attempts"]) >= 2
    assert [a for a, _ in kept] == [x["attempt"] for x in rec["attempts"]]

    class Ctx:
        def p(self, *parts):
            return tmp_path.joinpath(*parts)

    S.takes_alternates(Ctx(), "L03", kept, rec)
    written = sorted(f.name for f in (tmp_path / "media/audio/takes").glob("L03_take*.wav"))
    chosen = [x["attempt"] for x in rec["attempts"] if x["seed"] == rec["chosen_seed"]][0]
    assert f"L03_take{chosen}.wav" not in written
    assert written == sorted(f"L03_take{x['attempt']}.wav" for x in rec["attempts"] if x["seed"] != rec["chosen_seed"])
