"""Item 4: cross dissolves, dip to black and fades, with enough clip handles.

Pixel tests decode the real preview (ffmpeg): white, red and blue shots, a dissolve inside chapter 1 and a
dip to black between chapters, so the transitions are checked on frames, not only in the plan.
"""
import math
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import stages as S, timing, xml_export  # noqa: E402
from pipeline.errors import ValidationError  # noqa: E402
from pipeline.resources import find_bin  # noqa: E402

FPS = 24
HANDLE = 12                       # 0.5 s at 24 fps
DISSOLVE, DIP, FADE = 12, 24, 24  # frames: 0.5 s, 1.0 s, 1.0 s


def _shots():
    base = {"kind": "line", "line_id": None, "is_reconstruction": False, "type": "medium", "camera_move": "still",
            "visual_idea": "", "seed": 1}
    rows = [("S001", "C1", 0, 48), ("S002", "C1", 48, 48), ("S003", "C2", 96, 48)]
    return [dict(base, id=i, chapter=c, start=s, end=s + n, len_frames=n, media_in=HANDLE,
                 gen_frames=timing.gen_frames(n, FPS, HANDLE / FPS)) for i, c, s, n in rows]


def _transitions():
    return timing.transitions(_shots(), dissolve_sec=DISSOLVE / FPS, dip_sec=DIP / FPS)


# ---------- plan rules ----------
@pytest.mark.parametrize("n", [24, 48, 72, 96])
def test_media_covers_a_handle_before_and_after_each_shot(n):
    g = timing.gen_frames(n, FPS, HANDLE / FPS)
    assert (g - 1) % 4 == 0
    assert g >= n + 2 * HANDLE


def test_dissolve_inside_a_chapter_and_dip_between_chapters():
    tr = _transitions()
    assert [(t["kind"], t["cut"], t["frames"]) for t in tr] == [("dissolve", 48, DISSOLVE), ("dip", 96, DIP)]


def test_handle_must_cover_half_of_the_longest_transition():
    with pytest.raises(ValidationError, match="handle"):
        timing.check_handles(handle_frames=11, transitions=_transitions())
    timing.check_handles(handle_frames=12, transitions=_transitions())


def test_shot_must_be_at_least_as_long_as_the_longest_transition():
    short = [dict(s, len_frames=20, end=s["start"] + 20) for s in _shots()]
    with pytest.raises(ValidationError, match="shorter"):
        timing.check_shot_lengths(short, _transitions())


# ---------- timeline ----------
def _sequence(tmp_path, transitions=None, fade=FADE):
    b = tmp_path / "project_bundle"
    for s in _shots():
        p = b / "media/video/selected" / f"{s['id']}.mp4"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x" * 600)
    script = {"title": "T", "chapters": [{"id": "C1", "title": "A"}, {"id": "C2", "title": "B"}],
              "lines": [{"id": "L1", "chapter": "C1", "text": "one"}]}
    durations = {"L1": 1.0}
    return S.build_sequence(b, _shots(), {"L1": 0}, script, durations, 144,
                            transitions=_transitions() if transitions is None else transitions, fade_frames=fade)


def test_timeline_has_a_transition_item_for_each_cut_and_each_fade(tmp_path):
    seq = _sequence(tmp_path)
    p = xml_export.write_timeline(seq, tmp_path / "timeline.xml")
    root = ET.parse(p).getroot()
    items = list(root.iter("transitionitem"))
    names = sorted(i.findtext("effect/name") for i in items)
    # one cross dissolve (inside chapter 1), and dips: one between chapters plus a fade in and a fade out
    assert names.count("Cross Dissolve") == 1 and names.count("Dip to Black") == 3
    assert len(items) == 2 + 2


def test_clips_have_media_past_each_cut(tmp_path):
    seq = _sequence(tmp_path)
    clips = seq["video"]["V1"]
    assert clips[0]["in"] == HANDLE and clips[1]["in"] == HANDLE
    for c in [c for tr in seq["video"].values() for c in tr] + [c for tr in seq["audio"].values() for c in tr]:
        Path(c["path"]).parent.mkdir(parents=True, exist_ok=True)
        if not Path(c["path"]).exists():
            Path(c["path"]).write_bytes(b"x" * 600)   # the validator checks files exist; content is not read
    xml_export.validate_timeline(xml_export.write_timeline(seq, tmp_path / "t.xml"), seq, 144)


def test_validator_refuses_a_transition_without_handle(tmp_path):
    seq = _sequence(tmp_path)
    seq["video"]["V1"][1]["in"] = 0          # the second clip has no media before its cut
    seq["video"]["V1"][1]["out"] = 48
    p = xml_export.write_timeline(seq, tmp_path / "t.xml")
    with pytest.raises(ValidationError, match="handle"):
        xml_export.validate_timeline(p, seq, 144)


# ---------- preview pixels ----------
def _solid(path, rgb, frames):
    cmd = [find_bin("ffmpeg"), "-v", "error", "-y", "-f", "lavfi", "-i",
           f"color=c=0x{rgb:06x}:s=1920x1080:r={FPS}", "-frames:v", str(frames), "-c:v", "libx264",
           "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", str(path)]
    subprocess.run(cmd, check=True, capture_output=True)


def _frame(path, index):
    cmd = [find_bin("ffmpeg"), "-v", "error", "-i", str(path), "-vf", f"select=eq(n\\,{index}),scale=8:4",
           "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    out = subprocess.run(cmd, check=True, capture_output=True).stdout
    return np.frombuffer(out, np.uint8).reshape(4, 8, 3).astype(float).mean(axis=(0, 1))


@pytest.fixture(scope="module")
def preview(tmp_path_factory):
    d = tmp_path_factory.mktemp("preview")
    shots = _shots()
    colours = [0xFFFFFF, 0xFF0000, 0x0000FF]
    clips = []
    for s, c in zip(shots, colours):
        p = d / f"{s['id']}.mp4"
        _solid(p, c, s["gen_frames"])
        clips.append(p)
    audio = d / "silence.wav"
    sf.write(audio, np.zeros(int(144 / FPS * 48000)), 48000, subtype="FLOAT")
    out = d / "preview.mp4"
    S.build_preview(find_bin("ffmpeg"), shots, _transitions(), 0, clips, audio, out, 144, d / "parts")
    return out


def test_preview_has_the_planned_number_of_frames(preview):
    cmd = [find_bin("ffprobe"), "-v", "error", "-count_frames", "-select_streams", "v:0",
           "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(preview)]
    assert int(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()) == 144


def test_dissolve_blends_white_into_red_at_the_cut(preview):
    before, mid, after = _frame(preview, 30), _frame(preview, 48), _frame(preview, 66)
    assert before[0] > 240 and before[1] > 240        # still white
    assert after[0] > 240 and after[1] < 30           # red
    assert 90 < mid[1] < 170 and 90 < mid[2] < 170    # about half and half at the cut


def test_dip_goes_through_black_between_chapters(preview):
    assert _frame(preview, 84)[0] > 200               # still red before the dip starts
    centre = _frame(preview, 96)
    assert centre.max() < 30                          # black at the cut
    assert _frame(preview, 120)[2] > 200              # blue afterwards


def test_fade_in_starts_from_black(tmp_path):
    seq = _sequence(tmp_path, fade=FADE)
    edge = [t for t in seq["transitions"] if t["alignment"] == "start-black"]
    assert len(edge) == 1 and (edge[0]["start"], edge[0]["end"]) == (0, FADE)


def test_preview_fades_in_from_black_and_out_to_black(tmp_path):
    d = tmp_path
    shots = _shots()
    clips = []
    for s, c in zip(shots, [0xFFFFFF, 0xFF0000, 0x0000FF]):
        p = d / f"{s['id']}.mp4"
        _solid(p, c, s["gen_frames"])
        clips.append(p)
    audio = d / "silence.wav"
    sf.write(audio, np.zeros(int(144 / FPS * 48000)), 48000, subtype="FLOAT")
    out = d / "preview.mp4"
    S.build_preview(find_bin("ffmpeg"), shots, _transitions(), FADE, clips, audio, out, 144, d / "parts")
    assert _frame(out, 0).max() < 15                      # black at the first frame
    assert _frame(out, 12)[0] > 60 and _frame(out, 12)[0] < 200   # part way up from black
    assert _frame(out, 40)[1] < 1 or _frame(out, 40)[0] > 240     # full colour (white) well after the fade
    assert _frame(out, 143).max() < 15                    # black at the last frame
