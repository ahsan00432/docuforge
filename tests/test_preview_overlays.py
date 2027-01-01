"""Item 2: titles and AI labels on preview.mp4.

Checked by pixels, not by the filter string: a title PNG placed over a clip shows in the preview frames it covers
and is gone after it; the label is drawn over reconstruction shots only."""
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import stages as S  # noqa: E402
from pipeline.resources import find_bin  # noqa: E402

FPS = 24
W, H = 320, 180


def _solid_clip(ffmpeg, path, color, frames):
    subprocess.run([ffmpeg, "-v", "error", "-y", "-f", "lavfi", "-i", f"color=c={color}:s={W}x{H}:r={FPS}",
                    "-frames:v", str(frames), "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


def _white_box_png(path):
    """A transparent frame with one opaque white box in the middle (stands in for a title card)."""
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(im).rectangle((100, 60, 220, 120), fill=(255, 255, 255, 255))
    im.save(path, format="PNG")
    return path


def _frame(ffmpeg, video, index, out_png):
    subprocess.run([ffmpeg, "-v", "error", "-y", "-i", str(video), "-vf", f"select=eq(n\\,{index})",
                    "-frames:v", "1", str(out_png)], check=True)
    return np.asarray(Image.open(out_png).convert("RGB")).astype(int)


def _white_pixels(arr):
    return int(np.sum(np.all(arr > 235, axis=2)))


def test_a_title_shows_over_its_frames_and_not_after(tmp_path):
    ffmpeg = find_bin("ffmpeg")
    a = _solid_clip(ffmpeg, tmp_path / "a.mp4", "red", 60)    # 6 frames of head handle, 48 shot, 6 tail
    b = _solid_clip(ffmpeg, tmp_path / "b.mp4", "blue", 60)
    silent = tmp_path / "silent.wav"
    import soundfile as sf
    sf.write(silent, np.zeros(int(4 * 48000), dtype="float32"), 48000, subtype="FLOAT")
    shots = [{"id": "S001", "start": 0, "end": 48, "len_frames": 48, "media_in": 6, "gen_frames": 60},
             {"id": "S002", "start": 48, "end": 96, "len_frames": 48, "media_in": 6, "gen_frames": 60}]
    trans = [{"kind": "dissolve", "frames": 8, "cut": 48}]   # one per cut; centred on frame 48
    title = _white_box_png(tmp_path / "title.png")
    out = tmp_path / "preview.mp4"
    S.build_preview(ffmpeg, shots, trans, 0, [a, b], silent, out, 96, tmp_path / "work",
                    size=(W, H), overlays=[(title, 0, 24)])
    shown = _frame(ffmpeg, out, 5, tmp_path / "f5.png")
    later = _frame(ffmpeg, out, 40, tmp_path / "f40.png")
    assert _white_pixels(shown) > 500, "the title should be visible over its frames"
    assert _white_pixels(later) < 50, "the title should be gone after its frames"


def test_preview_overlays_are_the_chapter_titles_and_reconstruction_labels():
    shots = [
        {"id": "S001", "kind": "silent", "chapter": "C1", "start": 0, "end": 72, "is_reconstruction": False},
        {"id": "S002", "kind": "line", "chapter": "C1", "start": 72, "end": 144, "is_reconstruction": True},
        {"id": "S003", "kind": "line", "chapter": "C2", "start": 144, "end": 216, "is_reconstruction": False},
    ]
    script = {"chapters": [{"id": "C1", "title": "One"}, {"id": "C2", "title": "Two"}]}
    got = S.preview_overlays(Path("/b"), shots, script)
    names = [(Path(p).name, a, b) for p, a, b in got]
    assert ("title_C1.png", 0, 48) in names
    assert ("title_C2.png", 144, 192) in names
    assert ("label_ai_reconstruction.png", 72, 144) in names
    assert len(names) == 3
