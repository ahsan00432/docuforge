"""Bug 9: chapter title cards are transparent PNGs, so footage under them stays visible."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import qa, stages as S  # noqa: E402


def _title(tmp_path):
    out = tmp_path / "title.png"
    S.render_title({"id": "C1", "title": "The Build"}, "The Lamp on the Headland", out)
    return out


def test_title_is_rgba_with_transparent_background(tmp_path):
    out = _title(tmp_path)
    im = Image.open(out)
    assert im.mode == "RGBA", f"title must carry an alpha channel, got {im.mode}"
    a = np.asarray(im)[..., 3]
    assert a[0, 0] == 0 and a[0, -1] == 0 and a[-1, 0] == 0 and a[-1, -1] == 0, "corners must be transparent"


def test_title_text_is_opaque_and_most_of_frame_is_transparent(tmp_path):
    a = np.asarray(Image.open(_title(tmp_path)))[..., 3]
    assert (a > 200).any(), "the title text must be opaque"
    assert (a == 0).mean() > 0.8, "a title card must not cover the footage underneath"


def test_title_passes_png_validation(tmp_path):
    assert qa.validate_png(_title(tmp_path))


def test_fully_transparent_png_is_still_rejected(tmp_path):
    p = tmp_path / "empty.png"
    Image.new("RGBA", (1920, 1080), (0, 0, 0, 0)).save(p)
    assert not qa.validate_png(p)
