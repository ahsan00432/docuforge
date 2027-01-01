"""Item 4: the cutaway draws a sectioned housing with moving parts and leader lines.

Checked on the layout (where the casing, the pipe, the labels and the leader ends are) and on the pixels
(the hatched cut wall is drawn, the impeller turns between frames)."""
import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import engines as E  # noqa: E402
from pipeline import languages  # noqa: E402

SIZES = [(1920, 1080), (1080, 1920), (1080, 1080)]
SPEC = E.validate_spec({"kind": "cutaway", "idea": "Inside a pump housing.", "outside": "Pump housing",
                        "inside": "Impeller", "parts": ["Inlet", "Vane"]})


def _inside_box(pt, box):
    return box[0] <= pt[0] <= box[2] and box[1] <= pt[1] <= box[3]


def _seg_points(a, b, n=60):
    return [(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n) for i in range(n + 1)]


def _boxes_overlap(a, b):
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


@pytest.mark.parametrize("size", SIZES)
def test_labels_stay_inside_their_panels_and_do_not_overlap(size):
    lay = E._cutaway_layout(*size)
    labels = [lay["title_box"], lay["inlet"]["label_box"], lay["vane"]["label_box"], lay["outside_box"]]
    panels = [lay["first"], lay["second"]]
    for box in labels:
        assert any(box[0] >= p[0] and box[1] >= p[1] and box[2] <= p[2] and box[3] <= p[3] for p in panels), box
    for i, a in enumerate(labels):
        for b in labels[i + 1:]:
            assert not _boxes_overlap(a, b), (a, b)


@pytest.mark.parametrize("size", SIZES)
def test_the_casing_is_inside_the_inside_panel(size):
    lay = E._cutaway_layout(*size)
    x0, y0, x1, y1 = lay["second"]
    cx, cy = lay["centre"]
    R = lay["R"]
    assert x0 <= cx - R and cx + R <= x1 and y0 <= cy - R and cy + R <= y1


@pytest.mark.parametrize("size", SIZES)
def test_inlet_leader_ends_on_the_inlet_pipe(size):
    lay = E._cutaway_layout(*size)
    px0, py0, px1, py1 = lay["pipe"]
    ax, ay = lay["inlet"]["anchor"]
    assert px0 <= ax <= px1 and py0 <= ay <= py1


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("t", [0.0, 0.3, 0.77])
def test_vane_leader_ends_on_the_moving_vane(size, t):
    lay = E._cutaway_layout(*size)
    cx, cy = lay["centre"]
    ax, ay = E._vane_anchor(lay, t)
    assert ((ax - cx) ** 2 + (ay - cy) ** 2) ** 0.5 <= lay["R"] * 0.75   # on the impeller, inside the casing


@pytest.mark.parametrize("size", SIZES)
def test_leader_lines_do_not_cross_other_labels(size):
    lay = E._cutaway_layout(*size)
    all_labels = [lay["title_box"], lay["inlet"]["label_box"], lay["vane"]["label_box"], lay["outside_box"]]
    for name, leader in (("inlet", lay["inlet"]), ("vane", lay["vane"])):
        for t in (0.0, 0.5):
            anchor = lay["inlet"]["anchor"] if name == "inlet" else E._vane_anchor(lay, t)
            start = E._nearest_point(leader["label_box"], anchor)
            for pt in _seg_points(start, anchor)[1:]:
                for box in all_labels:
                    if box is leader["label_box"]:
                        continue
                    assert not _inside_box(pt, box), (name, t, pt, box)


@pytest.mark.parametrize("size", SIZES)
def test_the_cut_wall_is_hatched_and_the_impeller_turns(size):
    prof = languages.profile("en")
    a = E.render_frame(SPEC, 0, 48, size, prof)
    b = E.render_frame(SPEC, 24, 48, size, prof)
    lay = E._cutaway_layout(*size)
    cx, cy = lay["centre"]
    R = lay["R"]
    # hatch colour appears inside the casing wall ring
    hatch = (200, 180, 120)
    ring_hits = 0
    for x in range(int(cx - R), int(cx + R), 3):
        for y in range(int(cy - R), int(cy + R), 3):
            r = ((x - cx) ** 2 + (y - cy) ** 2) ** 0.5
            if 0.86 * R < r < 0.97 * R and a.getpixel((x, y))[:3] == hatch:
                ring_hits += 1
    assert ring_hits > 20
    # the impeller region changes between the two moments
    box = (int(cx - 0.6 * R), int(cy - 0.6 * R), int(cx + 0.6 * R), int(cy + 0.6 * R))
    assert a.crop(box).tobytes() != b.crop(box).tobytes()


def test_the_outside_view_is_the_same_casing_without_the_cut():
    prof = languages.profile("en")
    im = E.render_frame(SPEC, 10, 48, (1920, 1080), prof)
    lay = E._cutaway_layout(1920, 1080)
    x0, y0, x1, y1 = lay["first"]
    wall = im.crop((int(x0), int(y0), int(x1), int(y1)))
    hatch = (200, 180, 120)
    assert all(wall.getpixel((x, y))[:3] != hatch for x in range(0, wall.width, 7)
               for y in range(0, wall.height, 7)), "the outside view must not show the cut"
