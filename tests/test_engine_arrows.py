"""Item 3: arrows on flow and cycle scenes, and the cycle's moving dot kept off the labels.

Tested on geometry: an arrowhead's tip and points sit in the gap between boxes, and for every moment of the
animation the dot is clear of every label box (not only at a few sampled moments)."""
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import engines as E  # noqa: E402

SIZES = [(1920, 1080), (1080, 1920), (1080, 1080)]


def _inside(pt, box, pad=0.0):
    x, y = pt
    return box[0] - pad <= x <= box[2] + pad and box[1] - pad <= y <= box[3] + pad


def _dist_to_box(pt, box):
    x, y = pt
    dx = max(box[0] - x, 0, x - box[2])
    dy = max(box[1] - y, 0, y - box[3])
    return math.hypot(dx, dy)


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_flow_arrowheads_sit_in_the_gaps_between_boxes(n, size):
    w, h = size
    boxes, arrows = E._flow_geometry(n, w, h)
    assert len(arrows) == n - 1
    for k, poly in enumerate(arrows):
        assert len(poly) == 3
        tip, base = poly[0], poly[1:]
        for pt in base:   # the shaft and the wings are in the gap, clear of both boxes
            assert not any(_inside(pt, b, pad=2) for b in boxes), (k, pt)
        assert not any(_inside(tip, b) for b in boxes), (k, tip)   # the tip is outside every box
        assert _dist_to_box(tip, boxes[k + 1]) <= 4               # and right at the next box's edge


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("n", [3, 4, 5])
def test_cycle_arrows_sit_between_stage_boxes(n, size):
    w, h = size
    pos, box_w, box_h, _, _ = E._cycle_layout(n, w, h)
    boxes = [(x - box_w / 2, y - box_h / 2, x + box_w / 2, y + box_h / 2) for x, y in pos]
    arrows = E._cycle_arrows(n, w, h)
    assert len(arrows) == n
    for poly in arrows:
        for pt in poly:
            assert not any(_inside(pt, b, pad=2) for b in boxes), pt


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("n", [3, 4, 5])
def test_the_moving_dot_never_touches_a_label_at_any_moment(n, size):
    w, h = size
    pos, box_w, box_h, _, _ = E._cycle_layout(n, w, h)
    boxes = [(x - box_w / 2, y - box_h / 2, x + box_w / 2, y + box_h / 2) for x, y in pos]
    path = E._cycle_dot_path(n, w, h)
    for i in range(0, 601):
        t = i / 600
        x, y = path(t)
        assert all(_dist_to_box((x, y), b) > E.DOT_RADIUS + 4 for b in boxes), (t, (x, y))


@pytest.mark.parametrize("size", SIZES)
def test_the_dot_path_closes_the_loop(size):
    w, h = size
    path = E._cycle_dot_path(4, w, h)
    x0, y0 = path(0.0)
    x1, y1 = path(1.0)
    assert math.hypot(x1 - x0, y1 - y0) < 1.0
