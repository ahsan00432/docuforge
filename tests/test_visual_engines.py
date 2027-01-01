"""Item 4: code-drawn explainer animations (flow, cycle, cutaway, compare) from JSON specs.

Rules under test: one idea per scene, plain short labels, at most 5 labels, no Blender or AI kinds,
frames at the requested size, labels that fit (or an error), and a real ffmpeg render of the clip."""
import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import engines as E  # noqa: E402
from pipeline import languages, qa  # noqa: E402
from pipeline.resources import find_bin  # noqa: E402

SIZES = [(1920, 1080), (1080, 1920), (1080, 1080)]


def flow():
    return {"kind": "flow", "idea": "Water leaves the pump under pressure.",
            "stages": ["Intake", "Pump", "Outlet"]}


def cycle():
    return {"kind": "cycle", "idea": "Heat moves round a closed loop.",
            "stages": ["Evaporate", "Condense", "Fall", "Flow back"]}


def cutaway():
    return {"kind": "cutaway", "idea": "Inside a pump housing.",
            "outside": "Pump housing", "inside": "Impeller", "parts": ["Inlet", "Vane"]}


def compare():
    return {"kind": "compare", "idea": "Two ways to lift water.",
            "left": "Piston", "right": "Centrifugal",
            "left_points": ["Pulses"], "right_points": ["Steady flow"]}


ALL = [flow, cycle, cutaway, compare]


@pytest.mark.parametrize("make", ALL)
def test_each_kind_is_accepted(make):
    spec = E.validate_spec(make())
    assert spec["kind"] in E.KINDS


@pytest.mark.parametrize("bad_kind", ["blender", "ai", "video", "", "Flow"])
def test_unknown_kinds_are_refused(bad_kind):
    spec = dict(flow(), kind=bad_kind)
    with pytest.raises(E.EngineError):
        E.validate_spec(spec)


def test_more_than_five_labels_is_refused():
    spec = dict(flow(), stages=["One", "Two", "Three", "Four", "Five", "Six"])
    with pytest.raises(E.EngineError, match="at most 5 labels"):
        E.validate_spec(spec)


def test_five_labels_is_allowed():
    spec = E.validate_spec(dict(flow(), stages=["A", "B", "C", "D", "E"]))
    assert len(spec["stages"]) == 5


def test_label_longer_than_four_words_is_refused():
    spec = dict(flow(), stages=["Water leaves the pump now", "Pump", "Outlet"])
    with pytest.raises(E.EngineError, match="4 words"):
        E.validate_spec(spec)


def test_two_ideas_in_one_scene_is_refused():
    spec = dict(flow(), idea="Water leaves the pump. Pressure builds in the pipe.")
    with pytest.raises(E.EngineError, match="one idea"):
        E.validate_spec(spec)


def test_missing_idea_is_refused():
    spec = flow()
    del spec["idea"]
    with pytest.raises(E.EngineError, match="idea"):
        E.validate_spec(spec)


def test_flow_needs_two_to_five_stages():
    with pytest.raises(E.EngineError):
        E.validate_spec(dict(flow(), stages=["Only"]))


def test_cycle_needs_three_to_five_stages():
    with pytest.raises(E.EngineError):
        E.validate_spec(dict(cycle(), stages=["A", "B"]))


def test_compare_allows_at_most_two_points_per_side():
    spec = dict(compare(), left_points=["a", "b", "c"], right_points=[])   # 5 labels: the count rule passes
    with pytest.raises(E.EngineError, match="2 points"):
        E.validate_spec(spec)


def test_compare_needs_both_sides():
    spec = compare()
    del spec["right"]
    with pytest.raises(E.EngineError):
        E.validate_spec(spec)


def test_cutaway_needs_outside_and_inside():
    spec = cutaway()
    del spec["inside"]
    with pytest.raises(E.EngineError):
        E.validate_spec(spec)


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("make", ALL)
def test_frames_are_the_requested_size_for_every_aspect(make, size):
    spec = E.validate_spec(make())
    prof = languages.profile("en")
    for t in (0, 12, 23):
        im = E.render_frame(spec, t, 24, size, prof)
        assert isinstance(im, Image.Image)
        assert im.size == size


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("n", [3, 4, 5])
def test_cycle_stage_boxes_stay_inside_the_frame(n, size):
    w, h = size
    pos, box_w, box_h, _, _ = E._cycle_layout(n, w, h)
    for x, y in pos:
        assert x - box_w / 2 >= 0 and x + box_w / 2 <= w, (x, box_w, w)
        assert y - box_h / 2 >= 0 and y + box_h / 2 <= h, (y, box_h, h)


def test_rendering_is_deterministic():
    spec = E.validate_spec(flow())
    prof = languages.profile("en")
    a = E.render_frame(spec, 10, 24, (1920, 1080), prof).tobytes()
    b = E.render_frame(spec, 10, 24, (1920, 1080), prof).tobytes()
    assert a == b


def test_animation_moves():
    spec = E.validate_spec(flow())
    prof = languages.profile("en")
    first = E.render_frame(spec, 0, 48, (1920, 1080), prof).tobytes()
    later = E.render_frame(spec, 40, 48, (1920, 1080), prof).tobytes()
    assert first != later


@pytest.mark.parametrize("lang", ["hi", "ur"])
def test_labels_in_hindi_and_urdu_draw_with_their_fonts(lang):
    spec = E.validate_spec({"kind": "flow", "idea": "Pani upar jata hai.", "stages": ["Inlet", "Pump", "Outlet"]})
    im = E.render_frame(spec, 30, 48, (1080, 1920), languages.profile(lang))
    assert im.size == (1080, 1920)


def test_long_label_shrinks_or_is_refused_never_clipped():
    """A label is drawn whole or the scene is refused. On a tall frame one long word has no room even at 60%."""
    spec = E.validate_spec(dict(flow(), stages=["Extraordinarily", "Long", "Pressure"]))
    prof = languages.profile("en")
    im = E.render_frame(spec, 47, 48, (1920, 1080), prof)   # wide frame: it fits, must not raise
    assert im.size == (1920, 1080)
    with pytest.raises(E.EngineError, match="does not fit"):
        E.render_frame(spec, 47, 48, (1080, 1920), prof)


def test_clip_renders_with_exact_frames_and_size(tmp_path):
    out = tmp_path / "flow.mp4"
    E.render_clip(E.validate_spec(flow()), out, 24, (1080, 1920), "en", find_bin("ffmpeg"))
    assert qa.validate_video(out, expect_frames=24, expect_size=(1080, 1920))
