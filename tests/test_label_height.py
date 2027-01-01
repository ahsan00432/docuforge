"""Item 5 follow-up: labels must fit the box's HEIGHT, not only its width.

Urdu (Nastaliq) needs more vertical room than Latin at the same size. The cutaway labels used to be
fitted by width only, so 'پمپ کا خول' was refused at 9:16 and 1:1 with a raw GraphicsError. Labels now shrink
until they fit both, and anything still too big raises EngineError (never a raw error, never clipped text)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import engines as E, languages  # noqa: E402
from pipeline.errors import ValidationError  # noqa: F401,E402

SIZES = [(1920, 1080), (1080, 1920), (1080, 1080)]


def _cutaway(outside, inside, parts):
    return {"kind": "cutaway", "idea": "Inside the pump, the impeller pushes water outward.",
            "outside": outside, "inside": inside, "parts": parts}


@pytest.mark.parametrize("size", SIZES)
def test_urdu_cutaway_labels_fit_in_every_aspect(size):
    prof = languages.profile("ur")
    spec = _cutaway("پمپ کا خول", "امپیلر", ["داخلہ", "پنکھڑی"])
    for i in (0, 12, 24, 36, 47):
        E.render_frame(spec, i, 48, size, prof)          # must not raise


@pytest.mark.parametrize("size", SIZES)
def test_hindi_cutaway_labels_fit_in_every_aspect(size):
    prof = languages.profile("hi")
    spec = _cutaway("पंप का ढाँचा", "इम्पेलर", ["इनलेट", "वेन"])
    for i in (0, 24, 47):
        E.render_frame(spec, i, 48, size, prof)


def test_a_label_that_cannot_fit_is_refused_as_engine_error():
    prof = languages.profile("en")
    # part labels are drawn only after their reveal, so test a late frame
    spec = _cutaway("Pump housing", "Impeller", ["Extraordinarily" * 4, "Vane"])
    with pytest.raises(E.EngineError):
        E.render_frame(spec, 47, 48, (1080, 1920), prof)
