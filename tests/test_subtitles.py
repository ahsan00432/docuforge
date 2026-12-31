"""Item 5: subtitles are at most 2 lines of 42 characters; no words lost; cues cover each line's time."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import xml_export  # noqa: E402
from pipeline.errors import ValidationError  # noqa: E402

LONG = ("The lighthouse was built in 1868 on a rocky headland, and for more than a century its lamp "
        "turned every night over a harbour that most of the town could no longer see from its windows.")


def _sample_lines():
    script = json.loads((ROOT / "fixtures" / "sample_script.json").read_text(encoding="utf-8"))
    return [(0, 100 + i, ln["text"]) for i, ln in enumerate(script["lines"])]


@pytest.mark.parametrize("subs", [_sample_lines(), [(0, 240, LONG)]], ids=["fixture", "long"])
def test_each_cue_is_at_most_two_lines_of_42_characters(subs):
    for start, end, lines in xml_export.wrap_cues(subs):
        assert 1 <= len(lines) <= 2, lines
        assert all(len(line) <= 42 for line in lines), lines


def test_no_words_are_lost_or_changed():
    cues = xml_export.wrap_cues([(0, 240, LONG)])
    words = " ".join(" ".join(lines) for _, _, lines in cues).split()
    assert words == LONG.split()


def test_cues_are_in_order_and_cover_the_line_without_gaps():
    cues = xml_export.wrap_cues([(10, 250, LONG)])
    assert cues[0][0] == 10 and cues[-1][1] == 250
    for (s1, e1, _), (s2, e2, _) in zip(cues, cues[1:]):
        assert e1 == s2 and s1 < e1


def test_a_word_longer_than_the_width_is_refused():
    with pytest.raises(ValidationError, match="42"):
        xml_export.wrap_cues([(0, 48, "x" * 50)])


def test_srt_file_contains_only_wrapped_lines(tmp_path):
    p = xml_export.write_srt([(0, 240, LONG)], tmp_path / "subs.srt")
    blocks = [b for b in p.read_text(encoding="utf-8").split("\n\n") if b.strip()]
    assert blocks, "no cues written"
    for block in blocks:
        text_lines = block.split("\n")[2:]
        assert 1 <= len(text_lines) <= 2
        assert all(len(t) <= 42 for t in text_lines), text_lines
