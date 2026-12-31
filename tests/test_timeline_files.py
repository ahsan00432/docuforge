"""Item 3: a media file referenced by several clips has one duration in timeline.xml.

"""
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import stages as S, xml_export  # noqa: E402
from pipeline.errors import ValidationError  # noqa: E402

SCRIPT = {"title": "T", "chapters": [{"id": "C1", "title": "A"}],
          "lines": [{"id": "L1", "chapter": "C1", "text": "one"}, {"id": "L2", "chapter": "C1", "text": "two"}]}


def _shot(sid, kind, line, start, length, recon):
    return {"id": sid, "kind": kind, "chapter": "C1", "line_id": line, "start": start, "end": start + length,
            "len_frames": length, "gen_frames": length + 25, "is_reconstruction": recon}


SHOTS = [_shot("S001", "silent", None, 0, 72, False),
         _shot("S002", "line", "L1", 72, 30, True),     # reconstruction shots of three different lengths
         _shot("S003", "line", "L2", 102, 48, True),
         _shot("S004", "line", "L2", 150, 72, True),
         _shot("S005", "silent", None, 222, 72, False)]
STARTS = {"L1": 72, "L2": 102}
DURS = {"L1": 30 / 24, "L2": 2.0}
TOTAL = 294


def _write(tmp_path, seq):
    return xml_export.write_timeline(seq, tmp_path / "timeline.xml")


def test_label_file_has_one_duration_everywhere(tmp_path):
    seq = S.build_sequence(tmp_path / "project_bundle", SHOTS, STARTS, SCRIPT, DURS, TOTAL)
    root = ET.parse(_write(tmp_path, seq)).getroot()
    durations = {}
    for f in root.iter("file"):
        durations.setdefault(f.get("id"), set()).add(f.findtext("duration"))
    assert durations["file_label"] and len(durations["file_label"]) == 1, durations["file_label"]
    label_clips = [c for c in root.iter("clipitem") if c.findtext("file/name") == "label_ai_reconstruction.png"]
    assert len(label_clips) == 3
    for c in label_clips:   # each clip shows its own length from the start of the one shared file
        assert int(c.findtext("out")) - int(c.findtext("in")) == int(c.findtext("end")) - int(c.findtext("start"))


def test_every_file_id_has_one_duration_in_the_sequence(tmp_path):
    seq = S.build_sequence(tmp_path / "project_bundle", SHOTS, STARTS, SCRIPT, DURS, TOTAL)
    root = ET.parse(_write(tmp_path, seq)).getroot()
    seen = {}
    for f in root.iter("file"):
        seen.setdefault(f.get("id"), set()).add(f.findtext("duration"))
    conflicts = {k: v for k, v in seen.items() if len(v) > 1}
    assert not conflicts, conflicts


def test_validator_refuses_a_file_with_two_durations(tmp_path):
    media = tmp_path / "label.png"
    media.write_bytes(b"x" * 600)
    clip = lambda i, s, e, m: {"id": f"c{i}", "name": "label", "start": s, "end": e, "in": 0, "out": e - s,
                               "media_frames": m, "path": media, "file_id": "file_label"}
    seq = {"name": "t", "total_frames": 72, "video": {"V2": [clip(1, 0, 30, 30), clip(2, 30, 72, 48)]},
           "audio": {}}
    p = _write(tmp_path, seq)
    with pytest.raises(ValidationError, match="file_label"):
        xml_export.validate_timeline(p, seq, 72)
