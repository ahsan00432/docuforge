"""FCP 7 XML (xmeml v5) timeline for Premiere Pro 2024, plus SRT (spec section 11).

Every position is an integer frame at timebase 24, ntsc FALSE.
V1 selected clips | V2 graphics | A1 narration | A2 ambience | A4 music (ducked).
"""
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import quote, unquote, urlparse

from .errors import ValidationError
from .timing import FPS, srt_time


def path_uri(p) -> str:
    return "file://localhost" + quote(str(Path(p).resolve()))


def _sub(parent, tag, text=None, **attrs):
    el = ET.SubElement(parent, tag, {k: str(v) for k, v in attrs.items()})
    if text is not None:
        el.text = str(text)
    return el


def _rate(parent):
    r = _sub(parent, "rate")
    _sub(r, "timebase", FPS)
    _sub(r, "ntsc", "FALSE")


def _clip(track, clip, kind):
    ci = _sub(track, "clipitem", id=clip["id"])
    _sub(ci, "name", clip["name"])
    _sub(ci, "enabled", "TRUE")
    _sub(ci, "duration", clip["media_frames"])
    _rate(ci)
    _sub(ci, "start", clip["start"])
    _sub(ci, "end", clip["end"])
    _sub(ci, "in", clip["in"])
    _sub(ci, "out", clip["out"])
    f = _sub(ci, "file", id=clip["file_id"])
    _sub(f, "name", Path(clip["path"]).name)
    _sub(f, "pathurl", path_uri(clip["path"]))
    _rate(f)
    _sub(f, "duration", clip["media_frames"])
    if kind == "audio":
        st = _sub(ci, "sourcetrack")
        _sub(st, "mediatype", "audio")
        _sub(st, "trackindex", 1)
    return ci


def build_xml_tree(seq: dict) -> ET.ElementTree:
    """seq = {"name", "total_frames", "video": {"V1": [...], "V2": [...]},
              "audio": {"A1": [...], "A2": [...], "A4": [...]}}; clip = {id,name,start,end,in,out,path,media_frames,file_id}"""
    root = ET.Element("xmeml", version="5")
    s = _sub(root, "sequence", id="sequence-1")
    _sub(s, "name", seq["name"])
    _sub(s, "duration", seq["total_frames"])
    _rate(s)
    tc = _sub(s, "timecode")
    _rate(tc)
    _sub(tc, "string", "01:00:00:00")
    _sub(tc, "frame", 86400)
    _sub(tc, "displayformat", "NDF")
    media = _sub(s, "media")

    v = _sub(media, "video")
    fmt = _sub(v, "format")
    sc = _sub(fmt, "samplecharacteristics")
    _rate(sc)
    _sub(sc, "width", 1920)
    _sub(sc, "height", 1080)
    _sub(sc, "pixelaspectratio", "square")
    for name in sorted(seq["video"]):
        track = _sub(v, "track")
        for clip in seq["video"][name]:
            _clip(track, clip, "video")

    a = _sub(media, "audio")
    afmt = _sub(a, "format")
    asc = _sub(afmt, "samplecharacteristics")
    _sub(asc, "depth", 16)
    _sub(asc, "samplerate", 48000)
    for name in sorted(seq["audio"]):
        track = _sub(a, "track")
        for clip in seq["audio"][name]:
            _clip(track, clip, "audio")
    return ET.ElementTree(root)


def write_timeline(seq: dict, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tree = build_xml_tree(seq)
    ET.indent(tree, space="  ")
    tmp = path.with_name(path.name + ".tmp")
    tree.write(tmp, encoding="UTF-8", xml_declaration=True)
    import os
    os.replace(tmp, path)
    return path


def validate_timeline(xml_path, seq: dict, expected_total_frames: int, tolerance: int = 1):
    """Checks: parses, every pathurl exists, no overlaps per track, in/out inside media,
    total duration matches the timing table (+-1 frame). Raises ValidationError on failure."""
    try:
        root = ET.parse(xml_path).getroot()
    except ET.ParseError as e:
        raise ValidationError(f"timeline XML does not parse: {e}")
    problems = []
    for track in root.iter("track"):
        spans = []
        for ci in track.findall("clipitem"):
            start, end = int(ci.findtext("start")), int(ci.findtext("end"))
            i, o = int(ci.findtext("in")), int(ci.findtext("out"))
            dur = int(ci.findtext("file/duration"))
            if end <= start or o <= i:
                problems.append(f"{ci.get('id')}: empty span")
            if o > dur:
                problems.append(f"{ci.get('id')}: out {o} beyond media length {dur}")
            if o - i != end - start:
                problems.append(f"{ci.get('id')}: in/out length differs from timeline length")
            spans.append((start, end, ci.get("id")))
        spans.sort()
        for (s1, e1, id1), (s2, e2, id2) in zip(spans, spans[1:]):
            if s2 < e1:
                problems.append(f"overlap on track: {id1} and {id2}")
    for ci in root.iter("pathurl"):
        p = unquote(urlparse(ci.text).path)
        if not Path(p).exists():
            problems.append(f"missing media: {p}")
    seq_dur = int(root.find("sequence/duration").text)
    if abs(seq_dur - expected_total_frames) > tolerance:
        problems.append(f"sequence duration {seq_dur} != timing total {expected_total_frames}")
    if problems:
        raise ValidationError("; ".join(problems[:20]))
    return True


def write_srt(subtitles, path):
    """subtitles: [(start_frame, end_frame, text)] sorted by start. UTF-8, SRT numbering from 1."""
    lines = []
    for i, (s, e, text) in enumerate(subtitles, 1):
        lines.append(str(i))
        lines.append(f"{srt_time(s)} --> {srt_time(e)}")
        lines.append(text)
        lines.append("")
    Path(path).write_text("\n".join(lines), encoding="utf-8")
    return Path(path)


FIX_PATHS_PY = '''"""fix_paths.py: rewrite media pathurls in timeline.xml after the bundle was moved.

Usage: python fix_paths.py /absolute/path/to/project_bundle
The bundle's original build root is read from project_manifest.json ("built_root").
"""
import json
import sys
from pathlib import Path
from urllib.parse import quote, unquote, urlparse
import xml.etree.ElementTree as ET

bundle = Path(sys.argv[1]).resolve()
manifest = json.loads((bundle / "project_manifest.json").read_text(encoding="utf-8"))
old_root = manifest["built_root"]
xml_path = bundle / "premiere" / "timeline.xml"
tree = ET.parse(xml_path)
changed = 0
for el in tree.getroot().iter("pathurl"):
    p = unquote(urlparse(el.text).path)
    if p.startswith(old_root):
        new = str(bundle) + p[len(old_root):]
        el.text = "file://localhost" + quote(new)
        changed += 1
tree.write(xml_path, encoding="UTF-8", xml_declaration=True)
missing = [el.text for el in tree.getroot().iter("pathurl")
           if not Path(unquote(urlparse(el.text).path)).exists()]
print(f"rewrote {changed} pathurls; missing after fix: {len(missing)}")
for m in missing[:20]:
    print("  missing:", m)
'''
