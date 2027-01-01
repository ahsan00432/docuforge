"""FCP 7 XML (xmeml v5) timeline for Premiere Pro 2024, plus SRT (spec section 11).

Every position is an integer frame at timebase 24, ntsc FALSE.
V1 selected clips | V2 graphics | A1 narration | A2 ambience | A4 music (ducked).
"""
import xml.etree.ElementTree as ET
from pathlib import Path
from . import paths as _paths

from .errors import ValidationError
from .timing import FPS, srt_time


def path_uri(p) -> str:
    text = str(p) if _paths.is_windows_path(p) else str(Path(p).resolve())
    return _paths.to_uri(text)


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


def _transition(track, t):
    """FCP 7 xmeml transitionitem. The effect ids are not yet tested in Premiere Pro 2024 (unverified)."""
    ti = _sub(track, "transitionitem")
    _sub(ti, "start", t["start"])
    _sub(ti, "end", t["end"])
    _sub(ti, "alignment", t["alignment"])
    _rate(ti)
    eff = _sub(ti, "effect")
    _sub(eff, "name", t["effect"])
    _sub(eff, "effectid", t["effect"])
    _sub(eff, "effecttype", "transition")
    _sub(eff, "mediatype", "video")
    _sub(eff, "wipecode", 0)
    _sub(eff, "wipeaccuracy", 100)
    _sub(eff, "startratio", 0)
    _sub(eff, "endratio", 1)
    _sub(eff, "reverse", "FALSE")
    return ti


def _marker(parent, m):
    mk = _sub(parent, "marker")
    _sub(mk, "name", m["name"])
    _sub(mk, "comment", m.get("comment", ""))
    _sub(mk, "in", m["frame"])
    _sub(mk, "out", -1)


def _bin_clip(parent, clip):
    ci = _sub(parent, "clip", id=clip["id"])
    _sub(ci, "name", clip["name"])
    _sub(ci, "duration", clip["media_frames"])
    _rate(ci)
    f = _sub(ci, "file", id=clip["file_id"])
    _sub(f, "name", Path(clip["path"]).name)
    _sub(f, "pathurl", path_uri(clip["path"]))
    _rate(f)
    _sub(f, "duration", clip["media_frames"])
    return ci


def _bin(parent, b):
    bn = _sub(parent, "bin")
    _sub(bn, "name", b["name"])
    children = _sub(bn, "children")
    for sub in b.get("bins", []):
        _bin(children, sub)
    for clip in b.get("clips", []):
        _bin_clip(children, clip)
    return bn


def build_xml_tree(seq: dict) -> ET.ElementTree:
    """seq = {"name", "total_frames", "size", "video": {"V1": [...], "V2": [...]},
              "audio": {"A1": [...], "A2": [...], "A4": [...]}, "transitions", "markers", "bins"};
    clip = {id,name,start,end,in,out,path,media_frames,file_id}.
    Layout: xmeml > project > children > (bins, sequence). Markers sit on the sequence."""
    root = ET.Element("xmeml", version="5")
    project = _sub(root, "project")
    _sub(project, "name", seq["name"])
    project_children = _sub(project, "children")
    for b in seq.get("bins", []):
        _bin(project_children, b)
    s = _sub(project_children, "sequence", id="sequence-1")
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
    width, height = seq.get("size", (1920, 1080))
    _sub(sc, "width", width)
    _sub(sc, "height", height)
    _sub(sc, "pixelaspectratio", "square")
    for name in sorted(seq["video"]):
        track = _sub(v, "track")
        for clip in seq["video"][name]:
            _clip(track, clip, "video")
        for t in seq.get("transitions", []):
            if t["track"] == name:
                _transition(track, t)

    a = _sub(media, "audio")
    afmt = _sub(a, "format")
    asc = _sub(afmt, "samplecharacteristics")
    _sub(asc, "depth", 16)
    _sub(asc, "samplerate", 48000)
    for name in sorted(seq["audio"]):
        track = _sub(a, "track")
        for clip in seq["audio"][name]:
            _clip(track, clip, "audio")
    for m in seq.get("markers", []):
        _marker(s, m)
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
        clips_by_track = track.findall("clipitem")
        for ti in track.findall("transitionitem"):
            if ti.findtext("alignment") != "center":
                continue   # fades to and from black sit at the sequence ends; no clip needs handles for them
            t0, t1 = int(ti.findtext("start")), int(ti.findtext("end"))
            before, after = (t1 - t0) // 2, (t1 - t0) - (t1 - t0) // 2
            cut = t0 + before
            outgoing = [c for c in clips_by_track if int(c.findtext("end")) == cut]
            incoming = [c for c in clips_by_track if int(c.findtext("start")) == cut]
            if not outgoing or not incoming:
                problems.append(f"transition at frame {cut} has no clip on both sides")
                continue
            a, b = outgoing[0], incoming[0]
            if int(a.findtext("out")) + after > int(a.findtext("file/duration")):
                problems.append(f"{a.get('id')}: no handle after the cut at {cut} for the transition")
            if int(b.findtext("in")) < before:
                problems.append(f"{b.get('id')}: no handle before the cut at {cut} for the transition")
        for ci in clips_by_track:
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
        p = _paths.from_uri(ci.text)
        if not Path(p).exists():
            problems.append(f"missing media: {p}")
    durations = {}
    for f in root.iter("file"):
        durations.setdefault(f.get("id"), set()).add(f.findtext("duration"))
    for fid, ds in sorted(durations.items()):
        if len(ds) > 1:
            problems.append(f"file {fid} has conflicting durations {sorted(ds)}")
    seq_el = root.find("project/children/sequence")
    if seq_el is None:
        raise ValidationError("timeline XML has no sequence")
    seq_dur = int(seq_el.findtext("duration"))
    if abs(seq_dur - expected_total_frames) > tolerance:
        problems.append(f"sequence duration {seq_dur} != timing total {expected_total_frames}")
    if problems:
        raise ValidationError("; ".join(problems[:20]))
    return True


SUB_WIDTH = 42       # visible characters per subtitle line
SUB_LINES = 2        # lines per cue


def _wrap_words(text: str, width: int):
    """Greedy word wrap by visible characters. Breaks only between words, never inside one."""
    from .textnorm import visible_len
    lines, cur = [], ""
    for word in text.split():
        if visible_len(word) > width:
            raise ValidationError(f"a word is longer than {width} visible characters: {word[:20]!r}")
        cand = word if not cur else cur + " " + word
        if visible_len(cand) <= width:
            cur = cand
        else:
            lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines


def wrap_cues(subtitles, width: int = SUB_WIDTH, max_lines: int = SUB_LINES):
    """subtitles: [(start_frame, end_frame, text)] -> [(start_frame, end_frame, [line, ...])].

    Each line is at most `width` visible characters and each cue at most `max_lines` lines. A text longer than
    one cue is split at line boundaries; its time is shared out in proportion to the characters in each
    part, in whole frames, so the cues run back to back over the original span.
    """
    cues = []
    for start, end, text in subtitles:
        lines = _wrap_words(text, width)
        if not lines:
            raise ValidationError(f"empty subtitle at frame {start}")
        parts = [lines[i:i + max_lines] for i in range(0, len(lines), max_lines)]
        from .textnorm import visible_len
        total = sum(visible_len(" ".join(p)) for p in parts)
        acc, cut = 0, start
        for i, part in enumerate(parts):
            acc += visible_len(" ".join(part))
            nxt = end if i == len(parts) - 1 else start + round((end - start) * acc / total)
            cues.append((cut, nxt, part))
            cut = nxt
    return cues


def write_srt(subtitles, path):
    """subtitles: [(start_frame, end_frame, text)] sorted by start. UTF-8, SRT numbering from 1.
    Every cue is at most SUB_LINES lines of SUB_WIDTH characters (see wrap_cues)."""
    lines = []
    for i, (s, e, text_lines) in enumerate(wrap_cues(subtitles), 1):
        lines.append(str(i))
        lines.append(f"{srt_time(s)} --> {srt_time(e)}")
        lines.extend(text_lines)
        lines.append("")
    Path(path).write_text("\n".join(lines), encoding="utf-8")
    return Path(path)


_MAIN_FIX_PATHS = """

def main(argv):
    bundle = Path(argv[1]) if len(argv) > 1 else Path(__file__).resolve().parent.parent
    bundle = bundle.resolve()
    manifest_path = bundle / "project_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    old_root = manifest.get("built_root") or str(bundle)
    new_root = str(bundle)
    xml_path = bundle / "premiere" / "timeline.xml"
    tree = ET.parse(xml_path)
    changed, unresolved, missing = 0, [], []
    for el in tree.getroot().iter("pathurl"):
        uri = el.text
        new_uri = remap_uri(uri, old_root, new_root)
        if new_uri is None:
            unresolved.append(uri)
            continue
        if new_uri != uri:
            el.text = new_uri
            changed += 1
        if not Path(from_uri(el.text)).exists():
            missing.append(from_uri(el.text))
    tmp = xml_path.with_name(xml_path.name + ".tmp")
    tree.write(tmp, encoding="UTF-8", xml_declaration=True)
    os.replace(tmp, xml_path)
    manifest["built_root"] = new_root
    mtmp = manifest_path.with_name(manifest_path.name + ".tmp")
    mtmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(mtmp, manifest_path)
    print(f"rewrote {changed} pathurls; missing after fix: {len(missing)}; outside bundle: {len(unresolved)}")
    for m in (missing + unresolved)[:20]:
        print("  problem:", m)
    return 1 if (missing or unresolved) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
"""


def fix_paths_script() -> str:
    """Self-contained premiere/fix_paths.py: the shared path module plus the fixer itself."""
    module_src = (Path(__file__).resolve().parent / "paths.py").read_text(encoding="utf-8")
    header = ('"""fix_paths.py: point timeline.xml at this folder after the bundle was moved.\n\n'
              'Usage: python fix_paths.py [path to project_bundle]   (defaults to this bundle)\n'
              'Safe to run more than once, and after every move. Needs Python 3 only.\n"""\n'
              'import json\nimport os\nimport sys\nimport xml.etree.ElementTree as ET\n'
              'from pathlib import Path\n\n')
    module_body = module_src.split('"""', 2)[2]          # drop the module docstring
    return header + "# ---- shared path logic (copied from pipeline/paths.py) ----" + module_body + _MAIN_FIX_PATHS
