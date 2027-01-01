"""Item 4: code-drawn explainer animations from JSON specs (flow, cycle, cutaway, compare).

Rules: one idea per scene; at most 5 labels, each at most 4 words; no Blender and no AI footage here
(AI footage is for mood only, and Blender is for moving parts 2D cannot explain, which is not built yet).
Every label is drawn with the language's own font and checked against its frame: a label that does not
fit shrinks, and if it cannot fit the render stops with an error. Nothing is stretched: each frame is drawn
at the requested size and the layout follows the aspect (a row for wide frames, a column for tall ones).
"""
import math
import subprocess

from PIL import Image, ImageChops, ImageDraw

from . import qa
from .errors import ValidationError

from .graphics import GraphicsError, draw_checked, fit_font, load_font, text_kwargs
from .languages import profile

KINDS = ("flow", "cycle", "cutaway", "compare")
MAX_LABELS = 5
MAX_WORDS = 4
MAX_IDEA_WORDS = 14
FPS = 24
BG = (18, 22, 30)
INK = (240, 236, 226)
ACCENT = (235, 180, 70)
BOX = (38, 46, 62)
DOT_RADIUS = 14
ARROW = 18          # arrowhead length in pixels


class EngineError(ValidationError):
    pass


def _labels(spec):
    """Every label string in a spec, in order, for the count and word rules."""
    out = []
    for key in ("stages", "parts", "left_points", "right_points"):
        out += list(spec.get(key) or [])
    for key in ("left", "right", "outside", "inside"):
        if spec.get(key):
            out.append(spec[key])
    return out


def validate_spec(spec):
    if not isinstance(spec, dict):
        raise EngineError("a scene spec must be a JSON object")
    kind = spec.get("kind")
    if kind not in KINDS:
        raise EngineError(f"unknown kind {kind!r}; use one of: {', '.join(KINDS)}")
    idea = (spec.get("idea") or "").strip()
    if not idea:
        raise EngineError("a scene needs an idea (one sentence)")
    if sum(idea.count(c) for c in ".!?") > 1 or idea.rstrip(".!?").count(". ") > 0:
        raise EngineError("one idea per scene: the idea must be a single sentence")
    if len(idea.split()) > MAX_IDEA_WORDS:
        raise EngineError(f"the idea is longer than {MAX_IDEA_WORDS} words")
    labels = _labels(spec)
    if len(labels) > MAX_LABELS:
        raise EngineError(f"a scene has at most {MAX_LABELS} labels; it has {len(labels)}")
    for text in labels:
        if not isinstance(text, str) or not text.strip():
            raise EngineError("every label must be non-empty text")
        if len(text.split()) > MAX_WORDS:
            raise EngineError(f"label {text!r} is longer than {MAX_WORDS} words")
    if kind == "flow" and not 2 <= len(spec.get("stages") or []) <= 5:
        raise EngineError("a flow needs 2 to 5 stages")
    if kind == "cycle" and not 3 <= len(spec.get("stages") or []) <= 5:
        raise EngineError("a cycle needs 3 to 5 stages")
    if kind == "cutaway" and not (spec.get("outside") and spec.get("inside")):
        raise EngineError("a cutaway needs an outside and an inside label")
    if kind == "compare" and not (spec.get("left") and spec.get("right")):
        raise EngineError("a compare needs a left and a right label")
    if kind == "compare" and (len(spec.get("left_points") or []) > 2 or len(spec.get("right_points") or []) > 2):
        raise EngineError("a compare has at most 2 points per side")
    return dict(spec, idea=idea)


def _ease(t, a, b):
    """Progress of a sub-animation that runs from a to b (both in 0..1)."""
    if t <= a:
        return 0.0
    if t >= b:
        return 1.0
    x = (t - a) / (b - a)
    return x * x * (3 - 2 * x)


def _font(p, size, text, max_w):
    try:
        return fit_font(text, p, base=size, bold=True, max_width=max_w)
    except GraphicsError as e:
        raise EngineError(f"label does not fit this frame: {e}")


def _text(d, p, xy, text, box, size, fill=INK):
    """Draw one label centred on xy, inside box. Shrinks until it fits the box's width AND height (Nastaliq
    needs more height than Latin at the same size), then draws it, or raises EngineError."""
    left, top, right, bottom = box
    max_h = (bottom - top) - 8
    font = _font(p, size, text, (right - left) - 16)
    s, floor = size, max(16, round(size * 0.6))
    while True:
        bb = d.textbbox(xy, text, font=font, anchor="mm", **text_kwargs(p))
        if bb[3] - bb[1] <= max_h or s <= floor:
            break
        s -= 4
        font = load_font(p, s, bold=True)
    bb = d.textbbox(xy, text, font=font, anchor="mm", **text_kwargs(p))
    # centre the measured ink box in the label box (the "mm" anchor is not the ink centre for Nastaliq)
    xy = (xy[0] + ((left + right) - (bb[0] + bb[2])) / 2, xy[1] + ((top + bottom) - (bb[1] + bb[3])) / 2)
    try:
        draw_checked(d, xy, text, font, p, fill, "mm", box)
    except GraphicsError as e:
        raise EngineError(f"label does not fit this frame: {e}")


def _row_boxes(n, w, h):
    """n boxes along the long side of the frame, with gaps of a quarter box. Returns (boxes, horizontal)."""
    horizontal = w >= h
    length = (w if horizontal else h) * 0.88
    box_len = length / (n + (n - 1) * 0.25)
    cross = (h if horizontal else w) * 0.26
    boxes = []
    start = ((w if horizontal else h) - length) / 2
    for k in range(n):
        a = start + k * box_len * 1.25
        if horizontal:
            boxes.append((a, (h - cross) / 2, a + box_len, (h + cross) / 2))
        else:
            boxes.append(((w - cross) / 2, a, (w + cross) / 2, a + box_len))
    return boxes, horizontal


def _arrowhead(x0, y0, x1, y1, size=ARROW):
    """Triangle with its tip at (x1, y1), pointing along the direction from (x0, y0)."""
    ang = math.atan2(y1 - y0, x1 - x0)
    wing = 0.5
    left = (x1 - size * math.cos(ang - wing), y1 - size * math.sin(ang - wing))
    right = (x1 - size * math.cos(ang + wing), y1 - size * math.sin(ang + wing))
    return [(x1, y1), left, right]


def _flow_geometry(n, w, h):
    """Boxes and one arrowhead per connector. Each tip stops 2 px short of the next box's edge."""
    boxes, horizontal = _row_boxes(n, w, h)
    arrows = []
    for k in range(n - 1):
        a, b = boxes[k], boxes[k + 1]
        if horizontal:
            y = (a[1] + a[3]) / 2
            arrows.append(_arrowhead(a[2], y, b[0] - 2, y))
        else:
            x = (a[0] + a[2]) / 2
            arrows.append(_arrowhead(x, a[3], x, b[1] - 2))
    return boxes, arrows


def _cycle_arrows(n, w, h):
    """One arrowhead per gap on the ring, at its middle, pointing the way the dot travels."""
    pos, box_w, box_h, rx, ry = _cycle_layout(n, w, h)
    cx, cy = w / 2, h / 2
    out = []
    for k in range(n):
        th = -math.pi / 2 + 2 * math.pi * (k + 0.5) / n
        px, py = cx + rx * math.cos(th), cy + ry * math.sin(th)
        tx, ty = -rx * math.sin(th), ry * math.cos(th)
        norm = math.hypot(tx, ty) or 1.0
        tx, ty = tx / norm, ty / norm
        half = ARROW * 0.6
        out.append(_arrowhead(px - tx * half, py - ty * half, px + tx * half, py + ty * half))
    return out


def _dist_to_box(pt, box):
    """Distance from a point to a box (0 when inside it)."""
    x, y = pt
    dx = max(box[0] - x, 0, x - box[2])
    dy = max(box[1] - y, 0, y - box[3])
    return math.hypot(dx, dy)


def _cycle_dot_path(n, w, h):
    """Position of the moving dot for t in 0..1 (one loop). The dot moves only through the gaps between stage
    boxes: in each gap it keeps to the arc whose every point clears all the boxes by the dot's radius."""
    pos, box_w, box_h, rx, ry = _cycle_layout(n, w, h)
    cx, cy = w / 2, h / 2
    boxes = [(x - box_w / 2, y - box_h / 2, x + box_w / 2, y + box_h / 2) for x, y in pos]
    clear = DOT_RADIUS + 4
    step = 2 * math.pi / n

    def at(th):
        return cx + rx * math.cos(th), cy + ry * math.sin(th)

    def arc_clear(a0, a1):
        for i in range(41):
            x, y = at(a0 + (a1 - a0) * i / 40)
            if any(_dist_to_box((x, y), b) <= clear for b in boxes):
                return False
        return True

    insets = []
    for k in range(n):
        a0 = -math.pi / 2 + step * k
        delta = 0.0
        while delta < step / 2 and not arc_clear(a0 + delta, a0 + step - delta):
            delta += 0.002
        insets.append(delta)

    def path(t):
        t = t % 1.0
        seg = t * n
        k = min(int(seg), n - 1)
        f = seg - k
        a0 = -math.pi / 2 + step * k
        lo, hi = a0 + insets[k], a0 + step - insets[k]
        return at(lo + (hi - lo) * f)

    return path


def _size_for(w, h):
    return max(18, round(min(w, h) * 0.05))


def _draw_flow(im, spec, t, w, h, p):
    d = ImageDraw.Draw(im)
    stages = spec["stages"]
    boxes, horizontal = _row_boxes(len(stages), w, h)
    size = _size_for(w, h)
    for k, (label, box) in enumerate(zip(stages, boxes)):
        a = k / len(stages) * 0.8
        grow = _ease(t, a, a + 0.15)
        if grow <= 0:
            continue
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        bw, bh = (box[2] - box[0]) * grow, (box[3] - box[1]) * grow
        d.rounded_rectangle((cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2), radius=18, fill=BOX,
                            outline=ACCENT if grow >= 1 else None, width=4)
        if grow >= 1:
            _text(d, p, (cx, cy), label, box, size)
        if k + 1 < len(stages):
            nxt = boxes[k + 1]
            arrow = _ease(t, a + 0.12, a + 0.25)
            if arrow > 0:
                x0, y0 = (box[2], cy) if horizontal else (cx, box[3])
                x1, y1 = (nxt[0], cy) if horizontal else (cx, nxt[1])
                tip_x, tip_y = x1 - 2 * (1 if horizontal else 0), y1 - 2 * (0 if horizontal else 1)
                d.line((x0, y0, x0 + (tip_x - x0) * arrow, y0 + (tip_y - y0) * arrow), fill=ACCENT, width=8)
                if arrow >= 1:
                    d.polygon(_arrowhead(x0, y0, tip_x, tip_y), fill=ACCENT)


def _cycle_layout(n, w, h):
    """Centres of n stages on an ellipse, and the stage box size. Every box lies inside the frame, and a box is
    no wider than the gap to its neighbours allows (so the moving dot has a clear path between boxes)."""
    box_w, box_h = min(w, h) * 0.42, min(w, h) * 0.12
    for _ in range(4):   # the ring depends on the box, and the box on the ring's spacing: settle both
        rx = (w - box_w) / 2 * 0.9
        ry = (h - box_h) / 2 * 0.85
        chord = 2 * min(rx, ry) * math.sin(math.pi / n)
        box_w = min(min(w, h) * 0.42, 0.8 * chord)
    rx = (w - box_w) / 2 * 0.9
    ry = (h - box_h) / 2 * 0.85
    cx, cy = w / 2, h / 2
    centres = []
    for k in range(n):
        ang = -math.pi / 2 + 2 * math.pi * k / n
        centres.append((cx + rx * math.cos(ang), cy + ry * math.sin(ang)))
    return centres, box_w, box_h, rx, ry


def _draw_cycle(im, spec, t, w, h, p):
    d = ImageDraw.Draw(im)
    stages = spec["stages"]
    n = len(stages)
    cx, cy = w / 2, h / 2
    size = _size_for(w, h)
    pos, box_w, box_h, rx, ry = _cycle_layout(n, w, h)
    d.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), outline=BOX, width=10)
    for label, (x, y) in zip(stages, pos):
        box = (x - box_w / 2, y - box_h / 2, x + box_w / 2, y + box_h / 2)
        d.rounded_rectangle(box, radius=16, fill=BOX)
        _text(d, p, (x, y), label, box, size)
    for poly in _cycle_arrows(n, w, h):
        d.polygon(poly, fill=ACCENT)
    # The dot goes round twice during the clip, only through the gaps between the boxes.
    dx, dy = _cycle_dot_path(n, w, h)((t * 2) % 1.0)
    d.ellipse((dx - DOT_RADIUS, dy - DOT_RADIUS, dx + DOT_RADIUS, dy + DOT_RADIUS), fill=ACCENT)


def _panels(w, h):
    """Two panels side by side on a wide frame, stacked on a tall one. Returns (first, second) boxes."""
    m = min(w, h) * 0.06
    if w >= h:
        half = w / 2
        return (m, m, half - m / 2, h - m), (half + m / 2, m, w - m, h - m)
    half = h / 2
    return (m, m, w - m, half - m / 2), (m, half + m / 2, w - m, h - m)


HATCH = (200, 180, 120)
IMPELLER = (70, 80, 100)


def _nearest_point(box, pt):
    """The point of a box closest to pt: where a leader line leaves its label."""
    return (min(max(pt[0], box[0]), box[2]), min(max(pt[1], box[1]), box[3]))


def _cutaway_layout(w, h):
    """Geometry of the cutaway, in frame pixels. The casing is drawn at one scale in both panels (no stretching);
    its radius R is set by the smaller side of the inside panel, and every label sits outside the casing."""
    first, second = _panels(w, h)
    size = _size_for(w, h)
    bh = size * 1.7
    x0, y0, x1, y1 = second
    pw, ph = x1 - x0, y1 - y0
    R = min(pw, ph) * 0.2
    cx, cy = x0 + pw / 2, y0 + ph * 0.5
    title_box = (x0 + pw * 0.2, y1 - bh - ph * 0.03, x1 - pw * 0.2, y1 - ph * 0.03)
    inlet_box = (x0 + pw * 0.05, cy - 1.7 * R - bh, x0 + pw * 0.05 + pw * 0.36, cy - 1.7 * R)
    vane_box = (x1 - pw * 0.41, cy + 1.25 * R, x1 - pw * 0.05, cy + 1.25 * R + bh)
    pipe = (x0 + pw * 0.04, cy - 0.2 * R, cx - R * 0.95, cy + 0.2 * R)
    inlet_anchor = (x0 + pw * 0.12, cy - 0.08 * R)
    fx0, fy0, fx1, fy1 = first
    fw, fh = fx1 - fx0, fy1 - fy0
    outside_box = (fx0 + fw * 0.05, fy1 - bh - fh * 0.03, fx1 - fw * 0.05, fy1 - fh * 0.03)
    return {
        "first": first, "second": second, "centre": (cx, cy), "R": R,
        "outside_centre": (fx0 + fw / 2, fy0 + fh * 0.42), "outside_box": outside_box,
        "title_box": title_box, "pipe": pipe,
        "inlet": {"label_box": inlet_box, "anchor": inlet_anchor},
        "vane": {"label_box": vane_box},
    }


def _vane_anchor(lay, t):
    """Where the vane leader ends: on the first vane, which turns one and a half times through the clip."""
    cx, cy = lay["centre"]
    th = -math.pi / 2 + 3 * math.pi * t
    r = lay["R"] * 0.55
    return (cx + r * math.cos(th), cy + r * math.sin(th))


def _hatch_ring(im, cx, cy, r_out, r_in, color):
    """Diagonal hatching inside the annulus r_in..r_out: the cut wall of the casing."""
    layer = Image.new("RGBA", im.size, (0, 0, 0, 0))
    ld = ImageDraw.Draw(layer)
    step = max(8, round(r_out / 9))
    for k in range(-2 * int(r_out), 2 * int(r_out), step):
        ld.line((cx - r_out + k, cy + r_out, cx - r_out + k + 2 * r_out, cy - r_out), fill=color + (255,), width=3)
    mask = Image.new("L", im.size, 0)
    md = ImageDraw.Draw(mask)
    md.ellipse((cx - r_out, cy - r_out, cx + r_out, cy + r_out), fill=255)
    md.ellipse((cx - r_in, cy - r_in, cx + r_in, cy + r_in), fill=0)
    im.paste(layer.convert("RGB"), (0, 0), ImageChops.multiply(layer.getchannel("A"), mask))


def _draw_cutaway(im, spec, t, w, h, p):
    d = ImageDraw.Draw(im)
    size = _size_for(w, h)
    lay = _cutaway_layout(w, h)
    R = lay["R"]
    first, second = lay["first"], lay["second"]
    # Outside view: the whole casing with its pipes, no cut.
    d.rounded_rectangle(first, radius=18, fill=BOX)
    ox, oy = lay["outside_centre"]
    d.rectangle((ox - R * 1.05, oy - R * 1.6, ox + R * 1.05, oy - R * 0.9), fill=(50, 60, 78))   # outlet pipe
    d.rectangle((ox - R * 1.6, oy - 0.2 * R, ox - R * 0.9, oy + 0.2 * R), fill=(50, 60, 78))      # inlet pipe
    d.ellipse((ox - R, oy - R, ox + R, oy + R), fill=(50, 60, 78), outline=ACCENT, width=6)
    _text(d, p, ((lay["outside_box"][0] + lay["outside_box"][2]) / 2, (lay["outside_box"][1] + lay["outside_box"][3]) / 2),
          spec["outside"], lay["outside_box"], size)
    # Inside view: the same casing cut through, with the impeller turning in it.
    d.rounded_rectangle(second, radius=18, fill=(28, 34, 46), outline=ACCENT, width=4)
    cx, cy = lay["centre"]
    d.rectangle(lay["pipe"], fill=(50, 60, 78), outline=ACCENT, width=3)
    d.ellipse((cx - R, cy - R, cx + R, cy + R), fill=(20, 24, 32))
    _hatch_ring(im, cx, cy, R, R * 0.86, HATCH)
    d.ellipse((cx - R, cy - R, cx + R, cy + R), outline=ACCENT, width=6)
    ri = R * 0.7
    d.ellipse((cx - ri, cy - ri, cx + ri, cy + ri), fill=IMPELLER)
    th0 = 3 * math.pi * t
    for k in range(4):
        a_ = th0 + k * math.pi / 2
        d.line((cx, cy, cx + ri * math.cos(a_), cy + ri * math.sin(a_)), fill=ACCENT, width=10)
    _text(d, p, ((lay["title_box"][0] + lay["title_box"][2]) / 2, (lay["title_box"][1] + lay["title_box"][3]) / 2),
          spec["inside"], lay["title_box"], size, fill=ACCENT)
    parts = spec.get("parts") or []
    names = {"inlet": 0, "vane": 1}
    for name, label in zip(("inlet", "vane"), parts[:2]):
        reveal = _ease(t, 0.35 if name == "inlet" else 0.5, 0.6 if name == "inlet" else 0.75)
        if reveal <= 0:
            continue
        box = lay[name]["label_box"]
        anchor = lay["inlet"]["anchor"] if name == "inlet" else _vane_anchor(lay, t)
        start = _nearest_point(box, anchor)
        end = (start[0] + (anchor[0] - start[0]) * reveal, start[1] + (anchor[1] - start[1]) * reveal)
        d.line((start[0], start[1], end[0], end[1]), fill=ACCENT, width=4)
        d.ellipse((anchor[0] - 7, anchor[1] - 7, anchor[0] + 7, anchor[1] + 7), fill=ACCENT)
        _text(d, p, ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2), label, box, size)


def _draw_compare(im, spec, t, w, h, p):
    d = ImageDraw.Draw(im)
    size = _size_for(w, h)
    first, second = _panels(w, h)
    for box, label, lit in ((first, spec["left"], 0), (second, spec["right"], 1)):
        reveal = _ease(t, 0.0 + 0.2 * lit, 0.25 + 0.2 * lit)
        if reveal <= 0:
            continue
        d.rounded_rectangle(box, radius=18, fill=BOX, outline=ACCENT if lit else None, width=4)
        _text(d, p, ((box[0] + box[2]) / 2, box[1] + (box[3] - box[1]) * 0.2), label, box, size)
    for box, key in ((first, "left_points"), (second, "right_points")):
        for k, point in enumerate(spec.get(key) or []):
            reveal = _ease(t, 0.5 + 0.15 * k, 0.65 + 0.15 * k)
            if reveal <= 0:
                continue
            y = box[1] + (box[3] - box[1]) * (0.55 + 0.2 * k)
            inner = (box[0] + 20, y - size, box[2] - 20, y + size)
            _text(d, p, ((box[0] + box[2]) / 2, y), point, inner, size, fill=INK)


_DRAW = {"flow": _draw_flow, "cycle": _draw_cycle, "cutaway": _draw_cutaway, "compare": _draw_compare}


def render_frame(spec, index, n_frames, size, prof):
    """One frame, drawn at `size`. Progress runs 0 to 1 across the clip."""
    spec = validate_spec(spec)
    w, h = size
    t = 0.0 if n_frames <= 1 else index / (n_frames - 1)
    im = Image.new("RGB", (w, h), BG)
    _DRAW[spec["kind"]](im, spec, t, w, h, prof)
    return im


def render_clip(spec, path, n_frames, size, lang, ffmpeg):
    """Render the scene to an mp4 with exactly n_frames at `size`, and validate it."""
    spec = validate_spec(spec)
    prof = profile(lang)
    w, h = size
    cmd = [str(ffmpeg), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
           "-r", str(FPS), "-i", "-", "-frames:v", str(n_frames), "-c:v", "libx264", "-pix_fmt", "yuv420p",
           "-preset", "veryfast", "-crf", "18", "-movflags", "+faststart", str(path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for i in range(n_frames):
            proc.stdin.write(render_frame(spec, i, n_frames, size, prof).tobytes())
    finally:
        proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", "replace")
    if proc.wait() != 0:
        raise EngineError(f"ffmpeg failed: {err[:300]}")
    if not qa.validate_video(path, expect_frames=n_frames, expect_size=size):
        raise EngineError(f"the rendered scene does not match {n_frames} frames at {w}x{h}")
    return path
