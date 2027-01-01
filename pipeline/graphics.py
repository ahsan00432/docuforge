"""Text on pictures (section 4): Raqm shaping, pinned fonts, missing-glyph and clipping checks.

Raqm is required for every language, so text is never drawn with a shaper that cannot join Urdu letters.
Fonts are never swapped silently: a missing font is an error that names the file.
"""
import functools
import unicodedata
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, features

from .errors import ValidationError
from .languages import Profile, profile

W, H = 1920, 1080
MARGIN = 40
JOINERS = "\u200c\u200d"


class GraphicsError(ValidationError):
    pass


def require_raqm():
    if not features.check("raqm"):
        raise GraphicsError("Raqm is required to draw Hindi and Urdu text (Pillow built with libraqm). "
                            "Not drawing broken text; install a Pillow build with Raqm.")


def text_kwargs(p: Profile) -> dict:
    return {"direction": p.direction, "language": p.shaping_language}


def load_font(p: Profile, size: int, bold: bool = False):
    require_raqm()
    path = Path(p.font_bold if bold else p.font_regular)
    if not path.exists():
        raise GraphicsError(f"font not found: {path} (needed for {p.name}). The pinned font must be in fonts/; "
                            "no other font is used in its place.")
    font = ImageFont.truetype(str(path), size, layout_engine=ImageFont.Layout.RAQM)
    try:
        axes = font.get_variation_axes()
    except OSError:
        axes = None                                  # static font
    if axes:
        values = []
        for ax in axes:
            name = ax["name"].decode() if isinstance(ax["name"], bytes) else str(ax["name"])
            if name.lower() == "weight":
                values.append(700 if bold else ax["default"])
            elif name.lower() == "width":
                values.append(ax["default"] if ax["default"] is not None else 100)
            else:
                values.append(ax["default"])
        font.set_variation_by_axes(values)
    return font


@functools.lru_cache(maxsize=8)
def _cmap(path: str):
    from fontTools.ttLib import TTFont
    return frozenset(TTFont(path, lazy=True).getBestCmap().keys())


def missing_glyphs(text: str, font_path) -> list:
    """Characters of `text` that the font has no glyph for (whitespace and joiners need none)."""
    cmap = _cmap(str(font_path))
    missing = []
    for ch in dict.fromkeys(unicodedata.normalize("NFC", text)):
        if ch.isspace() or ch in JOINERS:
            continue
        if ord(ch) not in cmap:
            missing.append(ch)
    return missing


def text_width(text: str, font) -> int:
    return int(font.getlength(text))


def shorten_to_fit(text: str, font, max_width: int) -> str:
    """Cut text with an ellipsis so it fits. Never leaves a mark without its letter."""
    if text_width(text, font) <= max_width:
        return text
    cut = text
    while cut and text_width(cut + "…", font) > max_width:
        cut = cut[:-1]
        while cut and unicodedata.category(cut[-1]).startswith("M"):
            cut = cut[:-1]
    return cut + "…"


def draw_checked(draw, xy, text, font, p: Profile, fill, anchor, box):
    """Draw text only if its bounding box lies inside box (left, top, right, bottom)."""
    bbox = draw.textbbox(xy, text, font=font, anchor=anchor, **text_kwargs(p))
    if bbox[0] < box[0] or bbox[1] < box[1] or bbox[2] > box[2] or bbox[3] > box[3]:
        raise GraphicsError(f"text is clipped by its frame: {text[:30]!r} needs {bbox}, frame is {box}")
    draw.text(xy, text, font=font, fill=fill, anchor=anchor, **text_kwargs(p))


def _check_glyphs(strings, p: Profile):
    for s in strings:
        for font_path in (p.font_bold, p.font_regular):
            missing = missing_glyphs(s, font_path)
            if missing:
                raise GraphicsError(f"{p.name} font {Path(font_path).name} has no glyph for {missing} in {s[:30]!r}")


def fit_font(text: str, p: Profile, base: int, bold: bool, max_width: int):
    """The largest font size up to `base` whose text fits `max_width`. Raises when even a small size does not fit."""
    size, floor = base, max(16, round(base * 0.6))     # shrink to at most 60% of the base size, then refuse
    while size >= floor:
        font = load_font(p, size, bold=bold)
        if text_width(text, font) <= max_width:
            return font
        size -= 4
    raise GraphicsError(f"text would be clipped: it does not fit the frame even at {floor}px: {text[:30]!r}")


def render_title(chapter, title, path, p: Profile = None, size=(W, H)):
    """Transparent title card: only the text is drawn, so the footage underneath stays visible.
    Text is centred; font sizes scale with the frame and shrink to fit its width."""
    p = p or profile("en")
    w, h = size
    frame = (MARGIN, MARGIN, w - MARGIN, h - MARGIN)
    scale = min(w, h) / 1080
    _check_glyphs([chapter["title"], title], p)
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    max_w = w - 4 * MARGIN                   # ink can run past the advance width; keep a clear margin
    big = fit_font(chapter["title"], p, round(96 * scale), True, max_w)
    small = fit_font(title, p, round(44 * scale), False, max_w)
    cy, gap = h // 2, round(100 * scale)
    for dx, dy in ((4, 4), (2, 2)):   # soft shadow for legibility over bright footage
        draw_checked(d, (w // 2 + dx, cy - gap // 2 + dy), chapter["title"], big, p, (0, 0, 0, 170), "mm", frame)
        draw_checked(d, (w // 2 + dx, cy + gap // 2 + dy), title, small, p, (0, 0, 0, 170), "mm", frame)
    draw_checked(d, (w // 2, cy - gap // 2), chapter["title"], big, p, (224, 184, 114, 255), "mm", frame)
    draw_checked(d, (w // 2, cy + gap // 2), title, small, p, (200, 210, 220, 255), "mm", frame)
    im.save(path, format="PNG")


def render_label(path, text="AI RECONSTRUCTION", p: Profile = None, size=(W, H)):
    """Label box sized to the measured text (Nastaliq needs more height than Latin), then frame-checked."""
    p = p or profile("en")
    w, h = size
    _check_glyphs([text], p)
    left, bottom, tx, ty = 60, h - 60, 90, h - 105
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    f = fit_font(text, p, 36, True, w - tx - 2 * MARGIN)
    ty = h - 105
    bbox = d.textbbox((tx, ty), text, font=f, anchor="ls", **text_kwargs(p))
    box = (left, min(h - 120, bbox[1] - 16), max(580, bbox[2] + 30), bottom)
    if box[2] > w - MARGIN or box[1] < MARGIN:
        raise GraphicsError(f"label {text[:30]!r} does not fit the frame: box {box}")
    d.rounded_rectangle(box, radius=12, fill=(0, 0, 0, 170))
    draw_checked(d, (tx, ty), text, f, p, (255, 255, 255, 255), "ls", box)
    im.save(path, format="PNG")
