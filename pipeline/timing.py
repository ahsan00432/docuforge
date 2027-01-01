"""Shot plan and timing, all in integer frames (spec section 8).

Formulas (checked by tests/test_timing.py):
  n         = ceil((line_sec + pad) / max_shot)           clips per line
  span      = round((line_sec + pad) * fps)                frames the line occupies on screen
  shot_len  = boundaries from round(i * span / n)          integer, no drift, each <= max_shot*fps
  gen       = smallest 4k+1 >= shot_len + handle*fps       video model frame rule
"""
import math

from .errors import ValidationError

FPS = 24
MAX_SHOT_SEC = 4.0
PAD_SEC = 0.5
HANDLE_SEC = 0.5
SILENT_SEC = 3.0


def settings_from_config(cfg: dict) -> dict:
    """Shot-plan settings read from config.yaml (seconds). Pass with **: build_plan(..., **settings)."""
    return {"max_shot": cfg["max_shot_sec"], "pad": cfg["line_pad_sec"],
            "handle": cfg["handle_sec"], "silent": cfg["silent_shot_sec"]}


def shot_count(line_sec: float, max_shot: float = MAX_SHOT_SEC, pad: float = PAD_SEC) -> int:
    return max(1, math.ceil((line_sec + pad) / max_shot - 1e-9))


def gen_frames(shot_frames: int, fps: int = FPS, handle_sec: float = HANDLE_SEC) -> int:
    """Media length: the shot plus one handle before and one after it, rounded up to 4k+1."""
    need = shot_frames + 2 * round(handle_sec * fps)
    k = max(0, math.ceil((need - 1) / 4))
    return 4 * k + 1


def split_span(line_sec: float, fps: int = FPS, max_shot: float = MAX_SHOT_SEC, pad: float = PAD_SEC):
    """Return a list of integer shot lengths (frames) that sum to the line span."""
    span = round((line_sec + pad) * fps)
    n = shot_count(line_sec, max_shot, pad)
    bounds = [round(i * span / n) for i in range(n + 1)]
    lengths = [bounds[i + 1] - bounds[i] for i in range(n)]
    if any(l > max_shot * fps for l in lengths):
        raise ValidationError(f"shot longer than {max_shot}s for line of {line_sec}s")
    if sum(lengths) != span:
        raise ValidationError("shot lengths do not sum to the line span")
    return lengths


def build_plan(chapters, lines, durations, fps=FPS, max_shot=MAX_SHOT_SEC, pad=PAD_SEC,
               handle=HANDLE_SEC, silent=SILENT_SEC):
    """Lay out the timeline in frames.

    chapters: [{"id": "C1", "title": ...}, ...]
    lines:    [{"id", "chapter", "visual_idea", "is_reconstruction", ...}, ...] in narration order
    durations: {line_id: seconds}  (measured after TTS)
    Layout per chapter: silent establishing shot, line shots, silent insert shot.
    Returns (shots, line_starts) where line_starts maps line id -> start frame.
    """
    silent_frames = round(silent * fps)
    handle_frames = round(handle * fps)
    shots, line_starts = [], {}
    cursor = 0
    counter = 0

    def add(kind, chapter, line_id, length, idea, recon, camera, shot_type, engine=None):
        nonlocal cursor, counter
        counter += 1
        shot = {
            "id": f"S{counter:03d}", "kind": kind, "chapter": chapter, "line_id": line_id,
            "type": shot_type, "camera_move": camera, "visual_idea": idea,
            "start": cursor, "end": cursor + length, "len_frames": length,
            "media_in": handle_frames,   # the shot starts this many frames into its media (the head handle)
            "gen_frames": gen_frames(length, fps, handle), "is_reconstruction": recon,
            "seed": 1000 + counter * 10,
            "engine": engine,   # a code-drawn scene (engines.py), or None for an AI-generated shot
        }
        shots.append(shot)
        cursor += length

    for ch in chapters:
        add("silent", ch["id"], None, silent_frames, f"{ch['title']}: establishing", False, "slow push-in",
            "wide establishing")
        for ln in [l for l in lines if l["chapter"] == ch["id"]]:
            line_starts[ln["id"]] = cursor
            spans = split_span(durations[ln["id"]], fps, max_shot, pad)
            if ln.get("scene") and len(spans) > 1:
                raise ValidationError(f"{ln['id']} has a scene but its narration needs {len(spans)} shots; "
                                      f"a scene must fit one shot (max {max_shot}s)")
            for i, length in enumerate(spans):
                add("line", ch["id"], ln["id"], length, ln.get("visual_idea", ""),
                    bool(ln.get("is_reconstruction")),
                    "slow pan" if i % 2 else "slow push-in", "medium", engine=ln.get("scene"))
        add("silent", ch["id"], None, silent_frames, f"{ch['title']}: detail insert", False, "still",
            "macro detail")
    return shots, line_starts


def transition_split(frames: int):
    """(frames of the outgoing clip's tail, frames of the incoming clip's head) around a cut. Sums to frames."""
    head = frames // 2
    return frames - head, head


def transitions(shots, dissolve_sec: float, dip_sec: float, fps: int = FPS):
    """Between consecutive shots: a cross dissolve inside a chapter, a dip to black between chapters."""
    out = []
    for a, b in zip(shots, shots[1:]):
        kind = "dissolve" if a["chapter"] == b["chapter"] else "dip"
        frames = round((dissolve_sec if kind == "dissolve" else dip_sec) * fps)
        out.append({"kind": kind, "cut": b["start"], "frames": frames})
    return out


def check_handles(handle_frames: int, transitions) -> None:
    """Every transition needs its half from each clip's handle, so the handle must cover the longest half."""
    if not transitions:
        return
    need = max((t["frames"] + 1) // 2 for t in transitions)
    if handle_frames < need:
        raise ValidationError(f"handle of {handle_frames} frames is shorter than half of the longest transition "
                              f"({need} frames needed); raise handle_sec or shorten the transition")


def check_shot_lengths(shots, transitions) -> None:
    """A shot must be at least as long as the longest transition, or two transitions would overlap."""
    if not transitions:
        return
    longest = max(t["frames"] for t in transitions)
    short = [s["id"] for s in shots if s["len_frames"] < longest]
    if short:
        raise ValidationError(f"shots shorter than the longest transition ({longest} frames): {short[:5]}")


def total_frames(shots) -> int:
    return shots[-1]["end"] if shots else 0


def srt_time(frame: int, fps: int = FPS) -> str:
    ms = round(frame * 1000 / fps)
    h, ms = divmod(ms, 3600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"
