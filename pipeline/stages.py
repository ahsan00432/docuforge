"""Pipeline stages (spec sections 5-12).

Heavy GPU models are replaced by labelled CPU stubs in this build. Every stub is listed in the
QA report, so a dry run can never be mistaken for a real generation. Every output goes through
run_step, so a killed run resumes without broken files.
"""
import csv
import hashlib
import json
import os
from datetime import datetime
import shutil
import subprocess
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import uniform_filter1d

from . import engines, languages
from . import model_fetch as M
from . import package as pkg
from . import qa, timing, xml_export
from .errors import GateRequired, ValidationError
from .resources import find_bin
from .layout import layout_for  # noqa: F401
from .graphics import draw_checked, load_font, render_label, render_title, require_raqm, shorten_to_fit  # noqa: F401
from .aspect import frame_size, gen_frame_size
from .state import Manifest, mark_status, run_step, save_json_atomic, sha256_of

SR = 48000
SPS = SR // timing.FPS            # samples per video frame (2000)
W, H = 1920, 1080
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_R = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
STUB_NOTES = {
    "tts": "CPU stub TTS: sine tone, not speech. Real engines (Kokoro / Chatterbox) run on Kaggle GPU.",
    "asr": "Simulated ASR: returns reference words; drops 2 words once for line L03 to exercise the retry loop.",
    "keyframes": "Procedural gradient frames, not FLUX.2 images. No identity references generated.",
    "video": "Ken-Burns zoompan from the keyframe (the spec's last-resort fallback), not HunyuanVideo. "
             "Identity and prompt-match scores are fixed at 1.0.",
    "upscale": "Real-ESRGAN upscale skipped. Footage is generated at the GEN_RES size (360p or 480p) and scaled with lanczos to the frame (1920x1080 for 16:9; no AI upscaling).",
    "music": "Generated chord pad, not licensed music. Ambience is generated brown noise.",
    "lufs": "Loudness is RMS-normalised only; LUFS not measured (no pyloudnorm).",
    "text": "Titles and labels are drawn with Raqm shaping and the pinned font for each language; glyph coverage "
            "and frame clipping are checked. Not yet checked by a native speaker on a real render.",
}


@dataclass
class Ctx:
    bundle: Path
    temp: Path
    cfg: dict
    manifest: Manifest
    fixtures: Path
    dry_run: bool
    auto_approve: bool
    log: object = print
    flags: list = field(default_factory=list)
    settings: dict = field(default_factory=dict)   # effective prompt, language, sources (see run.py)
    recordings_dir: Path = None                    # user recordings: <dir>/<lang>/<line_id>.wav (section 5)
    models_dir: Path = None                        # model files (model_fetch); default: model_fetch.default_models_dir()
    tts_factory: object = None                     # test seam: f(models_dir, device, log) -> engine; default Kokoro
    asr_factory: object = None                     # test seam: f(models_dir, language, log) -> engine; default Whisper
    gpu_pool: object = None                        # gpu.GpuPool; default: one slot per detected GPU (or CPU)
    llm_factory: object = None                     # test seam: f(models_dir, device, log) -> engine with .generate; default 4-bit Qwen

    def p(self, *parts) -> Path:
        return self.bundle.joinpath(*parts)

    def flag(self, stage, msg):
        self.flags.append((stage, msg))
        self.log(f"[{stage}] {msg}")


# ---------------------------------------------------------------- content dependencies
def file_digest(path) -> str:
    """SHA-256 of a file's bytes. Steps that read media key on this, so a changed file re-runs them."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def finish_inputs(ctx: "Ctx", shots, total, overlays=()):
    """Inputs for the preview: frame count, shot order and handles, transitions, fades, every selected clip,
    the audio mix, and the titles and labels (their frames and their content)."""
    clips = {s["id"]: file_digest(ctx.p("media", "video", "selected", f"{s['id']}.mp4")) for s in shots}
    marks = [[p.name, a, b, file_digest(p)] for p, a, b in overlays]
    return [total, [[s["id"], s["media_in"], s["len_frames"]] for s in shots], transitions_for(ctx, shots),
            fade_frames(ctx.cfg), clips, file_digest(ctx.p("media", "audio", "mix_master.wav")), VIDEO_VERSION,
            aspect_of(ctx), marks]


def sound_inputs(ctx: "Ctx", name, starts, total, durations):
    """Inputs for the sound mix: timing, the fade length, plus the content of every narration file it mixes."""
    narr = {lid: file_digest(ctx.p("media", "audio", "narration", f"{lid}.wav")) for lid in starts}
    return [name, total, starts, durations, narr, ctx.cfg["transitions"]["fade_sec"]]


def _bin_clips(bins):
    for b in bins:
        yield from b.get("clips", [])
        yield from _bin_clips(b.get("bins", []))


def export_inputs(ctx: "Ctx", seq):
    """Inputs for the timeline and SRT: the sequence plus the content of every file it references."""
    contents = {}
    for tracks in (seq["video"], seq["audio"]):
        for clips in tracks.values():
            for c in clips:
                contents[c["id"]] = file_digest(c["path"])
    for c in _bin_clips(seq.get("bins", [])):
        contents[c["id"]] = file_digest(c["path"])
    return [seq, contents, aspect_of(ctx)]


def transitions_for(ctx_or_cfg, shots):
    """Transitions from config: dissolve inside a chapter, dip to black between chapters."""
    cfg = ctx_or_cfg.cfg if hasattr(ctx_or_cfg, "cfg") else ctx_or_cfg
    t = cfg["transitions"]
    return timing.transitions(shots, t["dissolve_sec"], t["dip_sec"])


def fade_frames(cfg: dict) -> int:
    return round(cfg["transitions"]["fade_sec"] * timing.FPS)


TITLE_FRAMES = 48   # a chapter title card stays on screen this long (2 s at 24 fps), as in the sequence


def preview_overlays(bundle, shots, script):
    """Titles and AI labels drawn over the preview: (png, first_frame, end_frame), end exclusive.
    A chapter title sits on the first shot of its chapter; the AI label covers each reconstruction shot."""
    g = Path(bundle) / "media" / "graphics"
    first = {}
    for s in shots:
        first.setdefault(s["chapter"], s)
    out = []
    for ch in script["chapters"]:
        sh = first.get(ch["id"])
        if sh is not None:
            out.append((g / f"title_{ch['id']}.png", sh["start"], sh["start"] + TITLE_FRAMES))
    for s in shots:
        if s.get("is_reconstruction"):
            out.append((g / "label_ai_reconstruction.png", s["start"], s["end"]))
    return out


def build_preview(ffmpeg, shots, transitions, fade, clip_paths, audio, out, total, workdir, fps=timing.FPS,
                  size=(W, H), overlays=()):
    """Build preview.mp4 with the transitions, in small ffmpeg runs (each opens at most three inputs).

    Parts, in playback order: a body per shot (its frames between transitions) and a transition clip per cut.
    A cross dissolve is one xfade ('fade') centred on the cut: the outgoing shot supplies half, the incoming
    shot half, both from its handle. A dip to black is two symmetric 'fade's through a black source (the
    'fadeblack' filter is not symmetric in this ffmpeg build, so it is not used). Parts are joined with the
    concat demuxer (video copied, they share one encoding) and the audio mix is added. Fades in and out at the
    very start and end are part of the first and last body.
    """
    workdir = Path(workdir)
    if workdir.exists():
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True)
    n = len(shots)
    cuts = [sh["start"] for sh in shots]
    splits = [timing.transition_split(t["frames"]) for t in transitions]   # (after, before) per cut
    w, h = size
    enc = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", "-r", str(fps),
           "-s", f"{w}x{h}", "-an"]

    def run(cmd):
        subprocess.run(cmd, check=True, capture_output=True, text=True)

    bodies = []
    for i, sh in enumerate(shots):
        start = 0 if i == 0 else cuts[i] + splits[i - 1][0]
        end = total if i == n - 1 else cuts[i + 1] - splits[i][1]
        if end <= start:
            raise ValidationError(f"{sh['id']} is too short for its transitions")
        m0 = sh["media_in"] + (start - sh["start"])
        m1 = sh["media_in"] + (end - sh["start"])
        if m0 < 0 or m1 > sh["gen_frames"]:
            raise ValidationError(f"{sh['id']}: preview needs media frames {m0}-{m1}; it has {sh['gen_frames']}")
        length = end - start
        vf = [f"trim=start_frame={m0}:end_frame={m1}", "setpts=PTS-STARTPTS"]
        if fade and i == 0:
            vf.append(f"fade=t=in:st=0:d={fade / fps:.6f}")
        if fade and i == n - 1:
            if length < fade:
                raise ValidationError("the last shot is shorter than the fade out")
            vf.append(f"fade=t=out:st={(length - fade) / fps:.6f}:d={fade / fps:.6f}")
        body = workdir / f"body{i:03d}.mp4"
        run([ffmpeg, "-v", "error", "-y", "-i", str(clip_paths[i]), "-vf", ",".join(vf)] + enc + [str(body)])
        bodies.append((body, length))

    trans_parts = []
    for k, t in enumerate(transitions):
        T = t["frames"]
        after, before = splits[k]
        cut = cuts[k + 1]
        A, B = shots[k], shots[k + 1]
        a_start = A["media_in"] + (cut - before - A["start"])
        a_len = min(2 * T, A["gen_frames"] - a_start)
        if t["kind"] == "dissolve":
            b_start = B["media_in"] - before
            b_len = min(2 * T, B["gen_frames"] - b_start)
            graph = (f"[0:v]trim=start_frame={a_start}:end_frame={a_start + a_len},setpts=PTS-STARTPTS,settb=1/{fps}[a];"
                     f"[1:v]trim=start_frame={b_start}:end_frame={b_start + b_len},setpts=PTS-STARTPTS,settb=1/{fps}[b];"
                     f"[a][b]xfade=transition=fade:duration={T / fps:.6f}:offset=0[v]")
        else:
            b_start = B["media_in"]
            b_len = min(2 * T, B["gen_frames"] - b_start)
            graph = (f"[0:v]trim=start_frame={a_start}:end_frame={a_start + a_len},setpts=PTS-STARTPTS,settb=1/{fps}[a];"
                     f"[1:v]trim=start_frame={b_start}:end_frame={b_start + b_len},setpts=PTS-STARTPTS,settb=1/{fps}[b];"
                     f"color=c=black:s={w}x{h}:r={fps}:d={2 * T / fps:.6f},format=yuv420p,settb=1/{fps}[k];"
                     f"[a][k]xfade=transition=fade:duration={before / fps:.6f}:offset=0[d];"
                     f"[d][b]xfade=transition=fade:duration={after / fps:.6f}:offset={before / fps:.6f}[v]")
        if a_len <= 0 or b_len <= 0 or a_start < 0 or b_start < 0:
            raise ValidationError(f"transition at frame {cut}: not enough handle media")
        part = workdir / f"trans{k:03d}.mp4"
        run([ffmpeg, "-v", "error", "-y", "-i", str(clip_paths[k]), "-i", str(clip_paths[k + 1]),
             "-filter_complex", graph, "-map", "[v]", "-frames:v", str(T)] + enc + [str(part)])
        trans_parts.append((part, T))

    ordered = [bodies[0]]
    for k in range(n - 1):
        ordered += [trans_parts[k], bodies[k + 1]]
    if sum(length for _, length in ordered) != total:
        raise ValidationError(f"preview parts add up to {sum(l for _, l in ordered)} frames; timeline is {total}")
    listfile = workdir / "parts.txt"
    listfile.write_text("".join(f"file '{p.resolve()}'\n" for p, _ in ordered), encoding="utf-8")
    video_only = workdir / "video.mp4"
    run([ffmpeg, "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(listfile), "-c", "copy",
         str(video_only)])
    picture = video_only
    if overlays:
        # Titles and labels: one overlay per PNG, on for its frame range. A still PNG repeats its last frame.
        picture = workdir / "picture.mp4"
        cmd = [ffmpeg, "-v", "error", "-y", "-i", str(video_only)]
        for path, _, _ in overlays:
            cmd += ["-i", str(path)]
        chain, prev = [], "[0:v]"
        for k, (_, a, b) in enumerate(overlays):
            label = "[vout]" if k == len(overlays) - 1 else f"[o{k}]"
            chain.append(f"{prev}[{k + 1}:v]overlay=enable='between(n,{a},{b - 1})'{label}")
            prev = label
        cmd += ["-filter_complex", ";".join(chain), "-map", "[vout]", "-c:v", "libx264", "-preset", "veryfast",
                "-crf", "23", "-pix_fmt", "yuv420p", "-r", str(fps), str(picture)]
        run(cmd)
    run([ffmpeg, "-v", "error", "-y", "-i", str(picture), "-i", str(audio), "-map", "0:v", "-map", "1:a",
         "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-t", f"{total / fps:.6f}", "-movflags", "+faststart",
         str(out)])
    return out


# ---------------------------------------------------------------- gates
GATE_NAMES = ("facts_and_script", "visual_bible", "candidates")

REVIEW_FILES = {
    "facts_and_script": [("docs", "claims.json"), ("docs", "script.json"), ("docs", "script_review.md")],
    "visual_bible": [("docs", "visual_bible.json"), ("docs", "script.json")],
}


def review_digest(ctx: "Ctx", name: str) -> str:
    """Digest of exactly what a reviewer sees at this gate. Any change to it voids the approval."""
    h = hashlib.sha256(name.encode())
    if name == "candidates":
        sel = ctx.p("media", "video", "selected")
        paths = sorted(sel.glob("*.mp4")) if sel.exists() else []
        paths.append(ctx.p("docs", "overrides.json"))
    else:
        paths = [ctx.p(*parts) for parts in REVIEW_FILES[name]]
    for path in paths:
        h.update(path.name.encode())
        h.update(file_digest(path).encode() if path.exists() else b"missing")
    return h.hexdigest()


def ensure_overrides(ctx: Ctx):
    """Create the empty overrides file once. Reviewers edit it; the candidates gate digests it."""
    f = ctx.p("docs", "overrides.json")
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("{}\n", encoding="utf-8")


def gate(ctx: Ctx, name: str):
    """Pass only when the approval records the digest of the content as it is now.

    Dry runs auto-approve (flagged as not human). Real runs raise GateRequired until
    `python run.py approve <gate>` writes a fresh approval.
    """
    f = ctx.p("approvals", f"{name}.ok")
    current = review_digest(ctx, name)
    stale = False
    if f.exists():
        try:
            rec = json.loads(f.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            rec = None
        if isinstance(rec, dict) and rec.get("gate") == name and rec.get("content_sha256") == current:
            if ctx.auto_approve and ctx.dry_run:       # same report as the run that wrote the approval
                ctx.flag("gates", f"gate '{name}' auto-approved in dry-run (NOT a human approval)")
            return
        stale = True
    if ctx.auto_approve and ctx.dry_run:
        write_approval(ctx, name)
        msg = f"gate '{name}' auto-approved in dry-run (NOT a human approval)"
        if stale:
            msg += "; the earlier approval no longer matched the content"
        ctx.flag("gates", msg)
        return
    if stale:
        ctx.flag("gates", f"approval for '{name}' is missing or no longer matches the reviewed content; approve again")
    raise GateRequired(name)


def write_approval(ctx: "Ctx", name: str, by="auto (dry-run)"):
    """Record approval of the current content. `run.py approve` calls this for real runs."""
    save_json_atomic(ctx.p("approvals", f"{name}.ok"), {
        "gate": name, "content_sha256": review_digest(ctx, name), "approved_by": by,
        "approved_at": datetime.now().isoformat(timespec="seconds"),
    })


# ---------------------------------------------------------------- stage 1: research
def s01_research(ctx: Ctx):
    """Claims with sources. A real run reads the user's files and URLs (research.py); a dry run uses the fixture."""
    if not ctx.dry_run:
        return _s01_from_sources(ctx)
    src = ctx.fixtures / "sample_claims.json"
    data = json.loads(src.read_text(encoding="utf-8"))
    accepted, rejected = {}, []
    for c in data["claims"]:
        if c.get("claim") and c.get("source"):
            accepted[c["id"]] = c
        else:
            rejected.append(c["id"])
    if rejected:
        ctx.flag("research", f"rejected claims with no source: {rejected}")
    placeholders = [c["id"] for c in accepted.values() if str(c.get("source", "")).startswith("DRY-RUN PLACEHOLDER")]
    if placeholders:
        ctx.flag("research", f"placeholder facts (no source was supplied): {placeholders}; not real facts")
    disputed = [c["id"] for c in accepted.values() if c.get("status") == "disputed"]
    if disputed:
        ctx.flag("research", f"disputed claims must not be stated as settled fact: {disputed}")

    def produce(tmp):
        save_json_atomic(tmp, {"claims": list(accepted.values()), "rejected": rejected})

    run_step(ctx.manifest, "s01_research", [src.read_text(encoding="utf-8"), ctx.settings.get("sources", [])],
             ctx.p("docs", "claims.json"), produce, qa.validate_json, min_bytes=2)
    lines = ["# Sources and claims", "", "| id | claim | source | location | confidence | status |", "|---|---|---|---|---|---|"]
    for c in accepted.values():
        lines.append(f"| {c['id']} | {c['claim']} | {c['source']} | {c.get('location','')} | {c.get('confidence','')} | {c.get('status','ok')} |")
    ctx.p("docs").mkdir(parents=True, exist_ok=True)
    (ctx.p("docs") / "sources.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return accepted


def _s01_from_sources(ctx: Ctx):
    from . import research
    sources = list(ctx.settings.get("sources") or [])
    lang = ctx_language(ctx)
    found = research.claims_from_sources(sources, lang, require=True)    # raises ValidationError if none
    accepted = {c["id"]: c for c in found}
    inputs = [lang, sources, [c["sha256"] for c in found], [c["claim"] for c in found]]

    def produce(tmp):
        save_json_atomic(tmp, {"claims": list(accepted.values()), "rejected": []})

    run_step(ctx.manifest, "s01_research", inputs, ctx.p("docs", "claims.json"), produce, qa.validate_json, min_bytes=2)
    _write_sources_md(ctx, accepted.values())
    return accepted


def _write_sources_md(ctx: Ctx, claims):
    lines = ["# Sources and claims", "", "| id | claim | source | location | confidence | status |",
             "|---|---|---|---|---|---|"]
    for c in claims:
        lines.append(f"| {c['id']} | {c['claim']} | {c['source']} | {c.get('location', '')} | "
                     f"{c.get('confidence', '')} | {c.get('status', 'ok')} |")
    ctx.p("docs").mkdir(parents=True, exist_ok=True)
    (ctx.p("docs") / "sources.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- stage 2: script + visual bible
REQUIRED_LINE_KEYS = {"id", "chapter", "text", "claim_ids", "visual_idea", "is_reconstruction"}


def check_chapters(script: dict, cfg: dict):
    """The script must have exactly the number of chapters config.yaml asks for."""
    n = len(script["chapters"])
    if n != cfg["chapters"]:
        raise ValidationError(f"script has {n} chapters; config.yaml chapters is {cfg['chapters']}")


def check_renderer_settings(cfg: dict):
    """Settings the built-in renderer cannot change are checked, not silently ignored."""
    want = list(frame_size(cfg.get("aspect", "16:9")))
    if list(cfg["delivery"]) != want:
        raise ValidationError(f"config delivery {cfg['delivery']} does not match aspect {cfg.get('aspect', '16:9')} ({want[0]}x{want[1]})")
    if cfg["fps"] != timing.FPS:
        raise ValidationError(f"config fps {cfg['fps']} does not match the timing grid ({timing.FPS} fps)")
    if cfg["tts"]["sample_rate"] != SR:
        raise ValidationError(f"config tts.sample_rate {cfg['tts']['sample_rate']} does not match {SR}")
    tr = cfg["transitions"]
    if min(tr.values()) < 0:
        raise ValidationError("transitions: lengths must be 0 or more")
    if round(cfg["handle_sec"] * timing.FPS) * 2 < max(round(tr["dissolve_sec"] * timing.FPS),
                                                        round(tr["dip_sec"] * timing.FPS)):
        raise ValidationError("handle_sec is too short for the transitions (each needs half from each clip)")
    if not 1 <= cfg["candidates_default"] <= cfg["candidates_max"] <= 3:
        raise ValidationError("candidates need 1 <= candidates_default <= candidates_max <= 3 (three renderers)")


def aspect_of(ctx: Ctx) -> str:
    """Effective aspect ratio: command line / run.py block / config.yaml, default 16:9."""
    return ctx.settings.get("aspect") or ctx.cfg.get("aspect") or "16:9"


def size_of(ctx: Ctx):
    """Frame size (width, height) for the effective aspect ratio."""
    return frame_size(aspect_of(ctx))


def gen_res_of(ctx: Ctx) -> str:
    """GEN_RES: 360p or 480p for the generated footage (command line / run.py block / config.yaml, default 360p)."""
    return ctx.settings.get("gen_res") or ctx.cfg.get("gen_res") or "360p"


def gen_size_of(ctx: Ctx):
    """Size the generated footage is made at: the aspect ratio at GEN_RES. Titles and the preview use size_of."""
    return gen_frame_size(aspect_of(ctx), gen_res_of(ctx))


def ctx_language(ctx: Ctx) -> str:
    """The effective language: command line / run.py block / config (dry run defaults to en)."""
    return ctx.settings.get("language") or ctx.cfg.get("language") or "en"


def s02_script(ctx: Ctx, claims: dict):
    if ctx.dry_run:
        src = ctx.fixtures / languages.profile(ctx_language(ctx)).fixture_script
        script = json.loads(src.read_text(encoding="utf-8"))
    else:
        script = _script_from_llm(ctx, claims)
    check_chapters(script, ctx.cfg)
    chapter_ids = [c["id"] for c in script["chapters"]]
    seen = set()
    for ln in script["lines"]:
        missing = REQUIRED_LINE_KEYS - ln.keys()
        if missing:
            raise ValidationError(f"line {ln.get('id')} missing keys {sorted(missing)}")
        if ln["id"] in seen:
            raise ValidationError(f"duplicate line id {ln['id']}")
        seen.add(ln["id"])
        if ln["chapter"] not in chapter_ids:
            raise ValidationError(f"{ln['id']} references unknown chapter {ln['chapter']}")
        if not ln["text"].strip():
            raise ValidationError(f"{ln['id']} has empty text")
        for cid in ln["claim_ids"]:
            if cid not in claims:
                raise ValidationError(f"{ln['id']} cites unknown or rejected claim {cid}")
            if claims[cid].get("status") == "disputed":
                ctx.flag("script", f"{ln['id']} narrates disputed claim {cid}; review the wording")
    if not any(ln["claim_ids"] for ln in script["lines"]):
        raise ValidationError("script has no factual lines")
    check_scenes(ctx, script)

    run_step(ctx.manifest, "s02_script",
             [script, sorted(claims), ctx.settings.get("prompt", ""), ctx.settings.get("language")],
             ctx.p("docs", "script.json"),
             lambda tmp: save_json_atomic(tmp, script), qa.validate_json, min_bytes=2)
    from . import llm
    review = ctx.p("docs", "script_review.md")
    review.parent.mkdir(parents=True, exist_ok=True)
    review.write_text(llm.review_table(script, claims), encoding="utf-8")
    for ln in script["lines"]:
        for f in ln.get("flags") or []:
            if f.get("kind") == "copies_source":
                ctx.flag("script", f"{ln['id']} copies {f['claim_id']} almost word for word; see script_review.md")
    return script


def _script_from_llm(ctx: Ctx, claims: dict) -> dict:
    """The script and scene specs from the 4-bit LLM (llm.py). The model is exclusive on its GPU and is unloaded
    when the script is written or refused. Every attempt is saved in docs/script_attempts.json."""
    from . import llm
    n = ctx.cfg["chapters"]
    chapters = [{"id": f"C{i}", "title": "(choose a title)"} for i in range(1, n + 1)]
    factory = ctx.llm_factory or llm.load_llm
    # Models never go in the output folder (/kaggle/working has a 20 GB limit and is saved).
    models_dir = M.safe_models_dir(ctx.models_dir or M.default_models_dir(), output_dir=ctx.bundle)
    models_dir = M.safe_models_dir(models_dir)
    # After approval (or any resume) the saved script is reused when its inputs have not changed: no second LLM call.
    inputs_hash = sha256_of(ctx.settings.get("prompt", ""), ctx_language(ctx), claims, n, llm.LLM_SPEC_REVISION)
    cache = ctx.p("docs", "llm_script.json")
    if cache.exists():
        try:
            saved = json.loads(cache.read_text(encoding="utf-8"))
        except ValueError:
            saved = {}
        if saved.get("input_hash") == inputs_hash and (saved.get("script") or {}).get("lines"):
            ctx.log("script: reused the saved script (no LLM call): the prompt, language, claims and chapters are unchanged")
            return saved["script"]
    pool = _gpu_pool(ctx)
    attempts_cfg = int((ctx.cfg.get("llm") or {}).get("max_attempts", 3))
    with pool.use("llm", load=lambda dev: factory(models_dir, dev, ctx.log), unload=llm.unload_llm) as (_dev, engine):
        try:
            script, attempts = llm.write_script(ctx.settings.get("prompt", ""), ctx_language(ctx), claims, chapters,
                                                engine.generate, max_attempts=attempts_cfg, expected_chapters=n)
        except ValidationError as e:
            save_json_atomic(ctx.p("docs", "script_attempts.json"),
                             _attempt_log(ctx, engine, attempts_cfg, getattr(e, "attempts", [])))
            raise
    save_json_atomic(ctx.p("docs", "script_attempts.json"), _attempt_log(ctx, engine, attempts_cfg, attempts))
    save_json_atomic(cache, {"input_hash": inputs_hash, "script": script})
    for dropped in attempts[-1].get("dropped_scenes") or []:
        ctx.flag("script", f"{dropped['id']}: scene dropped ({dropped['reason']}); the narration was kept")
    return script


def _attempt_log(ctx: Ctx, engine, max_attempts: int, attempts=None) -> dict:
    return {"model": getattr(engine, "label", "llm"), "max_attempts": max_attempts,
            "language": ctx_language(ctx), "attempts": attempts or []}


def check_scenes(ctx: Ctx, script: dict):
    """Every line's scene (if any) must be a valid engine spec. Checked before approval, so the reviewer sees it."""
    for ln in script["lines"]:
        if ln.get("scene") is None:
            continue
        try:
            engines.validate_spec(ln["scene"])
        except engines.EngineError as e:
            raise ValidationError(f"{ln['id']} scene is not valid: {e}")


def s02b_visual_bible(ctx: Ctx, script: dict):
    vb = {
        "palette": ["#0b1d2a", "#e0b872", "#6f8fa3"],
        "lens": "35 mm equivalent, shallow depth of field",
        "lighting": "low key; warm lamp light against blue dusk",
        "grain": "fine film grain",
        "environment_seeds": {"coast": 4101, "lamp_room": 4102},
        "recurring_subjects": ["lighthouse tower", "lamp room", "ledger"],
        "negative_prompt": "text, watermark, distorted anatomy, modern vehicles",
    }
    run_step(ctx.manifest, "s02b_visual_bible", [vb, script["title"]], ctx.p("docs", "visual_bible.json"),
             lambda tmp: save_json_atomic(tmp, vb), qa.validate_json, min_bytes=2)
    ctx.flag("visual_bible", "reference images for recurring subjects not generated; identity is not locked")
    return vb


# ---------------------------------------------------------------- stage 3: narration + speech QA
def stub_tts(text: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    words = len(qa.words_for_compare(text))
    dur = max(0.8, words * 0.42)
    t = np.arange(int(round(dur * SR))) / SR
    f0 = 170 + rng.uniform(-15, 15)
    sig = 0.2 * np.sin(2 * np.pi * f0 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 3.0 * t))
    env = np.minimum(1.0, np.minimum(t, dur - t) / 0.02)
    return (sig * env).astype(np.float32)


def stub_asr(text: str, attempt: int, line_id: str):
    words = text.split()   # the words as spoken; best_take reads each one in the line's own language
    if attempt == 1 and line_id == "L03" and len(words) > 3:
        return words[:-2]
    return words


def best_take(line_id, speech, idx, tts, seed_base, language="en", keep=None, synth=None, recognize=None):
    """Try up to max_attempts takes and keep the best. `synth(speech, seed, attempt)` makes a take and
    `recognize(wav, attempt, line_id)` returns its words; the stub engine is used when they are not given."""
    ref = qa.words_for_compare(speech, language)
    allowed = qa.allowed_errors(len(ref), tts["max_wer"])
    best = None
    attempts = []
    for attempt in range(1, tts["max_attempts"] + 1):
        seed = seed_base + idx * 100 + (attempt - 1) * tts["seed_step"]
        wav = synth(speech, seed, attempt) if synth else stub_tts(speech, seed)
        if keep is not None:
            keep.append((attempt, wav))   # every attempt, so the unchosen ones can go in the takes bin
        hyp = recognize(wav, attempt, line_id) if recognize else stub_asr(speech, attempt, line_id)
        hyp = [tok for w in hyp for tok in qa.words_for_compare(w, language)]   # same normalization as the reference
        errs = qa.word_errors(ref, hyp)
        rms = float(np.sqrt(np.mean(wav.astype(np.float64) ** 2)))
        peak = float(np.max(np.abs(wav)))
        dur = len(wav) / SR
        passed = errs <= allowed and rms >= tts["min_rms"] and peak < tts["max_peak"] and 0.3 < dur < 30
        attempts.append({"attempt": attempt, "seed": seed, "errors": errs, "allowed": allowed, "pass": passed})
        # A passing take always outranks a failing one; among equals, fewer word errors then louder wins.
        rank = (0 if passed else 1, errs, -rms)
        if best is None or rank < best[0]:
            best = (rank, errs, wav, passed, seed)
        if passed:
            break
    _, errs, wav, passed, seed = best
    rec = {"speech_text": speech, "attempts": attempts, "chosen_seed": seed, "errors": errs,
           "allowed": allowed, "status": "done" if passed else "needs_review", "duration": len(wav) / SR}
    return wav, rec


def takes_dir(ctx: Ctx) -> Path:
    return ctx.p("media", "audio", "takes")


def takes_alternates(ctx: Ctx, line_id: str, kept, take):
    """Write every attempt that was not chosen as media/audio/takes/<line>_take<attempt>.wav (alternate takes)."""
    for old in takes_dir(ctx).glob(f"{line_id}_take*.wav"):
        old.unlink()
    takes_dir(ctx).mkdir(parents=True, exist_ok=True)
    for (attempt, wav), rec in zip(kept, take["attempts"]):
        if rec["seed"] != take["chosen_seed"]:
            sf.write(takes_dir(ctx) / f"{line_id}_take{attempt}.wav", wav, SR, format="WAV", subtype="FLOAT")


def take_record_path(ctx: Ctx, line_id: str) -> Path:
    return ctx.p("docs", "narration_takes", f"{line_id}.json")


RECORDINGS_DIR = Path(__file__).resolve().parents[1] / "recordings"
MIN_RECORDING_RMS = 0.005


def voice_source(p: languages.Profile, line_id: str, recordings_dir: Path, dry_run: bool):
    """Where a line's audio comes from. A user recording always wins. Otherwise a dry run uses a labelled stub
    and a real run stops with an error: there is no silent fallback to another engine or language."""
    rec = Path(recordings_dir) / p.code / f"{line_id}.wav"
    if rec.exists():
        return "recording", rec
    if dry_run:
        return "stub", None
    if p.tts_engine == "kokoro":
        return "kokoro", None          # loaded through model_fetch when the line is made (see _kokoro_take)
    if p.tts_engine == "recording":
        raise ValidationError(f"missing recording: recordings/{p.code}/{line_id}.wav. Urdu TTS is NOT VERIFIED, so "
                              "each line needs your own recording; nothing is generated in its place.")
    raise ValidationError(f"{p.tts_engine} ({p.name}) is not available in this build; a real run stops here. "
                          "Use a dry run, or add the engine on Kaggle.")


def file_digest(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_recording(path: Path) -> np.ndarray:
    """Read a user recording as mono float32 at the mixer rate. Silent or near-silent takes are rejected."""
    from scipy.signal import resample_poly
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    wav = data.mean(axis=1)
    if sr != SR:
        g = np.gcd(int(sr), int(SR))
        wav = resample_poly(wav, SR // g, sr // g).astype(np.float32)
    rms = float(np.sqrt(np.mean(wav.astype(np.float64) ** 2))) if len(wav) else 0.0
    if rms < MIN_RECORDING_RMS:
        raise ValidationError(f"recording {path} is silent or too quiet (rms {rms:.4f}); record it again")
    return wav


TTS_VERSION = "tts-kokoro-v1"   # bump when the real narration path changes what a take is


def _gpu_pool(ctx: Ctx):
    """The pool for a run: one device per GPU with its VRAM capacity (from nvidia-smi); the CPU when there is no GPU."""
    from . import gpu
    from .resources import detect_gpus, gpu_memory, vram_line
    if ctx.gpu_pool is not None:
        return ctx.gpu_pool
    n = detect_gpus()
    if n == 0:
        return gpu.GpuPool(gpu.devices_for(0), log=ctx.log, vram=vram_line, capacity_gb={"cpu": float("inf")})
    capacity = {f"cuda:{i}": total / 1024 for i, (_used, total) in gpu_memory().items()}
    if len(capacity) < n:                       # no nvidia-smi: ask torch for each GPU's total memory
        capacity = _torch_capacity_gb(n)
    return gpu.GpuPool(gpu.devices_for(n), log=ctx.log, vram=vram_line, capacity_gb=capacity)


def _torch_capacity_gb(n: int) -> dict:
    """{'cuda:i': total GB} from torch; empty when torch cannot tell (then shared placement is refused)."""
    try:
        import torch
        return {f"cuda:{i}": torch.cuda.get_device_properties(i).total_memory / 1024 ** 3 for i in range(n)}
    except Exception:
        return {}


class _RealEngines:
    """Kokoro and Whisper for one narration stage. Each is loaded on first use, kept for every line in the batch,
    and unloaded when the stage ends (also when it fails). Both share a GPU within its VRAM budget."""

    def __init__(self, ctx: Ctx, lang_code: str):
        from . import asr as engines_asr
        from . import tts as engines_tts
        self.ctx, self.lang_code = ctx, lang_code
        self.engines_asr, self.engines_tts = engines_asr, engines_tts
        self.pool = _gpu_pool(ctx)
        self.models_dir = ctx.models_dir or M.default_models_dir()
        self.stack = ExitStack()
        self._kokoro = None
        self._whisper = None

    def _enter(self, name, load, unload, vram_gb):
        from .gpu import GpuError
        try:
            _dev, model = self.stack.enter_context(self.pool.use(name, load=load, unload=unload, vram_gb=vram_gb))
        except (M.FetchError, self.engines_tts.EngineError, self.engines_asr.AsrError, GpuError) as e:
            raise ValidationError(f"{name.capitalize()} could not be loaded: {e}") from e
        return model

    def kokoro(self):
        if self._kokoro is None:
            factory = self.ctx.tts_factory or self.engines_tts.load_kokoro
            self._kokoro = self._enter("kokoro", lambda dev: factory(self.models_dir, dev, self.ctx.log),
                                       self.engines_tts.unload_engine, self.engines_tts.KOKORO_VRAM_GB)
        return self._kokoro

    def whisper(self):
        if self._whisper is None:
            make = self.ctx.asr_factory or self.engines_asr.load_whisper
            self._whisper = self._enter("whisper",
                                        lambda dev: make(self.models_dir, self.lang_code, log=self.ctx.log, device=dev),
                                        self.engines_asr.unload_whisper, self.engines_asr.WHISPER_VRAM_GB)
        return self._whisper

    def close(self):
        self.stack.close()
        self._kokoro = self._whisper = None


def _kokoro_take(ctx: Ctx, line_id, speech, idx, tts, seed_base, lang_code, keep, engines: "_RealEngines"):
    """A real English take: Kokoro makes each attempt and faster-whisper checks it; both stay loaded for the batch."""
    from . import asr as engines_asr
    from . import tts as engines_tts
    try:
        wav, take = best_take(line_id, speech, idx, tts, seed_base, lang_code, keep=keep,
                              synth=lambda text, seed, attempt: engines.kokoro().synth(
                                  text, speed=engines_tts.attempt_speed(attempt)),
                              recognize=lambda wav_, attempt, lid: engines_asr.transcribe_words(
                                  engines.whisper(), wav_, lang_code))
    except (M.FetchError, engines_tts.EngineError, engines_asr.AsrError) as e:
        raise ValidationError(f"Kokoro or Whisper could not be used: {e}") from e
    take["asr"] = engines.whisper().label
    take["asr_warnings"] = list(engines.whisper().warnings)
    return wav, take


TTS_VERSION = "tts-kokoro-v1"   # bump when the real narration path changes what a take is


def s03_narration(ctx: Ctx, script: dict):
    """Narration for every line. A real run keeps Kokoro and Whisper loaded for the whole batch and unloads them."""
    engines = None if ctx.dry_run else _RealEngines(ctx, languages.profile(ctx_language(ctx)).code)
    try:
        return _narrate(ctx, script, engines)
    finally:
        if engines is not None:
            engines.close()


def _narrate(ctx: Ctx, script: dict, engines):
    tts = ctx.cfg["tts"]
    seed_base = ctx.cfg["seed_base"]
    lang = languages.profile(ctx_language(ctx))
    rec_dir = ctx.recordings_dir or RECORDINGS_DIR
    results, used_stub, used_kokoro = {}, False, False
    for idx, ln in enumerate(script["lines"]):
        speech = qa.normalize_for_speech(ln["text"], lang.code)
        out = ctx.p("media", "audio", "narration", f"{ln['id']}.wav")
        key = f"s03_narration:{ln['id']}"
        source, rec_path = voice_source(lang, ln["id"], rec_dir, ctx.dry_run)
        used_stub = used_stub or source == "stub"
        used_kokoro = used_kokoro or source == "kokoro"
        rec_hash = file_digest(rec_path) if rec_path else None   # content, not the path string

        def produce(tmp, ln=ln, speech=speech, idx=idx, source=source, rec_path=rec_path):
            if source == "recording":
                wav = load_recording(rec_path)
                take = {"speech_text": speech, "source": "recording", "attempts": [], "chosen_seed": None,
                        "errors": None, "allowed": None, "status": "done", "duration": len(wav) / SR,
                        "note": "user recording; no ASR check was run on it"}
            elif source == "kokoro":
                kept = []
                wav, take = _kokoro_take(ctx, ln["id"], speech, idx, tts, seed_base, lang.code, kept, engines)
                take["source"] = "kokoro"
                for w in take.get("asr_warnings", []):
                    ctx.flag("narration", f"{ln['id']}: {w}")
                takes_alternates(ctx, ln["id"], kept, take)
            else:
                kept = []
                wav, take = best_take(ln["id"], speech, idx, tts, seed_base, lang.code, keep=kept)
                take["source"] = "stub"
                takes_alternates(ctx, ln["id"], kept, take)
            sf.write(tmp, wav, SR, format="WAV", subtype="FLOAT")
            results[ln["id"]] = take
            # Keep the take record beside the audio, so a cached run reports the same seed and attempts.
            save_json_atomic(take_record_path(ctx, ln["id"]), take)

        run_step(ctx.manifest, key, [speech, idx, tts, seed_base, lang.code, source, rec_hash, TTS_VERSION], out, produce,
                 lambda p: qa.validate_wav(p), min_bytes=ctx.cfg["min_bytes"]["wav"])
        rec = results.get(ln["id"])
        if rec and rec["status"] == "needs_review":
            mark_status(ctx.manifest, key, "needs_review")
            ctx.flag("narration", f"{ln['id']} failed speech QA after {len(rec['attempts'])} attempts; kept best take")
        elif rec is None and ctx.manifest.steps[key].get("status") == "needs_review":
            ctx.flag("narration", f"{ln['id']} needs review (cached)")
    if used_stub:
        ctx.flag("narration", f"{lang.name} narration is a silent stub in this dry run; planned engine: {lang.tts_note}")
    if used_kokoro:
        ctx.flag("narration", "Kokoro made the narration; faster-whisper large-v3-turbo checks each take")
    durations, report = {}, {}
    for ln in script["lines"]:
        info = sf.info(ctx.p("media", "audio", "narration", f"{ln['id']}.wav"))
        durations[ln["id"]] = info.frames / info.samplerate
        rec = results.get(ln["id"])
        if rec is None and take_record_path(ctx, ln["id"]).exists():
            rec = json.loads(take_record_path(ctx, ln["id"]).read_text(encoding="utf-8"))
        report[ln["id"]] = {"duration": durations[ln["id"]], **(rec or {"cached": True})}
    save_json_atomic(ctx.p("docs", "narration.json"), report)
    return durations


# ---------------------------------------------------------------- stage 4: shots
def s04_shots(ctx: Ctx, script: dict, durations: dict):
    shots, starts = timing.build_plan(script["chapters"], script["lines"], durations,
                                      **timing.settings_from_config(ctx.cfg))
    total = timing.total_frames(shots)
    plan = {"shots": shots, "line_starts": starts, "total_frames": total}
    trans = transitions_for(ctx, shots)
    timing.check_handles(round(ctx.cfg["handle_sec"] * timing.FPS), trans)
    timing.check_shot_lengths(shots, trans)

    run_step(ctx.manifest, "s04_shots", [durations, script, timing.settings_from_config(ctx.cfg), ctx.cfg["transitions"]],
             ctx.p("docs", "shot_plan.json"),
             lambda tmp: save_json_atomic(tmp, plan), qa.validate_json, min_bytes=2)

    fields = ["id", "kind", "chapter", "line_id", "start", "end", "len_frames", "gen_frames", "type",
              "camera_move", "is_reconstruction"]
    with open(ctx.p("docs", "shot_plan.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(shots)
    with open(ctx.p("docs", "timing.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item", "start_frame", "end_frame", "start_tc", "end_tc"])
        for s in shots:
            w.writerow([s["id"], s["start"], s["end"], timing.srt_time(s["start"]), timing.srt_time(s["end"])])

    runtime = total / timing.FPS
    lo, hi = ctx.cfg["target_seconds"]
    if not lo <= runtime <= hi:
        ctx.flag("shots", f"runtime {runtime:.1f}s is outside the target {lo}-{hi}s")
    return shots, starts, total


# ---------------------------------------------------------------- stage 5: keyframes
KEYFRAME_VERSION = "keyframe-v3-gen-res"   # bump when the stub keyframe changes


def keyframe_text(shot):
    """The words on a stub keyframe: the shot id and its idea (for silent shots, the chapter title)."""
    return f"{shot['id']}  {shot['visual_idea'][:60]}"


def render_keyframe(shot, path, size=(W, H), prof=None):
    """Keyframe drawn at the frame size itself, so nothing downstream has to stretch it. The text uses the
    language's own font (Devanagari or Nastaliq), so titles in Hindi or Urdu are drawn, not boxes."""
    prof = prof or languages.profile("en")
    rng = np.random.default_rng(shot["seed"])
    base = rng.integers(20, 90, size=3).astype(np.float32)
    top = base + rng.integers(40, 90, size=3)
    kw, kh = size
    y = np.linspace(0, 1, kh, dtype=np.float32)[:, None, None]
    grad = top[None, None, :] * (1 - y) + base[None, None, :] * y
    img = np.repeat(grad, kw, axis=1)
    img = img + rng.normal(0, 2.5, (kh, kw, 1)).astype(np.float32)   # fine film grain (visual bible)
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGB")
    d = ImageDraw.Draw(im)
    scale = min(kw, kh) / 1080
    font = load_font(prof, max(16, round(32 * scale)))
    text = shorten_to_fit(keyframe_text(shot), font, kw - 96)
    draw_checked(d, (48, 48), text, font, prof, (240, 230, 200), "la", (0, 0, kw, kh))
    im.save(path, format="PNG")


def s05_keyframes(ctx: Ctx, shots, vb):
    prof = languages.profile(ctx_language(ctx))
    gen = gen_size_of(ctx)                       # keyframes are drawn at the generated size (GEN_RES)
    for shot in shots:
        out = ctx.p("media", "keyframes", f"{shot['id']}.png")
        run_step(ctx.manifest, f"s05_keyframe:{shot['id']}",
                 [shot, vb, aspect_of(ctx), gen_res_of(ctx), prof.code, KEYFRAME_VERSION],
                 out, lambda tmp, s=shot: render_keyframe(s, tmp, gen, prof), qa.validate_png,
                 min_bytes=ctx.cfg["min_bytes"]["png"])
    ctx.flag("keyframes", STUB_NOTES["keyframes"])


# ---------------------------------------------------------------- stage 6: video candidates
def _native_size(img):
    with Image.open(img) as im:
        return im.size


def _candidate_vf(src, out, variant, n):
    """Filter for a zoom clip: zoompan at the source (generated) size, then lanczos to the output frame.

    The source is scaled to cover the zoom headroom and cropped, never stretched. The output is scaled to cover
    the frame and cropped to it, so a generated size that is not exactly the frame ratio is not distorted."""
    w, h = src
    ow, oh = out
    sw, sh = round(w * 4 / 3), round(h * 4 / 3)          # zoom headroom: 2560x1440 for 1920x1080 sources
    if variant == 1:
        z, x = "min(zoom+0.0010,1.25)", "iw/2-(iw/zoom/2)"
    elif variant == 2:
        z, x = "1.2", f"(iw-iw/zoom)*on/{n}"
    else:
        z, x = "min(zoom+0.0005,1.12)", "iw/2-(iw/zoom/2)"
    y = "ih/2-(ih/zoom/2)"
    vf = (f"scale={sw}:{sh}:force_original_aspect_ratio=increase,crop={sw}:{sh},"
          f"zoompan=z='{z}':x='{x}':y='{y}':d={n}:s={w}x{h}:fps=24,format=yuv420p")
    if (ow, oh) != (w, h):
        vf += f",scale={ow}:{oh}:flags=lanczos:force_original_aspect_ratio=increase,crop={ow}:{oh}"
    return vf


def _still_vf(src, out):
    """Filter for a still: the source covers the output frame (lanczos when it is scaled), cropped, never stretched."""
    (w, h), (ow, oh) = src, out
    flags = ":flags=lanczos" if (ow, oh) != (w, h) else ""
    return f"scale={ow}:{oh}{flags}:force_original_aspect_ratio=increase,crop={ow}:{oh},format=yuv420p,fps=24"


def render_candidate(ffmpeg, img, out, n, variant, size=None):
    """Zoom a keyframe into a clip. `size` is the output frame (default: the keyframe's own size); the keyframe is
    the generated footage, so a smaller keyframe is zoomed at its own size and then scaled up with lanczos."""
    src = _native_size(img)
    out_size = size or src
    cmd = [ffmpeg, "-v", "error", "-y", "-loop", "1", "-i", str(img), "-vf", _candidate_vf(src, out_size, variant, n),
           "-frames:v", str(n), "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
           "-pix_fmt", "yuv420p", str(out)]
    subprocess.run(cmd, check=True, capture_output=True, text=True)


def render_still(ffmpeg, img, out, n, size=None):
    src = _native_size(img)
    out_size = size or src
    cmd = [ffmpeg, "-v", "error", "-y", "-loop", "1", "-i", str(img),
           "-vf", _still_vf(src, out_size),
           "-frames:v", str(n),
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", str(out)]
    subprocess.run(cmd, check=True, capture_output=True, text=True)


def _overrides(ctx):
    f = ctx.p("docs", "overrides.json")
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def _video_index_path(ctx: Ctx, sid):
    return ctx.p("media", "video", "index", f"{sid}.json")


def _score(c, max_sharp):
    return round(0.35 * 1.0 + 0.25 * min(1.0, c["motion"] / 10) + 0.25 * 1.0 + 0.15 * (c["sharp"] / max_sharp), 4)


def _gate_candidate(path, n):
    if not qa.validate_video(path, expect_frames=n):
        return {"path": path, "pass": False, "motion": 0.0, "sharp": 0.0, "reason": "failed decode or frame-count gate"}
    motion = qa.motion(path)
    return {"path": path, "pass": motion > 1.0, "motion": motion, "sharp": qa.sharpness(path),
            "reason": "" if motion > 1.0 else "frozen or near-frozen"}


def _finished_candidate_path(ctx: Ctx, sid, name, rec):
    """Locate a candidate recorded in an earlier session by its saved hash, if the file is still valid."""
    from .state import sha256_file
    want, size = rec.get("file_sha256"), rec.get("bytes")
    if not want:
        return None
    place_file = _placement_path(ctx, sid)
    placed = None
    if place_file.exists():
        try:
            placed = json.loads(place_file.read_text(encoding="utf-8")).get("placed")
        except (json.JSONDecodeError, OSError):
            placed = None
    options = [ctx.p("media", "video", "candidates", f"{sid}_{name}.mp4"),
               ctx.p("media", "video", "rejected", f"{sid}_{name}.mp4")]
    if placed == name:
        options.append(ctx.p("media", "video", "selected", f"{sid}.mp4"))
    for p in options:
        if p.exists() and (size is None or p.stat().st_size == size) and sha256_file(p) == want:
            return p
    return None


def _candidate_on_disk(ctx: Ctx, sid, name, cache_key, path):
    """Return True when a finished candidate for these inputs can be reused (restoring it to staging)."""
    rec = ctx.manifest.candidate_valid(f"{sid}:{name}", cache_key) if cache_key else None
    if not rec:
        return False
    found = _finished_candidate_path(ctx, sid, name, rec)
    if found is None:
        return False
    if found != path:
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(found, path)
    return True


def _generate_candidates(ctx: Ctx, ffmpeg, shot, kf, on_candidate=None, cache_key=None):
    """Render candidates 1 and 2; if neither passes, try candidate 3; use the still only if all three fail.

    Candidates already recorded in the manifest for the same inputs are reused, never re-rendered.
    `on_candidate(cand)` is called right after each finished candidate so the manifest is saved atomically.
    """
    sid, n = shot["id"], shot["gen_frames"]
    frame = size_of(ctx)                      # the aspect ratio decides the frame; keyframes match it
    stage = ctx.p("media", "video", "candidates")
    stage.mkdir(parents=True, exist_ok=True)
    cands = []
    default, maximum = ctx.cfg["candidates_default"], ctx.cfg["candidates_max"]
    for k in range(1, maximum + 1):
        if k > default and any(c["pass"] for c in cands):
            break   # the extra candidates are only tried when the first ones all fail
        name = f"c{k}"
        path = stage / f"{sid}_{name}.mp4"
        if not _candidate_on_disk(ctx, sid, name, cache_key, path):
            render_candidate(ffmpeg, kf, path, n, k, frame)
        cand = dict(_gate_candidate(path, n), name=name)
        if cand["pass"] and qa.video_size(path) != frame:
            cand["pass"] = False
            cand["reason"] = f"wrong frame size (want {frame[0]}x{frame[1]})"
        cands.append(cand)
        if on_candidate:
            on_candidate(cand)
    max_sharp = max([c["sharp"] for c in cands] + [0.0]) or 1.0
    for c in cands:
        c["score"] = _score(c, max_sharp) if c["pass"] else 0.0
    if not any(c["pass"] for c in cands):
        still = stage / f"{sid}_still.mp4"
        if not _candidate_on_disk(ctx, sid, "still", cache_key, still):
            render_still(ffmpeg, kf, still, n, frame)
        if not qa.validate_video(still, expect_frames=n, expect_size=frame):
            raise ValidationError(f"{sid}: even the still fallback failed")
        cand = {"name": "still", "path": still, "pass": True, "motion": 0.0, "sharp": 0.0, "score": 0.0,
                "reason": "fallback: no generated candidate passed"}
        cands.append(cand)
        if on_candidate:
            on_candidate(cand)
    return cands


def _choose_winner(ctx: Ctx, sid, cands, want):
    names = [c["name"] for c in cands]
    if want is not None:
        if want in names:
            return want, "override"
        ctx.flag("video", f"{sid}: override '{want}' is not a candidate ({', '.join(names)}); automatic choice used")
    passing = [c for c in cands if c["pass"]]
    best = max(passing, key=lambda c: c.get("score", 0.0))
    return best["name"], ("fallback still" if best["name"] == "still" else "highest passing score")


VIDEO_VERSION = "zoompan-v5-gen-res"   # bump when the candidate renderer or its scoring changes


def _placement_path(ctx: Ctx, sid):
    return ctx.p("media", "video", "index", f"{sid}.placement.json")


def _clear_shot_outputs(ctx: Ctx, sid):
    """Generation resets a shot: its old selection and candidate pool are removed."""
    sel = ctx.p("media", "video", "selected", f"{sid}.mp4")
    if sel.exists():
        sel.unlink()
    rej = ctx.p("media", "video", "rejected")
    if rej.exists():
        for old in rej.glob(f"{sid}_*.mp4"):
            old.unlink()
    if _placement_path(ctx, sid).exists():
        _placement_path(ctx, sid).unlink()


def _stash_pool(ctx: Ctx, sid, cands):
    """Every generated candidate goes to rejected/ under its name. Selection moves the winner out."""
    rej = ctx.p("media", "video", "rejected")
    rej.mkdir(parents=True, exist_ok=True)
    for c in cands:
        os.replace(c["path"], rej / f"{sid}_{c['name']}.mp4")


def select_candidate(ctx: Ctx, sid, idx, want):
    """Make the winner the only file in selected/ for this shot. Moves files; never renders.

    Idempotent and safe to interrupt: the displaced winner goes back to rejected/ first, then the new
    winner moves into selected/. The placement record is saved after each move.
    """
    cands = idx["candidates"]
    winner, reason = _choose_winner(ctx, sid, cands, want)
    place_file = _placement_path(ctx, sid)
    place = json.loads(place_file.read_text(encoding="utf-8")) if place_file.exists() else {"placed": None}
    sel = ctx.p("media", "video", "selected", f"{sid}.mp4")
    rej = ctx.p("media", "video", "rejected")

    if place.get("placed") == winner and sel.exists():
        place["reason"] = reason
        save_json_atomic(place_file, place)
        return winner, reason
    if place.get("placed") == winner and not sel.exists():
        raise ValidationError(f"{sid}: {winner} is recorded as selected but selected/ is empty; regenerate the shot")

    if place.get("placed") and sel.exists():
        rej.mkdir(parents=True, exist_ok=True)
        os.replace(sel, rej / f"{sid}_{place['placed']}.mp4")
        place["placed"] = None
        save_json_atomic(place_file, place)

    src = rej / f"{sid}_{winner}.mp4"
    if not src.exists():
        raise ValidationError(f"{sid}: candidate {winner} is missing from rejected/; regenerate the shot")
    sel.parent.mkdir(parents=True, exist_ok=True)
    os.replace(src, sel)
    place = {"placed": winner, "reason": reason}
    save_json_atomic(place_file, place)
    return winner, reason


ENGINE_VERSION = "engines-v1"   # bump when the scene renderer changes


def generation_inputs(ctx: Ctx, shot, kf_hash):
    """What a shot's generated clip depends on. An engine scene depends on its spec, not on a keyframe."""
    if shot.get("engine"):
        return [json.dumps(shot["engine"], sort_keys=True), shot["gen_frames"], aspect_of(ctx),
                ctx_language(ctx), ENGINE_VERSION]
    return [kf_hash, shot["gen_frames"], shot["seed"], VIDEO_VERSION, aspect_of(ctx), gen_res_of(ctx)]


def engine_candidates(ctx: Ctx, ffmpeg, shot, on_candidate=None, cache_key=None):
    """The one candidate of a scene shot: a code-drawn clip, named c1, with the same fields as an AI candidate."""
    sid = shot["id"]
    stage = ctx.p("media", "video", "candidates")
    stage.mkdir(parents=True, exist_ok=True)
    path = stage / f"{sid}_c1.mp4"
    if not _candidate_on_disk(ctx, sid, "c1", cache_key, path):
        engines.render_clip(shot["engine"], path, shot["gen_frames"], size_of(ctx), ctx_language(ctx),
                            ffmpeg)
    cand = {"name": "c1", "path": path, "pass": True, "motion": qa.motion(path), "sharp": qa.sharpness(path),
            "score": 1.0, "reason": "code-drawn scene (engines.py)", "note": ""}
    if on_candidate:
        on_candidate(cand)
    return [cand]


def s06_video(ctx: Ctx, shots, kf_hashes):
    """Two steps per shot. Generation keys only on its real inputs, so an override never re-renders.
    Selection then moves files to match the override (or the automatic choice)."""
    ffmpeg = find_bin("ffmpeg")
    overrides = _overrides(ctx)
    for shot in shots:
        sid = shot["id"]
        kf = ctx.p("media", "keyframes", f"{sid}.png")
        gen_out = _video_index_path(ctx, sid)
        gen_inputs = generation_inputs(ctx, shot, kf_hashes[sid])

        cache_key = sha256_of(*gen_inputs)

        def remember(cand, sid=sid, cache_key=cache_key):
            from .state import sha256_file
            ctx.manifest.set_candidate(f"{sid}:{cand['name']}", cache_key, cand["path"],
                                       sha256_file(cand["path"]), cand["path"].stat().st_size)

        def produce(tmp, shot=shot, kf=kf, sid=sid, cache_key=cache_key):
            if shot.get("engine"):
                cands = engine_candidates(ctx, ffmpeg, shot, on_candidate=remember, cache_key=cache_key)
            else:
                cands = _generate_candidates(ctx, ffmpeg, shot, kf, on_candidate=remember, cache_key=cache_key)
            _clear_shot_outputs(ctx, sid)
            _stash_pool(ctx, sid, cands)
            save_json_atomic(tmp, {
                "shot": sid, "seed": shot["seed"],
                "candidates": [{"name": c["name"], "pass": c["pass"], "score": c.get("score", 0.0),
                                "motion": round(c["motion"], 3), "sharpness": round(c["sharp"], 2),
                                "note": c["reason"]} for c in cands],
            })

        run_step(ctx.manifest, f"s06_gen:{sid}", gen_inputs, gen_out, produce,
                 qa.validate_json, min_bytes=ctx.cfg["min_bytes"]["json"])
        idx = json.loads(gen_out.read_text(encoding="utf-8"))
        winner, reason = select_candidate(ctx, sid, idx, overrides.get(sid))
        if reason == "fallback still":
            ctx.flag("video", f"{sid}: no candidate passed; still fallback used (needs review)")
        if not qa.validate_video(ctx.p("media", "video", "selected", f"{sid}.mp4"),
                                 expect_frames=shot["gen_frames"], expect_size=size_of(ctx)):
            raise ValidationError(f"{sid}: selected clip failed validation")
        ctx.manifest.steps[f"s06_select:{sid}"] = {
            "hash": sha256_of(gen_inputs, overrides.get(sid), winner), "status": "done",
            "path": f"media/video/selected/{sid}.mp4"}
        ctx.manifest.save()
    staging = ctx.p("media", "video", "candidates")
    if staging.exists():
        for leftover in staging.glob("*.mp4"):
            leftover.unlink()
    rows = []
    for shot in shots:
        sid = shot["id"]
        f = _video_index_path(ctx, sid)
        if not f.exists():
            continue
        idx = json.loads(f.read_text(encoding="utf-8"))
        place = json.loads(_placement_path(ctx, sid).read_text(encoding="utf-8"))
        for c in idx["candidates"]:
            chosen = c["name"] == place["placed"]
            rows.append({"shot": sid, "candidate": c["name"], "seed": idx["seed"], "score": c["score"],
                         "motion": c["motion"], "sharpness": c["sharpness"], "pass": c["pass"],
                         "reason": place["reason"] if chosen else (c["note"] or "not selected")})
    with open(ctx.p("docs", "scores.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["shot", "candidate", "seed", "score", "motion", "sharpness", "pass", "reason"])
        w.writeheader()
        w.writerows(rows)
    gw, gh = gen_size_of(ctx)
    fw, fh = size_of(ctx)
    ctx.flag("video", f"generated footage {gw}x{gh} ({gen_res_of(ctx)}), scaled to {fw}x{fh} with lanczos")
    ctx.flag("video", STUB_NOTES["video"])
    ctx.flag("video", STUB_NOTES["upscale"])


# ---------------------------------------------------------------- stage 7: graphics
def readme_text(p: languages.Profile) -> str:
    """README.txt for the bundle. The caption font section is per language."""
    fonts = {
        "en": "Any font installed on your machine. No special font is needed for English captions.",
        "hi": ("Install Noto Sans Devanagari (OFL-1.1; file fonts/NotoSansDevanagari in the project) on this "
               "computer before opening the project. Set the caption or Essential Graphics text style to "
               "\"Noto Sans Devanagari\", and keep the text direction left to right."),
        "ur": ("Install Noto Nastaliq Urdu (OFL-1.1; file fonts/NotoNastaliqUrdu in the project) before opening the "
               "project. Set the caption or Essential Graphics text style to \"Noto Nastaliq Urdu\" and the "
               "paragraph direction to right to left. Premiere's Nastaliq shaping is NOT VERIFIED here."),
    }[p.code]
    return f"""DOCUMENTARY PACKAGE ({p.name})

1. Extract the whole archive (keep folder structure).
2. Run fix_paths.py (needs Python):  python premiere/fix_paths.py "<full path to project_bundle>"
   Or relink media in Premiere when it asks.
3. In Premiere Pro 2024: File > Import > premiere/timeline.xml
4. Import premiere/subtitles.srt and drag it to the timeline. Both files are UTF-8.
5. Colour grade, check titles, then Save As (.prproj).

Caption font settings
- {fonts}
- Premiere Pro rendering of this language is NOT VERIFIED until someone tests it on a real machine.
{"- Urdu narration comes from recordings/ur/<line_id>.wav (NOT VERIFIED TTS); nothing is generated in its place." if p.code == "ur" else ""}
{"- Text in this language is a PLACEHOLDER translation: a native speaker must review it before publishing." if p.placeholder else ""}

Check docs/qa_report.md before publishing. Items marked as stubs are placeholders.
"""


def s07_graphics(ctx: Ctx, script: dict):
    p = languages.profile(ctx_language(ctx))
    require_raqm()                                   # fails before any picture is drawn
    title = script["title"]
    for ch in script["chapters"]:
        out = ctx.p("media", "graphics", f"title_{ch['id']}.png")
        run_step(ctx.manifest, f"s07_title:{ch['id']}", [ch, title, p.code, p.font_regular, p.font_bold,
                                                         aspect_of(ctx)], out,
                 lambda tmp, ch=ch: render_title(ch, title, tmp, p, size_of(ctx)), qa.validate_png,
                 min_bytes=ctx.cfg["min_bytes"]["png"])
    out = ctx.p("media", "graphics", "label_ai_reconstruction.png")
    label = p.label_ai_reconstruction
    run_step(ctx.manifest, "s07_label", [label, "v2", p.code, p.font_bold, aspect_of(ctx)], out,
             lambda tmp: render_label(tmp, label, p, size_of(ctx)),
             lambda path: Image.open(path).size == size_of(ctx), min_bytes=1000)
    ctx.flag("graphics", STUB_NOTES["text"])
    if p.placeholder:
        ctx.flag("graphics", f"{p.name} text is a placeholder translation; a native speaker must review it")


# ---------------------------------------------------------------- stage 8: sound
def _sound_arrays(ctx: Ctx, starts: dict, total: int, fade_sec: float):
    n = total * SPS
    narr = np.zeros(n, dtype=np.float32)
    for ln_id, start in starts.items():
        data, _ = sf.read(ctx.p("media", "audio", "narration", f"{ln_id}.wav"), dtype="float32")
        s0 = start * SPS
        L = min(len(data), n - s0)
        narr[s0:s0 + L] += data[:L]
    rng = np.random.default_rng(7)
    brown = np.cumsum(rng.normal(0, 1, n))
    brown -= np.linspace(brown[0], brown[-1], n)
    amb = (brown / np.max(np.abs(brown)) * 0.03).astype(np.float32)
    t = np.arange(n, dtype=np.float32) / SR
    fade = np.minimum(1.0, np.minimum(t, t[-1] - t) / 2.0)
    lfo = 0.8 + 0.2 * np.sin(2 * np.pi * 0.05 * t)
    music = (0.04 * (np.sin(2 * np.pi * 110 * t) + 0.7 * np.sin(2 * np.pi * 165 * t) + 0.5 * np.sin(2 * np.pi * 220 * t))
             * fade * lfo).astype(np.float32)
    env = uniform_filter1d(np.abs(narr), size=SR // 4)
    gain = (1.0 - 0.75 * np.clip(env * 40, 0, 1)).astype(np.float32)   # duck 75% under narration
    music_d = music * gain
    edge = np.minimum(1.0, np.minimum(t, t[-1] - t) / fade_sec).astype(np.float32)   # fade in and out
    narr, music_d, amb = narr * edge, music_d * edge, amb * edge
    raw = narr + music_d + amb
    peak = float(np.max(np.abs(raw))) or 1.0
    target_rms = 10 ** (-20 / 20)
    rms = float(np.sqrt(np.mean(raw.astype(np.float64) ** 2))) or 1e-9
    level = min(target_rms / rms, 0.95 / peak)   # one gain for the whole mix
    # The stems carry the same gain as the master, so the timeline's stems sum to the preview mix.
    stems = {"narration_mix": narr * level, "music_ducked": music_d * level, "ambience": amb * level}
    master = stems["narration_mix"] + stems["music_ducked"] + stems["ambience"]
    return {"narration_mix": stems["narration_mix"].astype(np.float32),
            "music_ducked": stems["music_ducked"].astype(np.float32),
            "ambience": stems["ambience"].astype(np.float32), "mix_master": master.astype(np.float32)}


def s08_sound(ctx: Ctx, starts: dict, total: int, durations: dict):
    arrays = None
    for name in ("narration_mix", "music_ducked", "ambience", "mix_master"):
        out = ctx.p("media", "audio", {"narration_mix": "narration_mix.wav", "music_ducked": "music/music_ducked.wav",
                                       "ambience": "ambience/ambience.wav", "mix_master": "mix_master.wav"}[name])

        def produce(tmp, name=name):
            nonlocal arrays
            if arrays is None:
                arrays = _sound_arrays(ctx, starts, total, ctx.cfg["transitions"]["fade_sec"])
            sf.write(tmp, arrays[name], SR, format="WAV", subtype="FLOAT")

        run_step(ctx.manifest, f"s08_sound:{name}", sound_inputs(ctx, name, starts, total, durations), out, produce,
                 lambda p: qa.validate_wav(p), min_bytes=ctx.cfg["min_bytes"]["wav"])
    # One narration file per line for the timeline: an exact slice of narration_mix.wav (same level as the preview),
    # whole frames long. The stem is read once, lazily, for all the lines.
    mix_path = ctx.p("media", "audio", "narration_mix.wav")
    mix_cache = []
    for ln_id, start in starts.items():
        n_frames = int(round(durations[ln_id] * timing.FPS))

        def produce_line(tmp, ln_id=ln_id, start=start, n_frames=n_frames):
            if not mix_cache:
                mix_cache.append(sf.read(mix_path, dtype="float32")[0])
            want = n_frames * SPS
            seg = mix_cache[0][start * SPS:start * SPS + want]
            if len(seg) != want:
                raise ValidationError(f"{ln_id} runs past the end of the timeline")
            sf.write(tmp, seg, SR, format="WAV", subtype="FLOAT")

        run_step(ctx.manifest, f"s08_line:{ln_id}", [file_digest(mix_path), start, n_frames],
                 ctx.p("media", "audio", "narration_lines", f"{ln_id}.wav"), produce_line,
                 lambda p: qa.validate_wav(p), min_bytes=ctx.cfg["min_bytes"]["wav"])
    # Audit: every narration line audible, music present, silent gaps reported.
    audit = {"lines": {}, "music_rms": None, "silent_gaps_s": []}
    music, _ = sf.read(ctx.p("media", "audio", "music", "music_ducked.wav"), dtype="float32")
    audit["music_rms"] = float(np.sqrt(np.mean(music.astype(np.float64) ** 2)))
    if audit["music_rms"] < 1e-4:
        raise ValidationError("audio audit: music is missing")
    narr, _ = sf.read(ctx.p("media", "audio", "narration_mix.wav"), dtype="float32")
    for ln_id, start in starts.items():
        seg = narr[start * SPS:start * SPS + int(durations[ln_id] * SR)]
        r = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2))) if seg.size else 0.0
        audit["lines"][ln_id] = {"rms": r, "audible": r >= ctx.cfg["tts"]["min_rms"]}
        if not audit["lines"][ln_id]["audible"]:
            raise ValidationError(f"audio audit: {ln_id} is not audible")
    quiet = np.abs(narr) < 1e-4
    run_len, run_start = 0, 0
    for i, q in enumerate(quiet[::SPS]):   # frame-resolution scan
        if q:
            if run_len == 0:
                run_start = i
            run_len += 1
        else:
            if run_len / timing.FPS >= 2.0:
                audit["silent_gaps_s"].append([round(run_start / timing.FPS, 2), round(run_len / timing.FPS, 2)])
            run_len = 0
    save_json_atomic(ctx.p("docs", "audio_audit.json"), audit)
    ctx.flag("sound", STUB_NOTES["music"])
    ctx.flag("sound", STUB_NOTES["lufs"])


# ---------------------------------------------------------------- stage 9: finish (preview)
def s09_finish(ctx: Ctx, shots, total: int):
    ffmpeg = find_bin("ffmpeg")
    clips = [ctx.p("media", "video", "selected", f"{sh['id']}.mp4") for sh in shots]
    master = ctx.p("media", "audio", "mix_master.wav")
    out = ctx.bundle / "preview.mp4"
    trans = transitions_for(ctx, shots)
    fade = fade_frames(ctx.cfg)
    script = json.loads(ctx.p("docs", "script.json").read_text(encoding="utf-8"))
    overlays = preview_overlays(ctx.bundle, shots, script)

    def produce(tmp):
        build_preview(ffmpeg, shots, trans, fade, clips, master, tmp, total, ctx.temp / "preview_parts",
                      size=size_of(ctx), overlays=overlays)

    run_step(ctx.manifest, "s09_finish:preview", finish_inputs(ctx, shots, total, overlays), out, produce,
             lambda p: qa.validate_video(p, expect_frames=total, expect_size=size_of(ctx)),
             min_bytes=ctx.cfg["min_bytes"]["mp4"])


# ---------------------------------------------------------------- stage 10: export
def build_sequence(bundle, shots, starts, script, durations, total, transitions=(), fade_frames=0, size=(W, H)):
    """The sequence as xml_export needs it. Tracks: V1 shots, V2 titles and AI-reconstruction labels,
    A1 one narration clip per line, A2 ambience, A4 music. Clip names carry their track and shot
    ("V1 · S001 · ..."). Markers sit at chapter starts. Bins: Shots, Titles and labels, Narration lines,
    Music and ambience, and Alternate takes (rejected video candidates and unchosen narration takes).
    Clips that share a file all agree on its length."""
    def p(*parts):
        return Path(bundle).joinpath(*parts)

    fps = timing.FPS
    lines = script["lines"]
    chapters = script["chapters"]
    shot_by_id = {s["id"]: s for s in shots}
    # One shared label file for every reconstruction shot: its length is the longest shot.
    label_frames = max(s["len_frames"] for s in shots)
    v1, v2 = [], []
    for s in shots:
        head = s.get("media_in", 0)   # the shot starts after its head handle
        idea = (s.get("visual_idea") or s.get("kind") or "").strip()[:60]
        if s.get("engine"):
            idea = f"engine {s['engine']['kind']} · {idea}"
        v1.append({"id": f"v1_{s['id']}", "name": f"V1 · {s['id']} · {idea}", "start": s["start"], "end": s["end"],
                   "in": head, "out": head + s["len_frames"], "media_frames": s["gen_frames"],
                   "path": p("media", "video", "selected", f"{s['id']}.mp4"), "file_id": f"file_{s['id']}"})
        if s["is_reconstruction"]:
            v2.append({"id": f"v2_lbl_{s['id']}", "name": f"V2 · AI reconstruction label · {s['id']}",
                       "start": s["start"], "end": s["end"], "in": 0, "out": s["len_frames"],
                       "media_frames": label_frames,
                       "path": p("media", "graphics", "label_ai_reconstruction.png"), "file_id": "file_label"})
    for ch in chapters:
        first = next(s for s in shots if s["chapter"] == ch["id"])
        v2.append({"id": f"v2_title_{ch['id']}", "name": f"V2 · Title · {ch['title']}", "start": first["start"],
                   "end": first["start"] + 48, "in": 0, "out": 48, "media_frames": 48,
                   "path": p("media", "graphics", f"title_{ch['id']}.png"), "file_id": f"file_title_{ch['id']}"})
    # A1: one narration clip per line, at the line's start, as long as the line (exact slices of the stem).
    a1 = []
    for ln in lines:
        lid = ln["id"]
        if lid not in starts:
            continue
        n = int(round(durations[lid] * fps))
        a1.append({"id": f"a1_{lid}", "name": f"A1 · {lid} narration", "start": starts[lid],
                   "end": starts[lid] + n, "in": 0, "out": n, "media_frames": n,
                   "path": p("media", "audio", "narration_lines", f"{lid}.wav"), "file_id": f"file_{lid}"})
    a2 = [{"id": "a2_amb", "name": "A2 · Ambience", "start": 0, "end": total, "in": 0, "out": total,
           "media_frames": total, "path": p("media", "audio", "ambience", "ambience.wav"), "file_id": "file_amb"}]
    a4 = [{"id": "a4_music", "name": "A4 · Music (ducked)", "start": 0, "end": total, "in": 0, "out": total,
           "media_frames": total, "path": p("media", "audio", "music", "music_ducked.wav"), "file_id": "file_music"}]
    # Transitions are centred on the cut: the outgoing clip uses the tail half, the incoming the head half.
    xml_trans = []
    for t in transitions:
        after, before = timing.transition_split(t["frames"])
        xml_trans.append({"track": "V1", "start": t["cut"] - before, "end": t["cut"] + after,
                          "alignment": "center", "kind": t["kind"],
                          "effect": "Cross Dissolve" if t["kind"] == "dissolve" else "Dip to Black"})
    if fade_frames:
        xml_trans.append({"track": "V1", "start": 0, "end": fade_frames, "alignment": "start-black",
                          "kind": "fade", "effect": "Dip to Black"})
        xml_trans.append({"track": "V1", "start": total - fade_frames, "end": total, "alignment": "end-black",
                          "kind": "fade", "effect": "Dip to Black"})
    markers = []
    for ch in chapters:
        first = next(s for s in shots if s["chapter"] == ch["id"])
        markers.append({"name": ch["title"], "comment": ch["id"], "frame": first["start"]})
    # Bins. Alternate takes: rejected video candidates (named <shot>_c<n>) and unchosen narration takes.
    alt_video = []
    for f in sorted(p("media", "video", "rejected").glob("*.mp4")):
        sid = f.stem.rsplit("_", 1)[0]
        if sid in shot_by_id:
            alt_video.append({"id": f"alt_{f.stem}", "name": f"Alt video · {f.stem}", "media_frames":
                              shot_by_id[sid]["gen_frames"], "path": f, "file_id": f"file_alt_{f.stem}"})
    alt_narration = []
    for f in sorted(p("media", "audio", "takes").glob("*.wav")):
        lid = f.stem.rsplit("_take", 1)[0]
        if lid in durations:
            alt_narration.append({"id": f"alt_{f.stem}", "name": f"Alt narration · {f.stem}",
                                  "media_frames": int(round(durations[lid] * fps)), "path": f,
                                  "file_id": f"file_alt_{f.stem}"})
    bins = [
        {"name": "Shots", "clips": v1},
        {"name": "Titles and labels", "clips": v2},
        {"name": "Narration lines", "clips": a1},
        {"name": "Music and ambience", "clips": a2 + a4},
        {"name": "Alternate takes", "clips": [], "bins": [
            {"name": "Video", "clips": alt_video},
            {"name": "Narration", "clips": alt_narration}]},
    ]
    return {"name": script["title"], "total_frames": total, "size": tuple(size), "transitions": xml_trans,
            "video": {"V1": v1, "V2": v2}, "audio": {"A1": a1, "A2": a2, "A4": a4},
            "markers": markers, "bins": bins}


def s10_export(ctx: Ctx, shots, starts, script, durations, total):
    lines = script["lines"]
    seq = build_sequence(ctx.bundle, shots, starts, script, durations, total,
                         transitions=transitions_for(ctx, shots), fade_frames=fade_frames(ctx.cfg),
                         size=size_of(ctx))
    subs = [(starts[ln["id"]], starts[ln["id"]] + round(durations[ln["id"]] * timing.FPS), ln["text"])
            for ln in lines]

    tl = ctx.p("premiere", "timeline.xml")

    def produce(tmp):
        xml_export.write_timeline(seq, tmp)

    def validate(p):
        xml_export.validate_timeline(p, seq, total)
        return True

    run_step(ctx.manifest, "s10_export:timeline", export_inputs(ctx, seq), tl, produce, validate,
             min_bytes=ctx.cfg["min_bytes"]["xml"])
    run_step(ctx.manifest, "s10_export:srt", [subs, export_inputs(ctx, seq)], ctx.p("premiere", "subtitles.srt"),
             lambda tmp: xml_export.write_srt(subs, tmp), lambda p: p.stat().st_size > 10, min_bytes=2)
    fix = ctx.p("premiere", "fix_paths.py")
    fix.write_text(xml_export.fix_paths_script(), encoding="utf-8")
    ctx.manifest.data["built_root"] = str(ctx.bundle)
    ctx.manifest.save()


# ---------------------------------------------------------------- stage 11: package
def s11_package(ctx: Ctx, script: dict, claims: dict):
    steps = ctx.manifest.steps
    nr = sorted(k for k, v in steps.items() if v.get("status") == "needs_review")
    stubs = "\n".join(f"- **{k}**: {v}" for k, v in STUB_NOTES.items())
    models = "\n".join(f"- {k}: " + (", ".join(f"{a} {b}" for a, b in v.items()) if isinstance(v, dict) else v)
                       for k, v in ctx.cfg["models"].items())
    flags = "\n".join(f"- [{s}] {m}" for s, m in ctx.flags) or "- none"
    qa_md = f"""# QA report

Mode: {'DRY RUN (CPU stubs, auto-approved gates)' if ctx.dry_run else 'real run'}

## Configured models (config.yaml; only the CPU stubs ran in this build)
{models}

## Stub backends in this build (NOT real model output)
{stubs}

## Flags
{flags}

## Needs review
{chr(10).join('- ' + k for k in nr) or '- none'}

## Validations run
- JSON schema for claims and script; every cited claim exists and is sourced
- WER allowance and speech levels for every narration line (spec 7)
- Shot formula and frame rule (spec 8), resume hashes (spec 3)
- Media: ffprobe + full decode for every video; PNG not-blank checks
- Timeline: XML parses, every pathurl exists, no overlaps, in/out inside media, duration within 1 frame
- Archive: CRC test, file list, SHA-256 per file
"""
    (ctx.p("docs", "qa_report.md")).write_text(qa_md, encoding="utf-8")
    (ctx.p("docs", "licenses.md")).write_text("""# Licenses

Dry-run assets are generated locally by the stubs in pipeline/stages.py (no third-party media).

Candidate models (not run in this build):
- Kokoro-82M: Apache-2.0 (weights and code)
- Chatterbox Multilingual v3: MIT code and weights; upstream retired Aug 2026; outputs not watermarked
  in the ONNX builds; clone only voices you have rights to
- FLUX.2 klein 4B: Apache-2.0
- HunyuanVideo 1.5: Tencent Hunyuan Community License; does NOT apply in the EU, UK or South Korea
- Wan 2.2 TI2V-5B: Apache-2.0 (fallback; 24 GB VRAM floor)
- Real-ESRGAN: BSD-3-Clause (ncnn build MIT)
- faster-whisper / Whisper large-v3-turbo: MIT
- piper-voice-ur-fasih (Urdu candidate): MIT, trained on a dataset whose terms need review
""", encoding="utf-8")
    (ctx.bundle / "README.txt").write_text(readme_text(languages.profile(ctx_language(ctx))), encoding="utf-8")
    _contact_sheet(ctx)
    save_json_atomic(ctx.p("logs", "flags.json"), ctx.flags)
    suffix = ctx.bundle.name[len("project_bundle"):]          # "" for en, "_hi" / "_ur" otherwise
    archive, report = pkg.make_archive(ctx.bundle, ctx.bundle.parent / f"releases{suffix}")
    return archive, report


def _contact_sheet(ctx: Ctx):
    files = sorted((ctx.p("media", "keyframes")).glob("*.png"))
    if not files:
        return
    cols, cell = 4, 320                       # each frame is fitted inside a 320x320 cell, never stretched
    rows = (len(files) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell, rows * (cell + 24)), (20, 20, 20))
    d = ImageDraw.Draw(sheet)
    lang = languages.profile(ctx_language(ctx))
    f = load_font(lang, 16)
    for i, p in enumerate(files):
        with Image.open(p) as im:
            t = im.convert("RGB")
            t.thumbnail((cell, cell))
        x, y = (i % cols) * cell, (i // cols) * (cell + 24)
        sheet.paste(t, (x + (cell - t.width) // 2, y + (cell - t.height) // 2))
        label = shorten_to_fit(p.stem, f, cell - 12)
        if label != p.stem:
            ctx.flag("contact_sheet", f"label {p.stem} shortened to fit its tile")
        d.text((x + 6, y + cell + 3), label, font=f, fill=(230, 230, 230))
    sheet.save(ctx.bundle / "contact_sheet.jpg", format="JPEG", quality=88)


# ---------------------------------------------------------------- existing bundles (export / package)
EXPORT_FILES = [("project_manifest.json",), ("docs", "script.json"), ("docs", "shot_plan.json"),
                ("docs", "narration.json"), ("media", "audio", "mix_master.wav"),
                ("media", "audio", "ambience", "ambience.wav"), ("media", "audio", "music", "music_ducked.wav"),
                ("media", "graphics", "label_ai_reconstruction.png")]
PACKAGE_FILES = [("premiere", "timeline.xml"), ("premiere", "subtitles.srt"), ("premiere", "fix_paths.py"),
                 ("preview.mp4",), ("docs", "shot_plan.csv"), ("docs", "timing.csv"), ("docs", "scores.csv")]


def bundle_problems(ctx: Ctx, command: str):
    """Everything `command` needs from an existing bundle. Returns the missing relative paths."""
    b = ctx.bundle
    needed = [tuple(p) for p in EXPORT_FILES] if command == "export" else [tuple(p) for p in PACKAGE_FILES]
    missing = ["/".join(p) for p in needed if not b.joinpath(*p).exists()]
    if command == "export" and not missing:
        shots = json.loads(b.joinpath("docs", "shot_plan.json").read_text(encoding="utf-8"))["shots"]
        narr = json.loads(b.joinpath("docs", "narration.json").read_text(encoding="utf-8"))
        script = json.loads(b.joinpath("docs", "script.json").read_text(encoding="utf-8"))
        for sh in shots:
            rel = f"media/video/selected/{sh['id']}.mp4"
            if not b.joinpath(*rel.split("/")).exists():
                missing.append(rel)
        for ln in script["lines"]:
            rel = f"media/audio/narration/{ln['id']}.wav"
            if not b.joinpath(*rel.split("/")).exists():
                missing.append(rel)
        for ch in script["chapters"]:
            rel = f"media/graphics/title_{ch['id']}.png"
            if not b.joinpath(*rel.split("/")).exists():
                missing.append(rel)
        for ln in script["lines"]:
            if ln["id"] not in narr:
                missing.append(f"docs/narration.json entry for {ln['id']}")
    return missing


def load_bundle_state(ctx: Ctx):
    """Script, shots, line starts, total frames and durations, all read from the bundle's own records."""
    b = ctx.bundle
    script = json.loads(b.joinpath("docs", "script.json").read_text(encoding="utf-8"))
    plan = json.loads(b.joinpath("docs", "shot_plan.json").read_text(encoding="utf-8"))
    narr = json.loads(b.joinpath("docs", "narration.json").read_text(encoding="utf-8"))
    durations = {k: v["duration"] for k, v in narr.items()}
    return script, plan["shots"], plan["line_starts"], plan["total_frames"], durations


# ---------------------------------------------------------------- orchestration
def run_all(ctx: Ctx):
    check_renderer_settings(ctx.cfg)
    ctx.manifest.data["built_root"] = str(ctx.bundle)
    ensure_overrides(ctx)   # exists before the first gate digests it, so every run digests the same content
    claims = s01_research(ctx)
    script = s02_script(ctx, claims)
    gate(ctx, "facts_and_script")
    vb = s02b_visual_bible(ctx, script)
    gate(ctx, "visual_bible")
    durations = s03_narration(ctx, script)
    shots, starts, total = s04_shots(ctx, script, durations)
    s05_keyframes(ctx, shots, vb)
    kf_hashes = {s["id"]: ctx.manifest.steps[f"s05_keyframe:{s['id']}"]["hash"] for s in shots}
    s06_video(ctx, shots, kf_hashes)
    gate(ctx, "candidates")
    s07_graphics(ctx, script)
    s08_sound(ctx, starts, total, durations)
    s09_finish(ctx, shots, total)
    s10_export(ctx, shots, starts, script, durations, total)
    return s11_package(ctx, script, claims)
