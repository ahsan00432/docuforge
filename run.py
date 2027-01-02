#!/usr/bin/env python3
"""DocuForge entry point.

  python run.py preflight                  check tools, disk and GPUs
  python run.py dry-run [--out DIR]        full CPU pipeline with stub models; gates auto-approved (flagged)
  python run.py export [--out DIR]         rebuild timeline.xml and SRT from an existing bundle (no media changes)
  python run.py package [--out DIR]        write a new versioned archive from an existing bundle
  python run.py approve GATE [--out DIR]   record approval of the current content of a gate
  python run.py run | resume               real run: needs TOPIC, LANGUAGE, SOURCES, LENGTH (GPU backends not in this build)

Exit codes: 0 done, 2 config, environment or incomplete-bundle problem, 3 waiting at a human gate.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from pipeline import stages as S  # noqa: E402
from pipeline.layout import layout_for  # noqa: E402
from pipeline.aspect import ASPECTS, DEFAULT as DEFAULT_ASPECT, frame_size  # noqa: E402
from pipeline.errors import GateRequired, TimeBudgetExceeded  # noqa: E402
from pipeline.resources import preflight  # noqa: E402
from pipeline.state import Manifest, save_json_atomic  # noqa: E402
from pipeline import restore as R  # noqa: E402
from pipeline import model_fetch as M  # noqa: E402

# ===== EDIT HERE =====
PROMPT = ""            # documentary idea, may be multi-line
LANGUAGE = None        # "en" | "hi" | "ur"
SOURCES = []           # files or URLs
LENGTH_MINUTES = None
SAMPLE = None         # "pump" | "lighthouse": which fixture set a dry run uses (its facts are placeholders)
GEN_RES = None        # "360p" | "480p": resolution of the generated footage; empty = 360p
ASPECT = None         # "16:9" | "9:16" | "1:1"; empty = use config.yaml (default 16:9)
RESTORE_FROM = None   # optional: folder holding a previous out/ (e.g. an attached Kaggle output); searched first
MAX_HOURS = 11.0      # stop safely before the session limit (Kaggle GPU sessions end at 12 h)
# =====================
# Precedence: command line (--prompt, --prompt-file, --language) > the block above > config.yaml.
# Empty values ("", None, []) do not override the next level down.

LANGUAGES = ("en", "hi", "ur")
SAMPLES = ("pump", "lighthouse")
GEN_RES_CHOICES = ("360p", "480p")
DEFAULT_GEN_RES = "360p"
SESSION_START = time.monotonic()   # this session's start; MAX_HOURS is counted from here
STOP_MARGIN_SEC = 15 * 60          # no new item starts inside this margin before the limit
STOPPED_EXIT = 4                   # exit code: stopped safely before the limit; run again to continue


def temp_dir_for(out: Path, default_temp: Path) -> Path:
    """Scratch folder. Kaggle output (/kaggle/working) keeps scratch in /kaggle/temp, never in the output folder.
    DOCUFORGE_TEMP overrides the root. Local runs keep the layout's own temp folder."""
    override = os.environ.get("DOCUFORGE_TEMP")
    if override:
        return Path(override) / Path(default_temp).name
    if Path(out).resolve() == Path("/kaggle/working"):
        return Path("/kaggle/temp") / Path(default_temp).name
    return Path(default_temp)


def session_deadline() -> float:
    """Monotonic time after which no new item starts. Items already running are finished, then state is saved."""
    return SESSION_START + MAX_HOURS * 3600 - STOP_MARGIN_SEC


def default_out() -> Path:
    if os.environ.get("PIPE_OUT"):
        return Path(os.environ["PIPE_OUT"])
    k = Path("/kaggle/working")
    return k if k.exists() else ROOT / "out"


def write_progress(bundle: Path, manifest: Manifest, status: str, note: str = ""):
    done = sorted(k for k, v in manifest.steps.items() if v.get("status") == "done")
    review = sorted(k for k, v in manifest.steps.items() if v.get("status") == "needs_review")
    lines = [
        "# PROGRESS", "", f"Updated: {datetime.now().isoformat(timespec='seconds')}", f"Status: {status}",
        f"Note: {note}" if note else "", "",
        f"## Done ({len(done)})", *[f"- {k}" for k in done], "",
        f"## Needs review ({len(review)})", *[f"- {k}" for k in review], "",
        "## Next", "- resume after the pending gate, or run the next milestone in PROGRESS.md",
    ]
    # Written into the bundle, never the tracked repo file: runs must not modify PROGRESS.md in git.
    (bundle / "logs" / "PROGRESS.md").parent.mkdir(parents=True, exist_ok=True)
    (bundle / "logs" / "PROGRESS.md").write_text("\n".join(l for l in lines if l is not None) + "\n", encoding="utf-8")



def _empty(v) -> bool:
    return v is None or v == "" or v == []


def fixtures_for_sample(sample):
    """Fixture folder for a dry run. 'pump' has its own set; 'lighthouse' and no sample use the default set."""
    if sample in (None, "", "lighthouse"):
        return ROOT / "fixtures"
    if sample == "pump":
        return ROOT / "fixtures" / "pump"
    raise ValueError(f"sample {sample!r} is not known; use one of: {', '.join(SAMPLES)}")


def resolve_settings(cli: dict, block: dict, cfg: dict) -> dict:
    """Effective settings with the level each value came from: command line > block > config.yaml."""
    origin = {}

    def pick(key, cli_value, block_value, cfg_value, default=None):
        for level, value in (("command line", cli_value), ("run.py block", block_value), ("config.yaml", cfg_value)):
            if not _empty(value):
                origin[key] = level
                return value
        origin[key] = "default"
        return default

    prompt_text = None
    if cli.get("prompt_file"):
        prompt_text = Path(cli["prompt_file"]).read_text(encoding="utf-8").strip()
    prompt = pick("prompt", cli.get("prompt") or prompt_text, block.get("PROMPT"), None, "")
    language = pick("language", cli.get("language"), block.get("LANGUAGE"), cfg.get("language"), None)
    sources = pick("sources", cli.get("sources"), block.get("SOURCES"), cfg.get("sources"), [])
    length = pick("length_minutes", cli.get("length"), block.get("LENGTH_MINUTES"), cfg.get("length_minutes"), None)
    aspect = pick("aspect", cli.get("aspect"), block.get("ASPECT"), cfg.get("aspect"), DEFAULT_ASPECT)
    gen_res = pick("gen_res", cli.get("gen_res"), block.get("GEN_RES"), cfg.get("gen_res"), DEFAULT_GEN_RES)
    sample = pick("sample", cli.get("sample"), block.get("SAMPLE"), None, None)
    return {"prompt": prompt, "language": language, "sources": list(sources), "length_minutes": length,
            "aspect": aspect, "gen_res": gen_res, "sample": sample, "origin": origin}


def check_settings(s: dict) -> list:
    """Problems with the effective settings. Empty list means usable."""
    errors = []
    if s["language"] is not None and s["language"] not in LANGUAGES:
        errors.append(f"language '{s['language']}' is not valid; use one of: {', '.join(LANGUAGES)}")
    length = s["length_minutes"]
    if length is not None and (isinstance(length, bool) or not isinstance(length, (int, float)) or length <= 0):
        errors.append(f"length_minutes must be a positive number of minutes, got {length!r}")
    if s["aspect"] not in ASPECTS:
        errors.append(f"aspect '{s['aspect']}' is not valid; use one of: {', '.join(ASPECTS)}")
    if s.get("gen_res") not in GEN_RES_CHOICES:
        errors.append(f"gen_res '{s.get('gen_res')}' is not valid; use one of: {', '.join(GEN_RES_CHOICES)}")
    if s.get("sample") not in (None, *SAMPLES):
        errors.append(f"sample '{s.get('sample')}' is not valid; use one of: {', '.join(SAMPLES)}")
    for src in s["sources"]:
        if not str(src).startswith(("http://", "https://")) and not Path(src).exists():
            errors.append(f"source not found: {src}")
    return errors


def describe_settings(s: dict) -> list:
    """Lines printed at startup, with the level each value came from."""
    o = s["origin"]
    lines = ["settings:",
             f"  language: {s['language'] or '(not set)'} ({o['language']})",
             f"  prompt: {len(s['prompt'])} chars ({o['prompt']})",
             f"  sources: {len(s['sources'])} ({o['sources']})",
             f"  length_minutes: {s['length_minutes'] if s['length_minutes'] is not None else '(not set)'} "
             f"({o['length_minutes']})",
             f"  aspect: {s['aspect']} ({o['aspect']})",
             f"  gen_res: {s.get('gen_res')} ({o.get('gen_res', 'default')})",
             f"  sample: {s.get('sample') or '(none)'} ({o.get('sample', 'default')})"]
    if s["prompt"]:
        lines.append("  note: a real run writes the script from PROMPT with the LLM; a dry run uses the built-in fixture script")
    return lines


def record_settings(manifest, s: dict):
    """Write the effective settings into the manifest. The prompt itself is stored only as a hash."""
    manifest.data["settings"] = {
        "language": s["language"], "sources": list(s["sources"]), "length_minutes": s["length_minutes"],
        "aspect": s["aspect"], "gen_res": s.get("gen_res"), "sample": s.get("sample"),
        "prompt_sha256": hashlib.sha256(s["prompt"].encode("utf-8")).hexdigest() if s["prompt"] else "",
        "prompt_chars": len(s["prompt"]), "origin": dict(s["origin"]),
    }

def check_required(cfg: dict):
    return [k for k in ("topic", "language", "sources", "length_minutes") if not cfg.get(k)]


def make_logger(bundle: Path):
    log_file = bundle / "logs" / "run.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)

    def log(msg):
        line = f"{datetime.now().strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    return log


def load_flags(bundle: Path):
    f = bundle / "logs" / "flags.json"
    if not f.exists():
        return []
    return [tuple(x) for x in json.loads(f.read_text(encoding="utf-8"))]


def bundle_is_dry_run(bundle: Path, manifest: Manifest) -> bool:
    if "mode" in manifest.data:
        return manifest.data["mode"] == "dry-run"
    qa = bundle / "docs" / "qa_report.md"   # bundles made before the mode was recorded
    return qa.exists() and "DRY RUN" in qa.read_text(encoding="utf-8")


def existing_bundle_ctx(args, cfg, bundle, temp, log):
    manifest = Manifest(bundle)
    ctx = S.Ctx(bundle=bundle, temp=temp, cfg=cfg, manifest=manifest, fixtures=ROOT / "fixtures",
                dry_run=bundle_is_dry_run(bundle, manifest), auto_approve=False, log=log,
                settings=manifest.data.get("settings", {}))   # the bundle's own recorded settings
    ctx.flags = load_flags(bundle)
    return ctx


def cmd_export(ctx: S.Ctx) -> int:
    problems = S.bundle_problems(ctx, "export")
    if problems:
        print(f"bundle is incomplete for export; missing {len(problems)} item(s):")
        for p in problems[:30]:
            print(f"  - {p}")
        return 2
    script, shots, starts, total, durations = S.load_bundle_state(ctx)
    S.s10_export(ctx, shots, starts, script, durations, total)
    ctx.log(f"export done: premiere/timeline.xml and premiere/subtitles.srt ({total} frames)")
    return 0


def cmd_package(ctx: S.Ctx) -> int:
    problems = S.bundle_problems(ctx, "package")
    if problems:
        print(f"bundle is incomplete for package; missing {len(problems)} item(s):")
        for p in problems[:30]:
            print(f"  - {p}")
        print("run `python run.py export` first if only the premiere/ files are missing")
        return 2
    script = json.loads(ctx.p("docs", "script.json").read_text(encoding="utf-8"))
    archive, rep = S.s11_package(ctx, script, {})
    ctx.log(f"package done: {archive} ({rep})")
    return 0


def cmd_approve(args, cfg, bundle, temp) -> int:
    if args.gate not in S.GATE_NAMES:
        print(f"usage: run.py approve {{{' | '.join(S.GATE_NAMES)}}} --out DIR")
        return 2
    if not bundle.exists():
        print(f"no bundle at {bundle}")
        return 2
    ctx = S.Ctx(bundle=bundle, temp=temp, cfg=cfg, manifest=Manifest(bundle), fixtures=ROOT / "fixtures",
                dry_run=False, auto_approve=False)
    S.write_approval(ctx, args.gate, by="user (run.py approve)")
    print(f"approved '{args.gate}' for the current content: {S.review_digest(ctx, args.gate)[:12]}")
    return 0


def cmd_dry_run(args, cfg, bundle, temp, out, settings) -> int:
    return _run_pipeline(args, cfg, bundle, temp, out, settings, dry=True)


def cmd_run(args, cfg, bundle, temp, out, settings) -> int:
    """A real run: sources, claims, the script from the LLM, then the facts_and_script gate (exit 3)."""
    return _run_pipeline(args, cfg, bundle, temp, out, settings, dry=False)


def _run_pipeline(args, cfg, bundle, temp, out, settings, dry: bool) -> int:
    bundle.mkdir(parents=True, exist_ok=True)
    report, problems = preflight(out, temp)
    print(json.dumps({"preflight": report, "problems": problems}, indent=2))
    log = make_logger(bundle)
    manifest = Manifest(bundle)
    manifest.data["mode"] = "dry-run" if dry else "run"
    record_settings(manifest, settings)
    manifest.save()
    manifest.deadline = session_deadline()
    line, _info = R.resume_line(manifest, restored=getattr(args, "restored", 0))
    log(line)
    if dry:
        ctx = S.Ctx(bundle=bundle, temp=temp, cfg=cfg, manifest=manifest,
                    fixtures=fixtures_for_sample(settings["sample"]),
                    dry_run=True, auto_approve=True, log=log, settings=settings)
    else:
        # Real run: the models go to the temp folder (never the output folder), and the disk is checked for the
        # whole model set before the first download. A placeholder is never used: fixtures stay None.
        try:
            models_dir = M.safe_models_dir(M.default_models_dir(), output_dir=out)
            M.preflight_disk(models_dir, [M.spec_by_name("qwen_llm")])
        except M.FetchError as e:
            print(f"models: {e}")
            return 2
        ctx = S.Ctx(bundle=bundle, temp=temp, cfg=cfg, manifest=manifest, fixtures=None,
                    dry_run=False, auto_approve=False, log=log, settings=settings, models_dir=models_dir)
    t0 = time.time()
    try:
        archive, rep = S.run_all(ctx)
    except GateRequired as g:
        write_progress(bundle, manifest, "waiting at gate", f"gate '{g}' needs approval")
        log(f"waiting at gate '{g}'. State saved; approve, then resume.")
        return 3
    except TimeBudgetExceeded as t:
        # The item that was running has finished and been saved; the next one was not started.
        manifest.save()
        _line, info = R.resume_line(manifest, restored=getattr(args, "restored", 0))
        write_progress(bundle, manifest, "stopped safely (session time limit)", str(t))
        log(f"stopped safely before MAX_HOURS={MAX_HOURS}: {t}")
        log(f"{_line}")
        return STOPPED_EXIT
    write_progress(bundle, manifest, "packaged", f"archive {archive.name}")
    log(f"done in {time.time() - t0:.1f}s: {archive} ({rep})")
    save_json_atomic(bundle / "logs" / "summary.json", {"archive": str(archive), "report": rep,
                                                       "flags": len(ctx.flags)})
    return 0


def restore_previous_output(out: Path, settings: dict, log, roots=None):
    """Copy a matching saved out/ into `out` before anything runs. RESTORE_FROM first, then /kaggle/input."""
    if roots is None:
        roots = []
        if os.environ.get("RESTORE_FROM") or RESTORE_FROM:
            roots.append(Path(os.environ.get("RESTORE_FROM") or RESTORE_FROM))
        roots.append(Path("/kaggle/input"))
    fields = R.project_fields(settings)
    src_out, _bundle = R.find_restore_source(roots, fields, log=log)
    if src_out is None:
        log("restore: no saved output for this project; starting fresh")
        return None
    stats = R.copy_without_overwrite(src_out, out, log=log)
    log(f"restore: from {src_out}: copied {stats['copied']}, kept newer {stats['kept_newer']}, "
        f"already same {stats['same']}, skipped {stats['skipped']}")
    bundle, _temp, _rel = layout_for(out, fields["language"])
    if (bundle / "project_manifest.json").exists():
        rep = R.verify_restored(Manifest(bundle), bundle)
        stats["verify"] = rep
        log(f"verify: checked {rep['checked']}, invalid {len(rep['invalid'])}, dropped {len(rep['dropped'])} "
            f"(redone on this run): " + (", ".join(rep["dropped"]) or "none"))
    return stats


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["preflight", "dry-run", "run", "resume", "export", "package", "approve"])
    ap.add_argument("gate", nargs="?", help="for approve: facts_and_script | visual_bible | candidates")
    ap.add_argument("--out", help="output root (default: /kaggle/working or ./out)")
    ap.add_argument("--prompt", help="documentary idea (overrides PROMPT in run.py)")
    ap.add_argument("--prompt-file", help="read the documentary idea from a text file")
    ap.add_argument("--language", choices=list(LANGUAGES), help="en | hi | ur (overrides LANGUAGE in run.py)")
    ap.add_argument("--aspect", choices=list(ASPECTS), help="16:9 | 9:16 | 1:1 (overrides ASPECT in run.py)")
    ap.add_argument("--sample", choices=list(SAMPLES), help="pump | lighthouse: dry-run fixture set (placeholder facts)")
    ap.add_argument("--sources", nargs="+", help="files or URLs the facts come from (overrides SOURCES in run.py)")
    ap.add_argument("--length", type=float, help="length in minutes (overrides LENGTH_MINUTES in run.py)")
    ap.add_argument("--gen-res", choices=list(GEN_RES_CHOICES), help="360p | 480p generated footage (overrides GEN_RES)")
    return ap


def main(argv=None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)

    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    settings = resolve_settings({"prompt": args.prompt, "prompt_file": args.prompt_file, "language": args.language,
                                 "aspect": args.aspect, "sample": args.sample, "sources": args.sources,
                                 "length": args.length, "gen_res": args.gen_res},
                                {"PROMPT": PROMPT, "LANGUAGE": LANGUAGE, "SOURCES": SOURCES,
                                 "LENGTH_MINUTES": LENGTH_MINUTES, "ASPECT": ASPECT, "GEN_RES": GEN_RES,
                                 "SAMPLE": SAMPLE}, cfg)
    problems = check_settings(settings)
    if problems:
        for p in problems:
            print(f"settings error: {p}")
        return 2
    for line in describe_settings(settings):
        print(line)
    if args.command == "dry-run" and settings["language"] is None:
        settings["language"] = "en"
        settings["origin"]["language"] = "dry-run default"
    cfg["language"] = settings["language"]
    cfg["sources"] = settings["sources"]
    cfg["length_minutes"] = settings["length_minutes"]
    cfg["aspect"] = settings["aspect"]
    cfg["gen_res"] = settings["gen_res"]
    cfg["delivery"] = list(frame_size(settings["aspect"]))   # the frame size follows the aspect ratio
    out = Path(args.out) if args.out else default_out()
    restore_lines = []
    args.restored = 0
    if args.command in ("dry-run", "run", "resume"):
        stats = restore_previous_output(out, settings, restore_lines.append)
        args.restored = stats["copied"] if stats else 0
    bundle, temp, _releases = layout_for(out, cfg["language"] or "en")   # one bundle and archive set per language
    temp = temp_dir_for(out, temp)                                       # scratch never lands in the output
    for line in restore_lines:                                          # restore messages go to the run log too
        print(line)
        make_logger(bundle)(line)

    if args.command == "approve":
        return cmd_approve(args, cfg, bundle, temp)

    if args.command in ("export", "package"):
        if not bundle.exists():
            print(f"no bundle at {bundle}: run `python run.py dry-run --out {out}` first, or point --out at an existing bundle")
            return 2
        ctx = existing_bundle_ctx(args, cfg, bundle, temp, make_logger(bundle))
        return cmd_export(ctx) if args.command == "export" else cmd_package(ctx)

    if args.command == "preflight":
        report, problems = preflight(out, temp)
        print(json.dumps({"preflight": report, "problems": problems}, indent=2))
        return 0

    if args.command == "dry-run":
        return cmd_dry_run(args, cfg, bundle, temp, out, settings)

    cfg["topic"] = settings["prompt"] or cfg.get("topic")     # PROMPT is the topic (config.yaml is the fallback)
    missing = check_required(cfg)
    if missing:
        print(f"Missing required inputs in config.yaml: {', '.join(missing)}.")
        print("Ask the user for: TOPIC, LANGUAGE (en | hi | ur), SOURCES, LENGTH, and approvals.")
        return 2
    return cmd_run(args, cfg, bundle, temp, out, settings)


if __name__ == "__main__":
    sys.exit(main())
