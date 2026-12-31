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
from pipeline.errors import GateRequired  # noqa: E402
from pipeline.resources import preflight  # noqa: E402
from pipeline.state import Manifest, save_json_atomic  # noqa: E402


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
                dry_run=bundle_is_dry_run(bundle, manifest), auto_approve=False, log=log)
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


def cmd_dry_run(args, cfg, bundle, temp, out) -> int:
    bundle.mkdir(parents=True, exist_ok=True)
    report, problems = preflight(out, temp)
    print(json.dumps({"preflight": report, "problems": problems}, indent=2))
    log = make_logger(bundle)
    manifest = Manifest(bundle)
    manifest.data["mode"] = "dry-run"
    manifest.save()
    ctx = S.Ctx(bundle=bundle, temp=temp, cfg=cfg, manifest=manifest, fixtures=ROOT / "fixtures",
                dry_run=True, auto_approve=True, log=log)
    t0 = time.time()
    try:
        archive, rep = S.run_all(ctx)
    except GateRequired as g:
        write_progress(bundle, manifest, "waiting at gate", f"gate '{g}' needs approval")
        log(f"waiting at gate '{g}'. State saved; approve, then resume.")
        return 3
    write_progress(bundle, manifest, "packaged", f"archive {archive.name}")
    log(f"done in {time.time() - t0:.1f}s: {archive} ({rep})")
    save_json_atomic(bundle / "logs" / "summary.json", {"archive": str(archive), "report": rep,
                                                       "flags": len(ctx.flags)})
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["preflight", "dry-run", "run", "resume", "export", "package", "approve"])
    ap.add_argument("gate", nargs="?", help="for approve: facts_and_script | visual_bible | candidates")
    ap.add_argument("--out", help="output root (default: /kaggle/working or ./out)")
    args = ap.parse_args(argv)

    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    out = Path(args.out) if args.out else default_out()
    bundle = out / "project_bundle"
    temp = out / "temp"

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
        return cmd_dry_run(args, cfg, bundle, temp, out)

    missing = check_required(cfg)
    if missing:
        print(f"Missing required inputs in config.yaml: {', '.join(missing)}.")
        print("Ask the user for: TOPIC, LANGUAGE (en | hi | ur), SOURCES, LENGTH, and approvals.")
        return 2
    print("Real GPU backends are not part of this build. Use `dry-run` here; run real jobs on Kaggle.")
    return 2


if __name__ == "__main__":
    sys.exit(main())
