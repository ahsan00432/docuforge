#!/usr/bin/env python3
"""Single entry point (spec section 1).

  python run.py preflight                 check tools, disk, GPUs
  python run.py dry-run [--out DIR]       full CPU pipeline with stub models and auto-approved gates
  python run.py run | resume              real run (needs TOPIC, LANGUAGE, SOURCES, LENGTH; GPU backends not in this build)
  python run.py export | package          re-run only the export / package stages

Exit codes: 0 done, 2 config or environment problem, 3 waiting at a human gate (state saved).
"""
import argparse
import json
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
    import os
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
    (ROOT / "PROGRESS.md").write_text("\n".join(l for l in lines if l is not None) + "\n", encoding="utf-8")


def check_required(cfg: dict):
    missing = [k for k in ("topic", "language", "sources", "length_minutes")
               if not cfg.get(k)]
    return missing


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["preflight", "dry-run", "run", "resume", "export", "package"])
    ap.add_argument("--out", help="output root (default: /kaggle/working or ./out)")
    ap.add_argument("--auto-approve", action="store_true", help="dry-run only: auto-approve gates (flagged)")
    args = ap.parse_args(argv)

    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    out = Path(args.out) if args.out else default_out()
    bundle = out / "project_bundle"
    temp = out / "temp"
    bundle.mkdir(parents=True, exist_ok=True)

    report, problems = preflight(out, temp)
    print(json.dumps({"preflight": report, "problems": problems}, indent=2))
    if args.command == "preflight":
        return 0

    dry = args.command == "dry-run"
    if not dry:
        missing = check_required(cfg)
        if missing:
            print(f"Missing required inputs in config.yaml: {', '.join(missing)}.")
            print("Ask the user for: TOPIC, LANGUAGE (en | hi | ur), SOURCES, LENGTH, and approvals.")
            return 2
        print("Real GPU backends are not part of this build. Use `dry-run` here; run real jobs on Kaggle.")
        return 2

    log_file = bundle / "logs" / "run.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)

    def log(msg):
        line = f"{datetime.now().strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    manifest = Manifest(bundle)
    ctx = S.Ctx(bundle=bundle, temp=temp, cfg=cfg, manifest=manifest, fixtures=ROOT / "fixtures",
                dry_run=dry, auto_approve=True if dry else args.auto_approve, log=log)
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


if __name__ == "__main__":
    sys.exit(main())
