# DocuForge

DocuForge is a resumable pipeline that turns approved sources into a documentary edit package for Adobe Premiere Pro 2024: narration, shot plan, video candidates, sound mix, FCP 7 XML timeline, SRT subtitles, and a verified archive.

Target: Kaggle notebook (2 x T4) to RAR/ZIP package to Premiere Pro 2024.

## Status

- **Dry run (CPU, stub models): working.** The full 11-stage chain runs end to end and passes its validators.
- **Real GPU backends: not yet wired.** TTS, keyframes, video generation and upscaling are stubs in this build. See `pipeline/stages.py` and the QA report each run produces.
- **Premiere 2024 import: unverified** (milestone M3).
- **Hindi and Urdu: not yet implemented.**

See `PROGRESS.md` for the current milestone state.

## Layout

```
run.py              entry point: preflight | dry-run | run | resume | export | package
config.yaml         configuration (topic, language, sources, length are REQUIRED for real runs)
pipeline/           state, resources, QA, timing, XML export, packaging, stages
fixtures/           dry-run claims and script (placeholders, not real sources)
tests/              unit tests for the spec's required checks
```

## Quick start

```bash
pip install numpy scipy pillow soundfile psutil pyyaml opencv-python-headless pytest
# ffmpeg and ffprobe must be on PATH or in ~/.local/bin (or set FFMPEG_DIR)

python -m pytest -q tests/                 # unit tests
python run.py preflight                    # environment check
python run.py dry-run --out ./out          # full CPU dry run
```

Outputs go to `out/project_bundle/` and `out/releases/documentary_vNN.zip`.

## Gates

Real runs stop at three human gates: `facts_and_script`, `visual_bible`, and `candidates`. Approve by creating the matching file in `project_bundle/approvals/`, then run `resume`. Dry runs auto-approve the gates and flag them as not human approvals.

## Rules the pipeline enforces

- Facts come only from configured sources. Claims without a source are rejected, and disputed claims are flagged.
- Every stage writes through an atomic `run_step`: a changed input hash invalidates the step and everything downstream.
- Narration takes up to 5 attempts and passes a word-error budget before it is accepted.
- Generated footage is never presented as real. Reconstructions carry an "AI reconstruction" label.
- Secrets come from environment variables or Kaggle Secrets, never from source files.

## Licences

Candidate models and their licence terms are listed in `config.yaml` and written to `licenses.md` in each bundle. HunyuanVideo's licence does not apply in the EU, UK or South Korea.
