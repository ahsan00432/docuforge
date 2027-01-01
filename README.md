# DocuForge

DocuForge is a resumable pipeline that turns approved sources into a documentary edit package for Adobe Premiere Pro 2024: narration, shot plan, video candidates, sound mix, a Final Cut Pro 7 XML timeline, SRT subtitles, a preview video, and a verified, versioned archive.

Target: Kaggle notebook (2 x T4) to ZIP package to Premiere Pro 2024.

## What works today

Checked by running the commands below in this repository (the numbers are from the last run):

- **Dry run (CPU, stub models): works.** `python run.py dry-run --out DIR` runs all stages, validates them, and writes `DIR/releases/documentary_v01.zip`. First run about 3.5 minutes on 2 CPUs. A second run with no changes finishes in about 15 seconds and creates no new archive.
- **Override changes: work end to end.** Setting a shot's candidate in `docs/overrides.json` and re-running moves the clip in `media/video/selected/`, moves the other candidate to `media/video/rejected/`, rebuilds `preview.mp4`, and creates a new archive.
- **Timeline and subtitles.** The XML and SRT are written from the same shot plan. Subtitles are at most 2 lines of 42 characters. Transitions are cross dissolves inside a chapter, a dip to black between chapters, and fades at the start and end.
- **Real GPU backends: not in this build.** TTS, keyframes, video generation and upscaling are stubs in the dry run. A real `run` refuses to start without the required inputs and otherwise stops with a message; GPU jobs are meant for Kaggle.
- **Premiere 2024 import: unverified.** The XML has not been opened in Premiere Pro. Treat it as unverified until someone imports it.
- **Hindi and Urdu: not implemented.** Text shaping and speech for both are missing, and Urdu TTS is not verified.
- **Real source ingestion: not implemented.** The dry run uses fixture claims and script in `fixtures/`, which are placeholders, not sources.

`PROGRESS.md` lists what is done, what fails, and what is next.

## Requirements

```bash
python -m pip install -r requirements.txt     # pinned versions, Python 3.13
```

ffmpeg and ffprobe are needed. `requirements.txt` installs `static-ffmpeg`, and the code finds the binaries on `PATH`, then in `$FFMPEG_DIR`, then in `~/.local/bin`. Run `python run.py preflight` to check the environment.

## Commands

```bash
python run.py preflight                          # environment check (CPU, RAM, disk, GPU, ffmpeg)
python run.py dry-run [--out DIR]                # full CPU run with stub models; gates auto-approved, flagged
python run.py approve GATE [--out DIR]           # record your approval of a gate's current content
python run.py resume [--out DIR]                 # continue after approval
python run.py export [--out DIR]                 # rebuild timeline.xml and SRT from an existing bundle
python run.py package [--out DIR]                # write a new archive if release contents changed
python run.py run                                # real run: needs topic, language, sources, length_minutes
```

Settings come from three places, in this order: command line (`--prompt`, `--prompt-file`, `--language en|hi|ur`, `--aspect 16:9|9:16|1:1`), then the block at the top of `run.py` (`PROMPT`, `LANGUAGE`, `SOURCES`, `LENGTH_MINUTES`, `ASPECT`), then `config.yaml`. Empty values do not override. The effective settings and where each came from are printed at startup and recorded in the manifest.

Aspect ratio: `16:9` (1920x1080, the default), `9:16` (1080x1920) and `1:1` (1080x1080). The frame size follows the ratio everywhere: keyframes are drawn at the frame size, clips are cropped to fill it (never stretched), and titles, labels, the contact sheet, the preview and the timeline's sequence size use the same size. The setting is part of the hash of every step that depends on the frame size, so changing it re-renders those steps.

Exit codes: 0 done, 2 configuration, environment or incomplete-bundle problem, 3 waiting at a human gate.

Outputs:

- `DIR/project_bundle/`: the working bundle, including `premiere/timeline.xml`, `premiere/subtitles.srt`, `premiere/fix_paths.py`, `media/`, `docs/`, `logs/`, `preview.mp4`, `contact_sheet.jpg` and `README.txt`.
- `DIR/releases/documentary_vNN.zip`: the archive. Each archive contains `RELEASE_DIGEST.txt`.

## Tests

```bash
python -m pytest -q tests/                       # about 5 minutes on 2 CPUs
```

The tests cover the spec's required checks and the bug fixes. They write scratch output under `out/test-scratch/`, which they remove afterwards, and they do not change the tracked `PROGRESS.md`.

## Config

`config.yaml` holds the settings. The keys the code reads are: `topic`, `language`, `sources`, `length_minutes` (required for a real run), `fps`, `max_shot_sec`, `line_pad_sec`, `handle_sec`, `silent_shot_sec`, `candidates_default`, `candidates_max`, `transitions` (`dissolve_sec`, `dip_sec`, `fade_sec`), `tts` (sample rate, attempts, word-error budget), `chapters`, `delivery`, and `models`. Keys that nothing read were removed.

## Gates

Real runs stop at three human gates: `facts_and_script`, `visual_bible`, and `candidates`. To approve a gate, run `python run.py approve GATE --out DIR`. The approval records a hash of exactly what you reviewed. If that content changes, the approval no longer counts and the gate asks again. Dry runs approve the gates automatically and flag each one as "NOT a human approval".

## Archives

A new `documentary_vNN.zip` is made only when the release contents change. Run logs are not part of the release content. The newest two archives are kept, and older ones are removed.

## Rules the pipeline enforces

- Facts come only from configured sources. Claims without a source are rejected, and disputed claims are flagged.
- Every stage writes through an atomic `run_step`. A changed input hash invalidates that step and everything that depends on it. A step with an unchanged hash is skipped.
- Narration takes up to 5 attempts and must pass a word-error budget before it is accepted.
- Generated footage is never presented as real. Reconstructions carry an "AI reconstruction" label.
- Secrets come from environment variables or Kaggle Secrets, never from source files.

## Layout

```
run.py              entry point (commands above)
config.yaml         settings
pipeline/           state, resources, QA, timing, XML export, packaging, stages
fixtures/           dry-run claims and script (placeholders, not real sources)
tests/              unit and integration tests
requirements.txt    pinned dependencies
```

## Licences

Candidate models and their licence terms are listed in `config.yaml` and written to `docs/licenses.md` in each bundle. HunyuanVideo's licence does not apply in the EU, UK or South Korea.
