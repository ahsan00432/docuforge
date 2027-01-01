# PROGRESS

This file is maintained by hand. Runs write their status to `<out>/project_bundle*/logs/`, not here.

Last updated: 2026-12-31 (local, Asia/Karachi), after the section 5 commit `03448a1` and the section 6 work on top of it.

## Status

- Multilingual work (English, Hindi, Urdu) is in progress. Sections 1 to 6 are committed or ready to commit; sections 7 to 9 are open (see Next).
- Dry run exits 0 in `en`, `hi` and `ur` on the final code (each into its own folder, about 3 minutes each).
- Full test suite: 244 passed with item 5 (about 6 minutes); item 4 run passed (290 passed, commit `62a1124`).
- `origin/main` is at `9274996` (the multilingual sections). Items 1, 2 and 5 are local and NOT pushed.

## Done (multilingual, local commits in order)

- Section 1 `8748f9a`: PROMPT / LANGUAGE / SOURCES / LENGTH_MINUTES block in run.py; precedence command line > block > config.yaml; settings printed, recorded in the manifest, and in step hashes. PROMPT is not used by the script stub and a warning says so.
- Section 2 `31833bf`: one language-profile module, `pipeline/languages.py` (TTS plan, ASR code, fonts, direction, number reading, punctuation, subtitle limits, labels). Hindi and Urdu fixtures are machine-drafted PLACEHOLDERS pending native-speaker review.
- Section 3 `2c37808`: `pipeline/textnorm.py` (tokens per language, NFD, Urdu letter variants and harakat, sentence marks, digit folding, visible length). Subtitle wrapping counts visible characters.
- Section 4 `fd9ad7d`: pinned Noto Sans Devanagari and Noto Nastaliq Urdu with OFL licences (`fonts/`, `fonts/FONTS.json`). Raqm required. Missing font is an error, never a DejaVu fallback. Titles and labels are clipping- and glyph-checked.
- Section 5 `03448a1`: voice source per language. Urdu from `recordings/ur/<line_id>.wav` only. No silent fallback. Stub recognizer fixed to read each line in its own language.
- Section 6 (this commit): per-language output folders (`project_bundle_hi`, `temp_hi`, `releases_hi`; English keeps the original names). Per-language README with caption font settings. SRT and XML are UTF-8.

## Current task: DocuForge settings, aspect, GPU, visual engines, Premiere project

- Item 1 (settings and CLI, aspect accepted): done in this commit. ASPECT in run.py block, `--aspect`, config.yaml `aspect`, precedence CLI > block > config, printed and recorded, aspect in the hashes of keyframes, generated clips, titles, labels, preview and export. 9:16 and 1:1 are refused for dry runs until item 2 (layout) exists.
- Item 2 (aspect layout): done in this commit. Keyframes, clips (crop to fill, never stretched), titles and labels (font shrinks to fit, 60% minimum), contact sheet, preview and timeline sequence size follow 16:9, 9:16 or 1:1. Dry runs at 9:16 and 1:1 (en) exit 0 and their outputs measure 1080x1920 and 1080x1080. Full suite 237 passed.
- Item 2 commit: `da62bca` (local). Item 5 (Premiere project): done in the next commit. The timeline now has a `project` wrapper with five bins (Shots, Titles and labels, Narration lines, Music and ambience, Alternate takes with rejected video candidates and unchosen narration takes), one A1 clip per line (exact slices of the scaled narration stem, whole frames), clip names that carry track and shot (`V1 · S001 · ...`), chapter markers, transitions and SRT. Checked by 7 tests in `tests/test_premiere_project.py` and a real dry run (en, 16:9, 9 line clips, 3 markers, 24 alternate-take clips). Premiere import of this structure is NOT verified.
- Item 4 (visual engines), `pipeline/engines.py`: code-drawn scenes from JSON specs, kinds flow, cycle, cutaway and compare. Rules enforced: one idea (one sentence, at most 14 words), at most 5 labels, each at most 4 words, 2 to 5 stages for a flow, 3 to 5 for a cycle, at most 2 points per side for a compare. Blender and AI kinds are refused. Frames are drawn at the requested size (16:9, 9:16, 1:1) with a row layout for wide frames and a column for tall ones. A label that cannot fit raises an error rather than clipping. `render_clip` writes an mp4 through ffmpeg and validates frames and size. Tests: `tests/test_visual_engines.py` (46). NOT YET WIRED into the shot plan: no shot uses an engine scene yet, so dry runs do not use these scenes. Next step for this item.
- Item 3 (GPU), `pipeline/gpu.py`: Whisper settings (faster-whisper large-v3-turbo; CUDA float16, int8_float16 if refused; explicit language; CPU int8 fallback with a warning), one heavy model at a time with unload after each stage (also on failure), NVENC encoder choice with a flagged libx264 fallback. Tests: `tests/test_gpu.py` (12, no GPU needed). NOT YET WIRED into the stages. NO GPU RUN HAS BEEN DONE HERE (no T4 in this sandbox).
  - Next: run `tools/kaggle_gpu_check.py` in one Kaggle notebook cell on a T4 (Internet ON) and send back the whole output. Then wire `pipeline/gpu.py` into the ASR and video stages.

## Failing

- None in the test suite (208 passed).

## Verified by running

- `python3 -m pytest -q`: 208 passed (`/home/user/work/s6_full_tests.log`).
- Dry runs: en, hi, ur all exit 0.
- en → ur → en: the second English run took 24 s and reused all English steps; the English archive was reported `unchanged`; the Urdu bundle and archives are separate (`/home/user/work/cache_out`).
- Title cards rendered and looked at for en, hi and ur (`/home/user/work/preview/titles_sheet.png`).

## Unverified

- Premiere Pro rendering of Hindi and Urdu captions and titles (font setup, Nastaliq shaping). Needs a manual test.
- Premiere 2024 import of `premiere/timeline.xml` (from the bug-fix pass).
- Urdu TTS: NOT VERIFIED. Urdu audio only from your recordings.
- Kokoro (en) and Chatterbox (hi) are not installed or run. Dry-run audio is a labelled silent stub.
- Hindi and Urdu fixtures are placeholders. A native speaker must review them.
- GPU models (keyframes, video, upscaling): not run here. Need Kaggle T4.
- Real source ingestion: not implemented. Dry run uses fixtures only.
- Bug 8: no description was given.

## Next

1. Section 7: the en → ur → en check is verified by hand (above) but is not an automated test. The tests are written and passing; not all were seen failing first (see report).
2. Section 8: commit-per-section is kept; nothing pushed. Confirm that the placeholder markers stay in the fixtures and the README.
3. Section 9: final report to the user. The user decides whether to push the local commits (`origin/main` is at `af3b1e8`).
4. Ask the user to test Premiere import of Hindi and Urdu, and to review the placeholder translations.
