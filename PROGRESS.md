# PROGRESS

This file is maintained by hand. Runs write their status to `<out>/project_bundle/logs/PROGRESS.md`, not here.

Last updated: 2026-12-31 (local, Asia/Karachi), after commit `b006be8`.

## Status

- Dry run (CPU, stub models): works. Fresh run exits 0 in about 3.5 minutes. A second run with no changes exits 0 in about 15 seconds and creates no new archive.
- Full test suite: 133 passed at `b006be8` (about 5 minutes).
- Remote `origin/main` is at `7421788`. Commits after that are local and not pushed.

## Done

Bug-fix pass (earlier commits):
- Bug 1 `6ff25a3`: fix_paths.py keeps Windows and POSIX media paths working after moves.
- Bug 2 `ffbef60`: best_take: a passing take always beats a failing one.
- Bug 3 `4025622`: preview, sound mix and export are keyed on the content they read.
- Bug 4 `554df59`: approvals cover the exact content reviewed.
- Bug 5 `c8a0417`: each video candidate is in exactly one place after an override.
- Bug 6 `7d4fb7b`: overrides reselect; they never regenerate candidates.
- Bug 7 `5a7dbde`: a third candidate is tried before the still fallback.
- Bug 9 `c7dabbf`: chapter titles are transparent PNGs.
- Bug 10 `7421788`: export and package work on existing bundles.
- Not mapped to a bug number: `5893018` (clips rendered at 1920x1080 and QA note corrected).
- Bug 8: not described yet (see Unverified).
- `c6d87d3`: runs no longer modify the tracked PROGRESS.md.

Current 9-item fix pass:
- Item 6: pinned `requirements.txt` (`0cff8a1`).
- Item 2: config.yaml values used for shots and candidates; unused keys removed (`56c4f86`).
- Item 5: subtitles wrapped to 2 lines of at most 42 characters (`2b06f47`).
- Item 1: XML audio stems match the preview mix level (`2b119c1`).
- Item 3: one duration for the shared AI-reconstruction label file (`bd14655`).
- Item 8: a new archive only when contents change; newest two kept (`229122a`).
- Item 4: cross dissolves, dip to black, fades, with handles checked (`b006be8`). Preview built in small ffmpeg runs; the single-run version was killed on this 2 GB machine.
- Item 7: runs and tests do not modify the tracked PROGRESS.md (`c6d87d3`, tests in `tests/test_progress_file.py` and `tests/test_commands.py`).
- Item 9: README.md rewritten to match what runs (this commit).

Second-run stability (in `b006be8`):
- narration.json keeps take records on a cache hit.
- docs/overrides.json is created before the first gate.
- A matching dry-run approval logs the same gate message.

## Failing

- None in the test suite.

## Unverified

- Premiere Pro 2024 import of `premiere/timeline.xml`. Needs a manual test.
- Hindi and Urdu: not implemented. Urdu TTS is not verified.
- GPU models (TTS, keyframes, video, upscaling): not run here. Need Kaggle T4.
- Real source ingestion: not implemented. Dry run uses fixtures only.
- Bug 8: no description was given. Ask the user whether it is in the 9-item list.
- Skip evidence for the second run is timing-based and the unchanged archive; there is no per-step skip log.

## Next

1. Ask the user to test the Premiere import.
2. Ask the user to describe bug 8.
3. Decide whether to push the local commits (`origin/main` is at `7421788`). Not pushed without the user's request.
4. Milestones on Kaggle: keyframes, TTS, video candidates, with the same gates.
