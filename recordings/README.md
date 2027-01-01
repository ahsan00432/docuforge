# Recordings

Urdu narration has no verified text-to-speech engine (see `pipeline/languages.py`, status NOT VERIFIED).
Urdu lines are therefore read from your own recordings:

    recordings/ur/<line_id>.wav      e.g. recordings/ur/L01.wav

- WAV, mono or stereo, any sample rate (converted to 48 kHz), not silent.
- One file per line id in `fixtures/sample_script_ur.json`.
- A missing file stops a real run with an error that names the file. Nothing is generated in its place.
- Only record voices you have permission to use.
- A dry run uses a silent stub for every line that has no recording.
