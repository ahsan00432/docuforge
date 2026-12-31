"""Bug 2: best_take() must return a passing take over a failing one."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import qa, stages as S  # noqa: E402

TTS = {"max_attempts": 5, "seed_step": 17, "max_wer": 0.15, "min_rms": 0.005, "max_peak": 0.99}
TEXT = "The lighthouse was built in 1868 on a rocky headland."


def _script(monkeypatch, takes):
    """takes: list of per-attempt waveforms; ASR is perfect so only levels decide pass/fail."""
    calls = {"n": 0}

    def fake_tts(text, seed):
        i = min(calls["n"], len(takes) - 1)
        calls["n"] += 1
        return takes[i].copy()

    monkeypatch.setattr(S, "stub_tts", fake_tts)
    monkeypatch.setattr(S, "stub_asr", lambda text, attempt, line_id: qa.words_for_compare(text))


N = 24000  # half a second at 48 kHz


def _clean(n=N):
    return np.full(n, 0.2, dtype=np.float32)


def _clipped(n=N):
    w = np.full(n, 0.2, dtype=np.float32)
    w[100] = 1.0          # peak at full scale: fails max_peak = 0.99 but has zero word errors
    return w


def test_passing_take_beats_clipped_take_with_same_word_errors(monkeypatch):
    _script(monkeypatch, [_clipped(), _clean()])
    wav, rec = S.best_take("L01", TEXT, 0, TTS, 1000)
    assert rec["attempts"][0]["errors"] == rec["attempts"][1]["errors"] == 0
    assert rec["attempts"][0]["pass"] is False and rec["attempts"][1]["pass"] is True
    assert rec["status"] == "done", "a passing take must win"
    assert float(np.max(np.abs(wav))) < TTS["max_peak"], "the clipped take must not be returned"
    assert rec["chosen_seed"] == rec["attempts"][1]["seed"]


def test_when_nothing_passes_fewest_errors_is_kept_and_flagged(monkeypatch):
    _script(monkeypatch, [_clipped()])
    wav, rec = S.best_take("L01", TEXT, 0, TTS, 1000)
    assert rec["status"] == "needs_review"


def test_passing_take_wins_even_if_later_attempt_has_more_errors(monkeypatch):
    calls = {"n": 0}

    def fake_asr(text, attempt, line_id):
        words = qa.words_for_compare(text)
        return words if attempt == 2 else words[:-3]   # attempt 1 fails on errors, attempt 2 passes

    _script(monkeypatch, [_clean(), _clean()])
    monkeypatch.setattr(S, "stub_asr", fake_asr)
    wav, rec = S.best_take("L01", TEXT, 0, TTS, 1000)
    assert rec["status"] == "done" and rec["chosen_seed"] == rec["attempts"][1]["seed"]
