"""Items 2-4 and 7 (request 3): a real `python run.py run` goes through sources, claims, the script (from the
LLM, with a fake here), and stops at the facts_and_script gate with exit 3. After approval, the saved script is
reused and the LLM is not called again. Models go to the given temp folder, never to the output folder.
"""
import importlib
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

R = importlib.import_module("run")
from pipeline import llm  # noqa: E402

SOURCE_TEXT = ("A water pump moves water from a low place to a high place.\n"
               "Pumps have been used to lift water since ancient times.\n")
ORDINALS = ["first", "second", "third", "fourth", "fifth"]


def script_from_prompt(prompt: str) -> dict:
    """What a good model would write: every claim id it sees in the prompt, a hook and an ending."""
    claim_ids = re.findall(r'^- (C\d{3}): "', prompt, re.M)[:len(ORDINALS)]
    chapter_ids = re.findall(r'^- (C\d{1,2}): (?!")', prompt, re.M)
    lines = [{"id": "H01", "chapter": chapter_ids[0], "role": "hook", "is_framing": True, "claim_ids": [],
              "text": "Every day, millions of people turn on a tap and water flows.", "mood": "calm",
              "visual_idea": "a tap", "is_reconstruction": False, "scene": None}]
    for i, cid in enumerate(claim_ids):
        role = "context" if i == 0 else ("why" if i == len(claim_ids) - 1 else "step")
        lines.append({"id": f"L{i + 1:02d}", "chapter": chapter_ids[0], "role": role, "is_framing": False,
                      "claim_ids": [cid], "text": f"The source says this about water pumps, the {ORDINALS[i]} point.",
                      "mood": "plain", "visual_idea": "a pump", "is_reconstruction": False, "scene": None})
    lines.append({"id": "E01", "chapter": chapter_ids[-1], "role": "ending", "is_framing": True, "claim_ids": [],
                  "text": "So the next time water flows from a tap, think of the pump.", "mood": "calm",
                  "visual_idea": "a tap", "is_reconstruction": False, "scene": None})
    return {"title": "Water pumps", "chapters": [{"id": c, "title": f"Part {c}"} for c in chapter_ids],
            "lines": lines}


@pytest.fixture
def fake_llm(monkeypatch, tmp_path):
    rec = {"calls": 0, "models": []}

    class FakeQwen:
        def __init__(self, models_dir, device, log=print):
            rec["models"].append(str(models_dir))

        def generate(self, prompt):
            rec["calls"] += 1
            rec["prompt"] = prompt
            return json.dumps(script_from_prompt(prompt))

    monkeypatch.setattr(llm, "load_llm", lambda models_dir, device, log=print: FakeQwen(models_dir, device, log))
    monkeypatch.setenv("DOCUFORGE_MODELS", str(tmp_path / "temp" / "models"))
    return rec


@pytest.fixture
def source(tmp_path):
    p = tmp_path / "notes.txt"
    p.write_text(SOURCE_TEXT, encoding="utf-8")
    return p


def _args(out, source, prompt="Water pumps through history"):
    return ["run", "--out", str(out), "--prompt", prompt, "--sources", str(source),
            "--language", "en", "--length", "2"]


def test_the_prompt_is_the_topic_so_a_run_is_not_refused_for_a_missing_topic(fake_llm, source, tmp_path, capsys):
    code = R.main(_args(tmp_path / "out", source))
    out = capsys.readouterr().out
    assert "Missing required" not in out
    assert code == 3


def test_without_a_prompt_the_run_asks_for_the_topic(fake_llm, source, tmp_path, capsys):
    code = R.main(_args(tmp_path / "out", source, prompt=""))
    assert code == 2
    assert "topic" in capsys.readouterr().out


def test_a_real_run_writes_the_script_and_stops_at_the_facts_and_script_gate(fake_llm, source, tmp_path, capsys):
    out = tmp_path / "out"
    code = R.main(_args(out, source))
    text = capsys.readouterr().out
    assert code == 3, text
    assert "Real GPU backends" not in text
    assert "waiting at gate 'facts_and_script'" in text
    assert fake_llm["calls"] == 1                                   # one script, from the LLM
    bundle = next(out.rglob("docs/script.json")).parent.parent
    assert (bundle / "docs" / "claims.json").exists()
    review = (bundle / "docs" / "script_review.md").read_text(encoding="utf-8")
    assert "L01" in review and "notes.txt" in review                # each line beside its source
    script = json.loads((bundle / "docs" / "script.json").read_text(encoding="utf-8"))
    assert script["lines"][0]["role"] == "hook" and script["lines"][-1]["role"] == "ending"


def test_models_go_to_the_temp_folder_never_to_the_output_folder(fake_llm, source, tmp_path):
    out = tmp_path / "out"
    R.main(_args(out, source))
    assert fake_llm["models"] == [str(tmp_path / "temp" / "models")]
    assert not str(fake_llm["models"][0]).startswith(str(out))


def test_after_approval_the_saved_script_is_reused_and_the_llm_is_not_called_again(fake_llm, source, tmp_path,
                                                                                    capsys):
    out = tmp_path / "out"
    assert R.main(_args(out, source)) == 3
    assert fake_llm["calls"] == 1
    capsys.readouterr()
    assert R.main(["approve", "facts_and_script", "--out", str(out)]) == 0
    R.main(["resume", "--out", str(out), "--prompt", "Water pumps through history", "--sources", str(source),
            "--language", "en", "--length", "2"])
    text = capsys.readouterr().out
    assert fake_llm["calls"] == 1, "the LLM was called again after approval"
    assert "reused the saved script" in text
