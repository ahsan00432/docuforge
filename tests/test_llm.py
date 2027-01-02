"""Item 10: a 4-bit LLM writes the script and the scene specs from the claims; every line is checked. Test first.

The model is never loaded in these tests: a fake `generate(prompt) -> text` stands in for it.
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import llm  # noqa: E402
from pipeline.errors import ValidationError  # noqa: E402

CLAIMS = {
    "C001": {"id": "C001", "claim": "A water pump moves water from a low place to a high place.",
             "quote": "A water pump moves water from a low place to a high place.", "source": "notes.txt"},
    "C002": {"id": "C002", "claim": "The first pump was built in 1868 by Henry Ross.",
             "quote": "The first pump was built in 1868 by Henry Ross.", "source": "https://example.org/pumps"},
}
CHAPTERS = [{"id": "C1", "title": "Lifting"}, {"id": "C2", "title": "Driving"}]


def _line(lid, text, claims=("C001",), chapter="C1", reconstruction=False, scene=None):
    ln = {"id": lid, "chapter": chapter, "text": text, "claim_ids": list(claims), "mood": "plain",
          "visual_idea": "water rising", "is_reconstruction": reconstruction}
    if scene is not None:
        ln["scene"] = scene
    return ln


GOOD_SCENE = {"kind": "flow", "idea": "Water moves from the well to the tank.", "stages": ["Well", "Pump", "Tank"]}


def _script(lines):
    return {"title": "Pumps", "chapters": CHAPTERS, "lines": lines}


def _gen(*outputs):
    """A fake model: returns the outputs in order, and records every prompt it was given."""
    seen = []
    queue = list(outputs)

    def generate(prompt):
        seen.append(prompt)
        return queue.pop(0) if len(queue) > 1 else queue[0]
    generate.prompts = seen
    return generate


# ---- parsing the model's answer

def test_a_json_script_inside_prose_or_a_code_fence_is_read():
    body = json.dumps(_script([_line("L01", "A water pump moves water from a low place to a high place.")]))
    assert llm.parse_script("Here is the script:\n```json\n" + body + "\n```\nDone.")["title"] == "Pumps"


def test_an_answer_with_no_json_is_a_validation_error():
    with pytest.raises(ValidationError, match="no JSON"):
        llm.parse_script("I cannot write a script today.")


# ---- the checks on each line

def test_a_line_that_states_a_number_not_in_its_claims_is_rejected():
    reasons = llm.support_problems(_line("L01", "The pump was built in 1900."), CLAIMS, "en")
    assert any("1900" in r for r in reasons)


def test_a_number_written_as_digits_matches_the_claim_in_any_script():
    claims = {"C1": {"id": "C1", "claim": "It was built in 1868.", "quote": "It was built in 1868."}}
    assert llm.support_problems(_line("L01", "It was built in 1868.", claims=("C1",)), claims, "en") == []


def test_a_name_that_is_not_in_the_claims_is_rejected():
    assert llm.support_problems(_line("L01", "Henry Ross built the first pump in 1868.", claims=("C002",)),
                                CLAIMS, "en") == []
    reasons = llm.support_problems(_line("L01", "Maria Sol sold the pump.", claims=("C001",)), CLAIMS, "en")
    assert any("Maria" in r for r in reasons)


def test_a_line_with_no_claim_is_rejected_unless_it_is_marked_as_a_reconstruction():
    assert llm.support_problems(_line("L01", "Water feels cold.", claims=()), CLAIMS, "en")
    assert llm.support_problems(_line("L01", "Water feels cold.", claims=(), reconstruction=True), CLAIMS, "en") == []


def test_a_line_citing_an_unknown_claim_is_rejected():
    reasons = llm.support_problems(_line("L01", "A water pump moves water.", claims=("C999",)), CLAIMS, "en")
    assert any("C999" in r for r in reasons)


def test_a_bad_scene_spec_is_rejected_with_the_engine_reason():
    bad = dict(GOOD_SCENE, idea="")
    reasons = llm.support_problems(_line("L01", "A water pump moves water.", scene=bad), CLAIMS, "en")
    assert any("idea" in r for r in reasons)


def test_a_hindi_line_is_checked_for_numbers_only():
    claims = {"C1": {"id": "C1", "claim": "यह पंप १८६८ में बना।", "quote": "यह पंप १८६८ में बना।"}}
    assert llm.support_problems(_line("L01", "यह पंप 1868 में बना।", claims=("C1",)), claims, "hi") == []
    reasons = llm.support_problems(_line("L01", "यह पंप 1900 में बना।", claims=("C1",)), claims, "hi")
    assert any("1900" in r for r in reasons)


# ---- the prompt

def test_the_prompt_has_the_idea_the_language_every_claim_and_the_rules():
    prompt = llm.build_prompt("A documentary about water pumps.", "hi", CLAIMS, CHAPTERS, n_lines=None)
    assert "A documentary about water pumps." in prompt
    assert "Hindi" in prompt
    assert "C001" in prompt and "C002" in prompt and "Henry Ross" in prompt
    assert "Use only these claims" in prompt
    assert "is_reconstruction" in prompt and "scene" in prompt


def test_the_prompt_names_the_chapters_the_script_must_use():
    prompt = llm.build_prompt("x", "en", CLAIMS, CHAPTERS, n_lines=None)
    assert "C1" in prompt and "C2" in prompt and "Lifting" in prompt


# ---- the loop: accept, retry with feedback, refuse

def test_a_good_script_is_accepted_on_the_first_answer():
    good = _script([_line("L01", "A water pump moves water from a low place to a high place.", scene=GOOD_SCENE),
                    _line("L02", "The first pump was built in 1868 by Henry Ross.", claims=("C002",), chapter="C2")])
    gen = _gen(json.dumps(good))
    script, attempts = llm.write_script("x", "en", CLAIMS, CHAPTERS, gen, max_attempts=3)
    assert [ln["id"] for ln in script["lines"]] == ["L01", "L02"]
    assert len(gen.prompts) == 1 and len(attempts) == 1 and attempts[0]["rejected"] == []


def test_a_rejected_line_is_sent_back_with_its_reason_and_the_retry_is_accepted():
    bad = _script([_line("L01", "The pump was built in 1900.")])
    good = _script([_line("L01", "A water pump moves water from a low place to a high place.")])
    gen = _gen(json.dumps(bad), json.dumps(good))
    script, attempts = llm.write_script("x", "en", CLAIMS, CHAPTERS, gen, max_attempts=3)
    assert script["lines"][0]["text"].startswith("A water pump")
    assert len(gen.prompts) == 2 and "1900" in gen.prompts[1] and "L01" in gen.prompts[1]
    assert attempts[0]["rejected"][0]["id"] == "L01"


def test_a_script_still_unsupported_after_all_attempts_stops_the_run_and_names_the_lines():
    bad = _script([_line("L01", "The pump was built in 1900."), _line("L02", "Henry Ross is famous.")])
    gen = _gen(json.dumps(bad))
    with pytest.raises(ValidationError, match="L01.*L02|L02.*L01"):
        llm.write_script("x", "en", CLAIMS, CHAPTERS, gen, max_attempts=2)
    assert len(gen.prompts) == 2


def test_a_wrong_number_of_chapters_is_rejected_before_the_lines_are_checked():
    one_chapter = {"title": "Pumps", "chapters": CHAPTERS[:1],
                   "lines": [_line("L01", "A water pump moves water from a low place to a high place.")]}
    gen = _gen(json.dumps(one_chapter))
    with pytest.raises(ValidationError, match="chapters"):
        llm.write_script("x", "en", CLAIMS, CHAPTERS, gen, max_attempts=1, expected_chapters=2)


# ---- the 4-bit model: pinned, and configured for 4-bit

def test_the_llm_is_a_pinned_revision_of_qwen_2_5_7b_instruct():
    assert llm.LLM_SPEC_REPO == "Qwen/Qwen2.5-7B-Instruct"
    assert len(llm.LLM_SPEC_REVISION) == 40 and set(llm.LLM_SPEC_REVISION) <= set("0123456789abcdef")


def test_the_model_is_loaded_in_4_bit_with_nf4_and_float16_compute():
    q = llm.quantization_settings()
    assert q == {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4", "bnb_4bit_compute_dtype": "float16"}


def test_the_model_is_listed_in_the_model_manifest_with_its_files():
    from pipeline import model_fetch as M
    spec = M.spec_by_name("qwen_llm")
    assert spec.repo == llm.LLM_SPEC_REPO and spec.revision == llm.LLM_SPEC_REVISION
    names = {f.path for f in spec.files}
    assert {"config.json", "tokenizer.json", "model.safetensors.index.json"} <= names
    assert sum(1 for n in names if n.startswith("model-0000")) == 4
