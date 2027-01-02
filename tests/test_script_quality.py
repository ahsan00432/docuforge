"""Script quality (request 4): spoken narration in a documentary structure, framing lines that add no facts,
line lengths, copy flags, and a review file that shows each line beside its sources. Test first.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import llm  # noqa: E402

CLAIMS = {
    "C001": {"id": "C001", "claim": "A water pump moves water from a low place to a high place.",
             "quote": "A water pump moves water from a low place to a high place.", "source": "notes.txt",
             "location": "line 1"},
    "C002": {"id": "C002", "claim": "The first pump was built in 1868 by Henry Ross.",
             "quote": "The first pump was built in 1868 by Henry Ross.", "source": "https://example.org/pumps",
             "location": "p. 2"},
}
CHAPTERS = [{"id": "C1", "title": "Lifting"}, {"id": "C2", "title": "Driving"}]

HOOK = "Every day, millions of people turn on a tap and water flows."
CONTEXT = "A pump lifts water from low ground to higher ground, usually with a motor."
STEP1 = "The motor turns an impeller inside a sealed casing."
TRANSITION = "Now for the part that does the work."
STEP2 = "Then the spinning blades push water outward and upward."
WHY = "For cities, clean water depends on pumps working every day."
ENDING = "So the next time water flows from a tap, think of the pump."


def line(lid, text, role, claims=(), chapter="C1"):
    return {"id": lid, "chapter": chapter, "text": text, "claim_ids": list(claims), "mood": "plain",
            "visual_idea": "water", "is_reconstruction": False, "role": role,
            "is_framing": role in llm.FRAMING_ROLES}


def good_script():
    return {"title": "Pumps", "chapters": CHAPTERS, "lines": [
        line("L01", HOOK, "hook"),
        line("L02", CONTEXT, "context", ["C001"]),
        line("L03", STEP1, "step", ["C001"]),
        line("L04", TRANSITION, "transition"),
        line("L05", STEP2, "step", ["C001"], chapter="C2"),
        line("L06", WHY, "why", ["C002"], chapter="C2"),
        line("L07", ENDING, "ending", chapter="C2"),
    ]}


def _gen(*outputs):
    queue = list(outputs)

    def generate(prompt):
        generate.prompts.append(prompt)
        return queue.pop(0) if len(queue) > 1 else queue[0]
    generate.prompts = []
    return generate


def _write(script, max_attempts=1):
    return llm.write_script("Water pumps", "en", CLAIMS, CHAPTERS, _gen(json.dumps(script)),
                            max_attempts=max_attempts)


def _problems(ln, script_lines=None):
    return llm.support_problems(ln, CLAIMS, "en", ["C1", "C2"])


# ---- structure and framing

def test_a_well_structured_script_is_accepted_and_the_framing_lines_need_no_citation():
    script, attempts = _write(good_script())
    assert [ln["role"] for ln in script["lines"]] == ["hook", "context", "step", "transition", "step", "why", "ending"]
    assert attempts[-1]["rejected"] == []


def test_the_script_must_open_with_a_hook_and_close_with_the_ending():
    s = good_script()
    s["lines"][-1]["role"], s["lines"][-1]["is_framing"] = "why", False
    s["lines"][-1]["claim_ids"] = ["C002"]
    try:
        _write(s)
    except llm.ValidationError as e:
        assert "ending" in str(e)
    else:
        raise AssertionError("a script without an ending was accepted")


def test_the_structure_order_is_checked_hook_context_steps_why_ending():
    s = good_script()
    s["lines"][1], s["lines"][5] = s["lines"][5], s["lines"][1]   # why now comes before the context
    try:
        _write(s)
    except llm.ValidationError as e:
        assert "order" in str(e)
    else:
        raise AssertionError("an out-of-order script was accepted")


def test_the_ending_must_return_to_the_opening():
    s = good_script()
    s["lines"][-1]["text"] = "Thanks for watching, and see you next week."
    try:
        _write(s)
    except llm.ValidationError as e:
        assert "opening" in str(e)
    else:
        raise AssertionError("an ending that does not return to the hook was accepted")


def test_a_framing_line_with_a_number_is_refused():
    assert any("number" in p for p in _problems(line("L01", "Every day, 12 people turn on a tap.", "hook")))


def test_a_framing_line_with_a_name_is_refused():
    assert any("name" in p for p in _problems(line("L01", "Every day, Henry turns on a tap and water flows.", "hook")))


def test_a_framing_role_must_be_marked_is_framing_and_only_framing_roles_may_be():
    wrong = line("L01", HOOK, "hook")
    wrong["is_framing"] = False
    assert any("is_framing" in p for p in _problems(wrong))
    step = line("L02", STEP1, "step", ["C001"])
    step["is_framing"] = True
    assert any("is_framing" in p for p in _problems(step))


def test_a_framing_line_adds_no_facts_even_when_it_cites_a_claim():
    ln = line("L01", HOOK, "hook", ["C001"])
    assert any("framing" in p for p in _problems(ln))


# ---- length

def test_a_line_shorter_than_6_words_or_longer_than_20_is_refused():
    assert any("words" in p for p in _problems(line("L02", "Pumps work.", "context", ["C001"])))
    long_text = " ".join(["water"] * 21) + "."
    assert any("words" in p for p in _problems(line("L02", long_text, "step", ["C001"])))


def test_a_line_of_8_to_18_words_passes_the_length_rule():
    assert not any("words" in p for p in _problems(line("L02", STEP1, "step", ["C001"])))


# ---- copying the source

def test_a_line_that_copies_its_source_is_flagged_not_rejected():
    copied = line("L02", "A water pump moves water from a low place to a high place.", "context", ["C001"])
    script, _ = _write({"title": "Pumps", "chapters": CHAPTERS, "lines": [
        line("L01", HOOK, "hook"), copied, line("L03", ENDING, "ending")]})
    flagged = script["lines"][1]
    assert flagged["flags"] and flagged["flags"][0]["kind"] == "copies_source"
    assert flagged["flags"][0]["claim_id"] == "C001"


def test_a_paraphrase_is_not_flagged():
    assert llm.copy_flags(line("L02", CONTEXT, "context", ["C001"]), CLAIMS) == []


# ---- prompt

def test_the_prompt_asks_for_spoken_narration_the_structure_and_the_lengths():
    prompt = llm.build_prompt("Water pumps", "en", CLAIMS, CHAPTERS)
    for word in ("spoken", "hook", "context", "transition", "why", "ending", "is_framing", "8", "18"):
        assert word in prompt, word
    assert "not copy" in prompt.lower() or "do not copy" in prompt.lower()


# ---- the approval view: each line beside its sources

def test_the_review_shows_each_line_beside_its_sources_and_flags():
    s = good_script()
    s["lines"][1]["flags"] = llm.copy_flags(s["lines"][1], CLAIMS)
    s["lines"][1]["text"] = "A water pump moves water from a low place to a high place."
    s["lines"][1]["flags"] = llm.copy_flags(s["lines"][1], CLAIMS)
    text = llm.review_table(s, CLAIMS)
    assert "L02" in text and "A water pump moves water from a low place to a high place." in text
    assert "C001" in text and "notes.txt" in text and "line 1" in text
    assert "COPIES C001" in text                       # the flag is visible at the gate
    assert "framing, no source" in text                # framing lines say why they have no source
    assert "L06" in text and "https://example.org/pumps" in text and "p. 2" in text
    assert text.index("L01") < text.index("L07")       # in script order
