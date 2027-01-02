"""Item 10: a 4-bit LLM writes the script and the scene specs from the claims. Every line is checked.

- The model: Qwen/Qwen2.5-7B-Instruct at a pinned revision (Apache-2.0), loaded in 4-bit NF4 with float16
  compute (bitsandbytes). It is exclusive on a GPU: nothing else is loaded with it.
- The prompt: the documentary idea (PROMPT), the language, the claims with their quotes, and the chapter ids.
- The checks on each line, in order of strictness:
  1. it cites at least one claim (or is marked is_reconstruction, which the viewer is told);
  2. every cited claim id exists;
  3. every number is in the cited claims (digits folded, so 1868 and १८६८ match);
  4. for English, every name (a capitalised word that is not at a sentence start) is in the cited claims;
  5. a scene spec passes engines.validate_spec.
- A refused script is sent back once per attempt with the reasons. If the last attempt is still refused, the
  run stops and names the lines: nothing is dropped silently.
"""
import json
import re

from . import engines, languages, textnorm
from .errors import ValidationError

LLM_SPEC_REPO = "Qwen/Qwen2.5-7B-Instruct"
LLM_SPEC_REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"   # checked on the Hugging Face API
MAX_NEW_TOKENS = 3000
REQUIRED_KEYS = ("id", "chapter", "text", "claim_ids", "is_reconstruction", "visual_idea", "role", "is_framing")
# The documentary structure, in order. "step" and "transition" lines sit in the middle, in the order of the steps.
ROLES = ("hook", "context", "step", "transition", "why", "ending")
FRAMING_ROLES = ("hook", "transition", "ending")    # add no facts: is_framing, no numbers, no names, no citation
ROLE_ORDER = {"hook": 0, "context": 1, "step": 2, "transition": 2, "why": 3, "ending": 4}
MIN_WORDS, MAX_WORDS = 6, 20          # the prompt asks for 8 to 18; the checks allow a little more
COPY_RUN_WORDS = 8                    # this many words in a row from a cited claim is a copy
COPY_RATIO = 0.85                     # or this much of the line matched in order
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
# The exact scene format, one example per engine kind. A scene is the object itself in the line's "scene"
# field (no wrapper), or null. Limits are those of engines.py: idea 14 words, labels 4 words, at most 5 labels.
SCENE_EXAMPLES = (
    {"kind": "flow", "idea": "Water moves from the well to the tank.", "stages": ["Well", "Pump", "Tank"]},
    {"kind": "cycle", "idea": "The impeller spins water around again.", "stages": ["Inlet", "Spin", "Outlet"]},
    {"kind": "cutaway", "idea": "Inside the pump, the impeller pushes water outward.",
     "outside": "Casing", "inside": "Impeller"},
    {"kind": "compare", "idea": "A pump lifts water; a valve only stops it.", "left": "Pump", "right": "Valve"},
)
SCENE_RULES = ("idea: one sentence, at most 14 words; labels: at most 4 words each, at most 5 labels per scene; "
               "flow needs 2 to 5 stages, cycle needs 3 to 5 stages, cutaway needs outside and inside, "
               "compare needs left and right. Write \"scene\": null when no scene helps the line.")


def quantization_settings() -> dict:
    """bitsandbytes 4-bit: NF4 weights, float16 compute. Passed as BitsAndBytesConfig(**this)."""
    return {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4", "bnb_4bit_compute_dtype": "float16"}


def parse_script(text: str) -> dict:
    """The first JSON object in the model's answer (a code fence or prose around it is allowed)."""
    decoder = json.JSONDecoder()
    start = text.find("{")
    while start != -1:
        try:
            obj, _end = decoder.raw_decode(text, start)
            if isinstance(obj, dict) and "lines" in obj:
                return obj
        except json.JSONDecodeError:
            pass
        start = text.find("{", start + 1)
    raise ValidationError("the model's answer has no JSON script (an object with 'lines')")


def _numbers(s: str) -> set:
    return {n.replace(",", "") for n in _NUMBER.findall(textnorm.fold_digits(s))}


def support_problems(line: dict, claims: dict, language: str = "en", chapter_ids=None) -> list:
    """Reasons this line must not be used (empty list: the line is supported by its claims)."""
    problems = []
    missing = [k for k in REQUIRED_KEYS if k not in line]
    if missing:
        return [f"missing keys {missing}"]
    text = str(line.get("text") or "")
    if not text.strip():
        problems.append("empty text")
    if chapter_ids is not None and line["chapter"] not in chapter_ids:
        problems.append(f"unknown chapter {line['chapter']}")
    role = line.get("role")
    if role not in ROLES:
        problems.append(f"role {role!r} is not one of {', '.join(ROLES)}")
    if bool(line.get("is_framing")) != (role in FRAMING_ROLES):
        problems.append("is_framing must be true for hook, transition and ending lines, and only for them")
    n_words = len(text.split())
    if text.strip() and not MIN_WORDS <= n_words <= MAX_WORDS:
        problems.append(f"line has {n_words} words; write 8 to 18")
    cited = list(line.get("claim_ids") or [])
    if line.get("is_framing"):
        if cited:
            problems.append("framing line must not cite claims: it adds no facts")
        if _NUMBER.search(textnorm.fold_digits(text)):
            problems.append("framing line has a number: move the number into a fact line")
        if languages.profile(language).checks_names:
            framing_names = _names(" ".join(text.split()[1:]))   # the first word of a sentence is not a name
            if framing_names:
                problems.append(f"framing line has a name ({', '.join(framing_names)}): move it into a fact line")
        return problems
    reconstruction = bool(line.get("is_reconstruction"))
    if not cited and not reconstruction:
        problems.append("cites no claim: give the claim ids it comes from, or mark is_reconstruction true")
    known = []
    for cid in cited:
        if cid in claims:
            known.append(claims[cid])
        else:
            problems.append(f"cites unknown claim {cid}")
    pool = " ".join(f"{c.get('claim', '')} {c.get('quote', '')}" for c in known)
    pool_numbers = _numbers(pool)
    for n in sorted(_numbers(text) - pool_numbers):
        problems.append(f"number {n} is not in the cited claims")
    if languages.profile(language).checks_names and not reconstruction and known:
        pool_lower = pool.lower()
        for name in _names(text):
            if name.lower() not in pool_lower:
                problems.append(f"name {name} is not in the cited claims")
    return problems


def _words(s: str) -> list:
    out = []
    for w in textnorm.fold_digits(s).split():
        w = w.strip(".,;:!?\"'()[]").lower()
        if w:
            out.append(w)
    return out


def copy_flags(line: dict, claims: dict) -> list:
    """Flags (not rejections) for a line that copies a cited claim almost word for word."""
    from difflib import SequenceMatcher
    words = _words(str(line.get("text") or ""))
    flags = []
    if not words:
        return flags
    for cid in line.get("claim_ids") or []:
        if cid not in claims:
            continue
        src = _words(str(claims[cid].get("quote") or ""))
        if not src:
            continue
        sm = SequenceMatcher(None, words, src, autojunk=False)
        run = sm.find_longest_match(0, len(words), 0, len(src)).size
        ratio = sum(b.size for b in sm.get_matching_blocks()) / len(words)
        if run >= COPY_RUN_WORDS or ratio >= COPY_RATIO:
            flags.append({"kind": "copies_source", "claim_id": cid, "longest_run": run,
                          "match": round(ratio, 2)})
    return flags


def structure_problems(lines: list) -> list:
    """Whole-script structure: hook first, ending last, roles in order, and the ending returns to the hook."""
    if not lines:
        return ["the script has no lines"]
    roles = [ln.get("role") for ln in lines]
    problems = []
    if roles[0] != "hook":
        problems.append("the script must open with a hook line")
    if roles[-1] != "ending":
        problems.append("the script must end with an ending line")
    ranks = [ROLE_ORDER.get(r, -1) for r in roles]
    if any(b < a for a, b in zip(ranks, ranks[1:])):
        problems.append("the roles are out of order: follow hook, context, step, why, ending")
    if roles[0] == "hook" and roles[-1] == "ending":
        hook_words = {w for w in _words(str(lines[0].get("text") or "")) if len(w) >= 4 and w not in _FUNCTION_WORDS}
        end_words = {w for w in _words(str(lines[-1].get("text") or "")) if len(w) >= 4}
        if not hook_words & end_words:
            problems.append("the ending must return to the opening: reuse a subject word from the hook")
    return problems


def scene_problems(line: dict) -> list:
    """Reasons the line's scene is not usable (empty list: no scene, or a valid one). A bad scene is dropped
    by write_script and flagged; it never rejects the narration."""
    scene = line.get("scene")
    if scene is None:
        return []
    try:
        engines.validate_spec(scene)
    except engines.EngineError as e:
        return [str(e)]
    return []


def _scene_formats() -> str:
    lines = [json.dumps(ex) for ex in SCENE_EXAMPLES]
    return "Allowed scene formats (one per kind; the object itself, no wrapper):\n" + "\n".join(lines)


# Function words that are capitalised only because they start a sentence. Every other capitalised word is a
# name or a term, and must appear in the cited claims, wherever it stands in the sentence.
_FUNCTION_WORDS = {
    "the", "a", "an", "it", "this", "that", "these", "those", "in", "on", "at", "for", "after", "before", "when",
    "while", "as", "and", "but", "or", "so", "if", "then", "there", "here", "they", "he", "she", "we", "you", "i",
    "his", "her", "their", "our", "its", "by", "from", "with", "to", "of", "not", "no", "yes", "one", "each",
    "every", "all", "some", "many", "most", "more", "first", "last", "today", "now", "during", "until", "because",
}


def _names(text: str) -> list:
    """Capitalised words that are not common function words."""
    names = []
    for raw in text.split():
        word = raw.strip(".,;:!?\"'()[]")
        if word and word[0].isupper() and word.isalpha() and len(word) > 1 and word.lower() not in _FUNCTION_WORDS:
            names.append(word)
    return names


def build_prompt(idea: str, language: str, claims: dict, chapters: list, n_lines=None, feedback=None) -> str:
    name = languages.profile(language).name
    claim_lines = "\n".join(
        f"- {cid}: \"{c.get('quote') or c.get('claim')}\" (source: {c.get('source', '?')}, "
        f"{c.get('location', '')})" for cid, c in claims.items())
    chapter_lines = "\n".join(f"- {c['id']}: {c['title']}" for c in chapters)
    parts = [
        "You write the script for a short documentary. It is spoken narration for a listener: write it in your own "
        "words; do not copy sentences from the claims.",
        f"Documentary idea: {idea.strip() or '(no idea given: use the claims only)'}",
        f"Write all narration text in {name}.",
        "Structure, in this order: hook (role hook), context (role context), the steps in the order they happen "
        "(role step, with transition lines between them where useful), why it matters (role why), and an ending "
        "(role ending) that returns to the subject of the hook.",
        "Hook, transition and ending lines are framing: set is_framing to true, give them no claim_ids, and put no "
        "numbers or names in them. Every other line is is_framing false and cites the claim ids it comes from.",
        "Each line is 8 to 18 words and links naturally to the line before it.",
        "Use only these claims. Every factual line cites the claim ids it comes from in claim_ids.",
        "Every number and every name in a line must appear in the claims that line cites.",
        "If a line dramatises something that no claim says, set is_reconstruction to true; do not state it as fact.",
        f"Chapters (use these ids, in order):\n{chapter_lines}",
        f"Claims:\n{claim_lines}",
        "Each line has a \"scene\" field: " + SCENE_RULES + "\n" + _scene_formats(),
    ]
    if n_lines:
        parts.append(f"Write about {n_lines} lines.")
    if feedback:
        parts.append("Your previous answer was refused. Fix these and write the whole script again:\n" + feedback)
    parts.append("Answer with one JSON object only: {\"title\": str, \"chapters\": [{\"id\", \"title\"}], "
                 "\"lines\": [{\"id\", \"chapter\", \"role\", \"is_framing\", \"text\", \"claim_ids\", \"mood\", "
                 "\"visual_idea\", \"is_reconstruction\", \"scene\"}]}")
    return "\n\n".join(parts)


def write_script(idea: str, language: str, claims: dict, chapters: list, generate, *, max_attempts: int = 3,
                 expected_chapters: int = None, n_lines: int = None):
    """Returns (script, attempts). `generate(prompt) -> text` is the model. Raises ValidationError when the last
    attempt is still refused; the message names every refused line and reason."""
    feedback, attempts, last_problems = None, [], []
    chapter_ids = [c["id"] for c in chapters]
    for n in range(1, max_attempts + 1):
        prompt = build_prompt(idea, language, claims, chapters, n_lines=n_lines, feedback=feedback)
        record = {"attempt": n, "rejected": [], "chapter_problem": ""}
        try:
            script = parse_script(generate(prompt))
        except ValidationError as e:
            record["error"] = str(e)
            attempts.append(record)
            last_problems = [str(e)]
            feedback = f"- {e}"
            continue
        if expected_chapters is not None and len(script.get("chapters") or []) != expected_chapters:
            record["chapter_problem"] = (f"the script has {len(script.get('chapters') or [])} chapters; "
                                         f"config.yaml needs {expected_chapters}")
        record["dropped_scenes"] = []
        record["structure_problem"] = structure_problems(script.get("lines") or [])
        for ln in script.get("lines") or []:
            ln["flags"] = copy_flags(ln, claims)
            reasons = support_problems(ln, claims, language, chapter_ids)
            if reasons:
                record["rejected"].append({"id": ln.get("id", "?"), "reasons": reasons})
            bad_scene = scene_problems(ln)
            if bad_scene:
                record["dropped_scenes"].append({"id": ln.get("id", "?"), "reason": "; ".join(bad_scene)})
                ln["scene"] = None
        attempts.append(record)
        if not record["rejected"] and not record["chapter_problem"] and not record["structure_problem"] \
                and script.get("lines"):
            return script, attempts   # dropped scenes (if any) are in attempts[-1]["dropped_scenes"]
        last_problems = [record["chapter_problem"]] if record["chapter_problem"] else []
        last_problems += record["structure_problem"]
        last_problems += [f"{r['id']}: {'; '.join(r['reasons'])}" for r in record["rejected"]]
        feedback = "\n".join(f"- {p}" for p in last_problems if p) + "\n" + _scene_formats()
    err = ValidationError(f"the script was refused after {max_attempts} attempts: " + " | ".join(last_problems))
    err.attempts = attempts          # every attempt, so the run can save them for review
    raise err


class Qwen4Bit:
    """The real model. Loaded in 4-bit on the GPU the pool gives it; `generate(prompt)` returns the answer text."""

    def __init__(self, local_dir, device: str, log=print):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        log(f"llm: loading {LLM_SPEC_REPO} @ {LLM_SPEC_REVISION[:12]} in 4-bit on {device}")
        self.tokenizer = AutoTokenizer.from_pretrained(str(local_dir))
        self.model = AutoModelForCausalLM.from_pretrained(
            str(local_dir), quantization_config=BitsAndBytesConfig(**quantization_settings()),
            device_map={"": device}, dtype=torch.float16)
        self.device = device
        self.label = f"{LLM_SPEC_REPO} (4-bit NF4, {device})"

    def generate(self, prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        enc = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt",
                                                 return_dict=True)
        ids = enc["input_ids"].to(self.model.device)
        mask = enc["attention_mask"].to(self.model.device)
        out = self.model.generate(ids, attention_mask=mask, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                  pad_token_id=self.tokenizer.eos_token_id)
        return self.tokenizer.decode(out[0][ids.shape[1]:], skip_special_tokens=True)


def load_llm(models_dir, device: str, log=print):
    from pathlib import Path
    from . import model_fetch
    spec = model_fetch.spec_by_name("qwen_llm")
    try:
        model_fetch.fetch_model(spec, Path(models_dir), log=log)
    except model_fetch.FetchError as e:
        raise ValidationError(f"the script model could not be downloaded: {e}")
    return Qwen4Bit(Path(models_dir) / spec.name, device, log=log)


def unload_llm(engine) -> None:
    import gc
    engine.model = None
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass


def review_table(script: dict, claims: dict) -> str:
    """The approval view: each line with its role, its text, and the sources it cites (id, source, location,
    quote). Framing lines say they need no source. Copy flags are shown as COPIES <claim id>."""
    out = [f"# Script review: {script.get('title', '')}".rstrip(), "",
           "Each line beside the sources it cites. Framing lines add no facts and cite nothing.", ""]
    for ln in script.get("lines") or []:
        role = ln.get("role", "?")
        out.append(f"## {ln.get('id', '?')} · {role} · chapter {ln.get('chapter', '?')}")
        out.append(f"> {ln.get('text', '')}")
        if ln.get("is_framing"):
            out.append("- Sources: framing, no source needed")
        elif ln.get("claim_ids"):
            for cid in ln["claim_ids"]:
                c = claims.get(cid, {})
                out.append(f"- Source {cid}: {c.get('source', '?')}, {c.get('location', '') or 'no location'}; "
                           f"\"{c.get('quote') or c.get('claim', '')}\"")
        else:
            out.append("- Sources: none (reconstruction, shown as such to the viewer)")
        for f in ln.get("flags") or []:
            if f.get("kind") == "copies_source":
                out.append(f"- FLAG: COPIES {f['claim_id']} (longest run {f['longest_run']} words; "
                           f"match {f['match']})")
        out.append("")
    return "\n".join(out)
