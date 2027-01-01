"""Section 2: one module holds every language profile; no if/else on language elsewhere."""
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import languages as L  # noqa: E402

REQUIRED = ("code", "name", "direction", "shaping_language", "tts_engine", "asr_code", "font_regular",
            "font_bold", "digits", "sentence_end", "clause_marks", "subtitle_max_chars", "subtitle_max_lines",
            "label_ai_reconstruction", "fixture_script", "placeholder", "read_number")


def test_every_profile_defines_every_field():
    assert set(L.PROFILES) == {"en", "hi", "ur"}
    for code, p in L.PROFILES.items():
        for field in REQUIRED:
            assert hasattr(p, field), (code, field)


def test_unknown_language_is_a_clear_error():
    with pytest.raises(L.UnknownLanguage) as e:
        L.profile("fr")
    assert "en, hi, ur" in str(e.value)


def test_tts_engines_follow_the_plan():
    assert L.profile("en").tts_engine == "kokoro"
    assert L.profile("hi").tts_engine == "chatterbox"
    assert L.profile("ur").tts_engine == "recording"      # Urdu TTS is NOT VERIFIED: user recordings only


def test_direction_and_sentence_punctuation():
    en, hi, ur = L.profile("en"), L.profile("hi"), L.profile("ur")
    assert (en.direction, hi.direction, ur.direction) == ("ltr", "ltr", "rtl")
    assert "." in en.sentence_end and "।" in hi.sentence_end
    assert "۔" in ur.sentence_end and "؟" in ur.sentence_end and "،" in ur.clause_marks


def test_subtitle_limits_are_the_same_in_every_profile():
    for p in L.PROFILES.values():
        assert (p.subtitle_max_chars, p.subtitle_max_lines) == (42, 2)


def test_labels_are_written_in_their_own_script():
    assert re.fullmatch(r"[A-Z ]+", L.profile("en").label_ai_reconstruction)
    assert any("\u0900" <= ch <= "\u097f" for ch in L.profile("hi").label_ai_reconstruction)
    assert any("\u0600" <= ch <= "\u06ff" for ch in L.profile("ur").label_ai_reconstruction)


def test_no_language_branches_outside_the_profile_module():
    pattern = re.compile(r"""language\s*(==|!=|in)\s*[\(\[]?\s*["'](en|hi|ur)["']""")
    offenders = []
    for path in sorted((ROOT / "pipeline").glob("*.py")):
        if path.name == "languages.py":
            continue
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if pattern.search(line):
                offenders.append(f"{path.name}:{n}: {line.strip()}")
    assert offenders == [], offenders


def test_each_language_has_a_placeholder_script_with_the_same_structure():
    en = json.loads((ROOT / "fixtures" / "sample_script.json").read_text(encoding="utf-8"))
    for code in ("hi", "ur"):
        p = L.profile(code)
        data = json.loads((ROOT / "fixtures" / p.fixture_script).read_text(encoding="utf-8"))
        assert p.placeholder is True
        assert "PLACEHOLDER" in data["_note"] and "native-speaker review" in data["_note"]
        assert [c["id"] for c in data["chapters"]] == [c["id"] for c in en["chapters"]]
        assert [(l["id"], l["chapter"], l["claim_ids"], l["is_reconstruction"]) for l in data["lines"]] == \
               [(l["id"], l["chapter"], l["claim_ids"], l["is_reconstruction"]) for l in en["lines"]]
        assert data["title"] and all(l["text"].strip() for l in data["lines"])


def test_english_profile_is_not_a_placeholder():
    assert L.profile("en").placeholder is False
    assert L.profile("en").fixture_script == "sample_script.json"


def test_the_dry_run_script_comes_from_the_profile(tmp_path):
    import yaml
    from pipeline import stages as S
    from pipeline.state import Manifest
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    bundle = tmp_path / "project_bundle"
    (bundle / "docs").mkdir(parents=True)
    ctx = S.Ctx(bundle=bundle, temp=tmp_path / "temp", cfg=cfg, manifest=Manifest(bundle), fixtures=ROOT / "fixtures",
                dry_run=True, auto_approve=True, log=lambda *_: None, settings={"language": "hi", "prompt": ""})
    script = S.s02_script(ctx, _claims())
    assert script["title"] == json.loads((ROOT / "fixtures" / "sample_script_hi.json")
                                         .read_text(encoding="utf-8"))["title"]


def _claims():
    data = json.loads((ROOT / "fixtures" / "sample_claims.json").read_text(encoding="utf-8"))
    return {c["id"]: c for c in data["claims"] if c.get("claim") and c.get("source")}
