"""Item 9: the user's files and URLs become claims, each with its source and location. Test first."""
import hashlib
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import research as R  # noqa: E402
from pipeline.errors import ValidationError  # noqa: E402


def _notes(tmp_path, text, name="notes.txt"):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


def test_each_sentence_of_a_text_file_is_a_claim_with_its_file_and_line(tmp_path):
    p = _notes(tmp_path, "The pump lifts water from a low place to a high place.\n"
                         "It was first built in 1868 in a small village.\n")
    claims = R.claims_from_sources([str(p)], "en")
    assert [c["claim"] for c in claims] == ["The pump lifts water from a low place to a high place.",
                                            "It was first built in 1868 in a small village."]
    assert all(c["source"] == "notes.txt" for c in claims)
    assert [c["location"] for c in claims] == ["line 1", "line 2"]
    assert all(c["quote"] == c["claim"] and c["status"] == "ok" for c in claims)


def test_claims_have_sequential_ids_and_the_same_input_gives_the_same_claims(tmp_path):
    p = _notes(tmp_path, "One fact about pumps is stated here.\nAnother fact about water is stated here.\n")
    a = R.claims_from_sources([str(p)], "en")
    b = R.claims_from_sources([str(p)], "en")
    assert [c["id"] for c in a] == ["C001", "C002"]
    assert a == b


def test_short_fragments_and_empty_lines_are_not_claims(tmp_path):
    p = _notes(tmp_path, "\n\nYes.\nOK then.\nA water pump needs a motor to turn its wheel.\n")
    claims = R.claims_from_sources([str(p)], "en")
    assert [c["claim"] for c in claims] == ["A water pump needs a motor to turn its wheel."]


def test_the_source_records_a_hash_of_the_file_and_never_an_absolute_path(tmp_path):
    p = _notes(tmp_path, "The pump lifts water from a low place to a high place.\n")
    c = R.claims_from_sources([str(p)], "en")[0]
    assert c["sha256"] == hashlib.sha256(p.read_bytes()).hexdigest()
    assert str(tmp_path) not in " ".join(str(v) for v in c.values())


def test_a_url_is_fetched_and_cited_by_its_address_with_a_block_location():
    html = ("<html><head><style>p{color:red}</style><script>var x=1;</script></head><body>"
            "<h1>Pumps</h1><p>The pump lifts water from a low place to a high place.</p>"
            "<p>It was first built in 1868 in a small village.</p></body></html>")
    seen = []

    def fetch(url):
        seen.append(url)
        return html.encode("utf-8"), "text/html; charset=utf-8"

    claims = R.claims_from_sources(["https://example.org/pumps"], "en", fetch=fetch)
    assert seen == ["https://example.org/pumps"]
    assert "var x" not in " ".join(c["claim"] for c in claims) and "color:red" not in " ".join(c["claim"] for c in claims)
    assert [c["source"] for c in claims] == ["https://example.org/pumps"] * 2
    assert [c["location"] for c in claims] == ["block 2", "block 3"]   # block 1 is the heading


@pytest.mark.parametrize("bad", ["file:///etc/passwd", "ftp://example.org/x", "javascript:alert(1)"])
def test_only_http_and_https_addresses_are_fetched(bad):
    with pytest.raises(ValidationError, match="http or https"):
        R.claims_from_sources([bad], "en", fetch=lambda u: (b"", "text/plain"))


def test_a_pdf_or_word_file_is_refused_with_a_clear_message(tmp_path):
    p = tmp_path / "report.pdf"
    p.write_bytes(b"%PDF-1.4 ...")
    with pytest.raises(ValidationError, match="convert it to .txt"):
        R.claims_from_sources([str(p)], "en")


def test_a_missing_file_is_refused(tmp_path):
    with pytest.raises(ValidationError, match="not found"):
        R.claims_from_sources([str(tmp_path / "nope.txt")], "en")


def test_a_hindi_text_splits_on_the_danda_and_full_stop(tmp_path):
    p = _notes(tmp_path, "पंप पानी को नीचे से ऊपर उठाता है। यह एक सरल मशीन है।\n", name="hi.txt")
    claims = R.claims_from_sources([str(p)], "hi")
    assert [c["claim"] for c in claims] == ["पंप पानी को नीचे से ऊपर उठाता है।", "यह एक सरल मशीन है।"]


def test_no_sources_in_a_real_run_is_an_error_not_a_placeholder():
    with pytest.raises(ValidationError, match="SOURCES"):
        R.claims_from_sources([], "en", require=True)


def test_dry_run_with_no_sources_is_allowed_elsewhere():
    assert R.claims_from_sources([], "en", require=False) == []


# --- the stage: a real run reads SOURCES into docs/claims.json (dry run keeps the built-in facts) ---

def _ctx(tmp_path, sources, dry_run=False):
    import yaml
    from pipeline import stages as S
    from pipeline.state import Manifest
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    bundle = tmp_path / "en"
    bundle.mkdir(parents=True, exist_ok=True)
    return S.Ctx(bundle=bundle, temp=tmp_path / "temp", cfg=cfg, manifest=Manifest(bundle),
                 fixtures=ROOT / "fixtures", dry_run=dry_run, auto_approve=False, log=lambda *a: None,
                 settings={"language": "en", "prompt": "", "sources": sources},
                 recordings_dir=tmp_path / "none", models_dir=tmp_path / "models")


def test_a_real_run_writes_claims_json_and_sources_md_from_the_sources(tmp_path):
    import json
    from pipeline import stages as S
    src = _notes(tmp_path, "The pump lifts water from a low place to a high place.\n")
    ctx = _ctx(tmp_path, [str(src)])
    claims = S.s01_research(ctx)
    assert [c["source"] for c in claims.values()] == ["notes.txt"]
    saved = json.loads((ctx.bundle / "docs" / "claims.json").read_text(encoding="utf-8"))
    assert saved["claims"][0]["location"] == "line 1"
    assert "notes.txt" in (ctx.bundle / "docs" / "sources.md").read_text(encoding="utf-8")
    assert str(tmp_path) not in (ctx.bundle / "docs" / "claims.json").read_text(encoding="utf-8")


def test_a_real_run_without_sources_stops_before_any_fact_is_written(tmp_path):
    from pipeline import stages as S
    ctx = _ctx(tmp_path, [])
    with pytest.raises(ValidationError, match="SOURCES"):
        S.s01_research(ctx)
    assert not (ctx.bundle / "docs" / "claims.json").exists()


def test_the_dry_run_keeps_the_built_in_placeholder_facts(tmp_path):
    from pipeline import stages as S
    ctx = _ctx(tmp_path, [], dry_run=True)
    import json
    fixture = json.loads((ROOT / "fixtures" / "sample_claims.json").read_text(encoding="utf-8"))["claims"]
    claims = S.s01_research(ctx)
    assert set(claims) == {c["id"] for c in fixture if c.get("claim") and c.get("source")}
