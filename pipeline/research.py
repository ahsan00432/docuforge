"""Item 9: the user's files and web pages become claims. Each claim keeps its source and its location.

- Text files (.txt, .md): each line is a block; its sentences are claims, located at "line N".
- Web pages (http or https only): visible text is kept, scripts and styles dropped; blocks are paragraphs,
  located at "block N" (its position on the page, headings included), and the source is the address.
- Sentences: the language profile decides (languages.split_sentences): English uses spaCy's rule-based
  sentencizer (no model download); Hindi and Urdu split on their own full stops and the Western marks.
- A claim must have at least MIN_WORDS words and a letter. Short fragments are not facts.
- A real run needs sources (require=True); there is no placeholder fact in a real run.
"""
import hashlib
import html
import re
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

from . import languages
from .errors import ValidationError

MIN_WORDS = 5
MAX_BYTES = 5 * 1024 * 1024
TEXT_SUFFIXES = (".txt", ".md")
UNSUPPORTED = (".pdf", ".doc", ".docx", ".odt", ".rtf", ".epub")
_BLOCK_TAGS = {"p", "div", "li", "tr", "br", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article", "blockquote"}
_SKIP_TAGS = {"script", "style", "noscript", "template", "head"}


class _TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.blocks, self._buf, self._skip = [], [], 0

    def handle_starttag(self, tag, attrs):
        if tag in _SKIP_TAGS:
            self._skip += 1
        elif tag in _BLOCK_TAGS:
            self._flush()

    def handle_endtag(self, tag):
        if tag in _SKIP_TAGS and self._skip:
            self._skip -= 1
        elif tag in _BLOCK_TAGS:
            self._flush()

    def handle_data(self, data):
        if not self._skip:
            self._buf.append(data)

    def _flush(self):
        text = " ".join(" ".join(self._buf).split())
        if text:
            self.blocks.append(text)
        self._buf = []

    def close(self):
        super().close()
        self._flush()


def html_blocks(raw: bytes, charset: str = "utf-8") -> list:
    parser = _TextExtractor()
    parser.feed(raw.decode(charset or "utf-8", errors="replace"))
    parser.close()
    return [html.unescape(b) for b in parser.blocks]


def _is_url_like(s: str) -> bool:
    return bool(re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:", s)) and not re.match(r"^[A-Za-z]:[\\/]", s)


def _fetch_default(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "DocuForge/1.0 (source reader)"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise ValidationError(f"{url} is larger than {MAX_BYTES // 2**20} MB; save the text as a .txt file")
        return data, resp.headers.get("Content-Type", "")


def _is_claim(sentence: str) -> bool:
    return len(sentence.split()) >= MIN_WORDS and any(ch.isalpha() for ch in sentence)


def _blocks_of(source: str, language: str, fetch):
    """(kind, sha256 hex, [(location, text), ...]) for one source."""
    if _is_url_like(source):
        if not source.startswith(("http://", "https://")):
            raise ValidationError(f"source {source!r} is not allowed: only http or https addresses can be read")
        data, ctype = fetch(source)
        sha = hashlib.sha256(data).hexdigest()
        if "html" in (ctype or "").lower() or data.lstrip()[:1] == b"<":
            charset = "utf-8"
            m = re.search(r"charset=([\w-]+)", ctype or "")
            if m:
                charset = m.group(1)
            blocks = html_blocks(data, charset)
        else:
            blocks = data.decode("utf-8", errors="replace").splitlines()
        return [(f"block {i}", b) for i, b in enumerate(blocks, 1) if b.strip()], sha, source
    path = Path(source)
    if path.suffix.lower() in UNSUPPORTED:
        raise ValidationError(f"{path.name} is a {path.suffix} file: convert it to .txt or .md first "
                              "(PDF and Word files are not read in this build)")
    if path.suffix.lower() not in TEXT_SUFFIXES:
        raise ValidationError(f"{path.name}: unsupported file type; use .txt, .md, or an http(s) address")
    if not path.is_file():
        raise ValidationError(f"source file not found: {path}")
    raw = path.read_bytes()
    text = raw.decode("utf-8", errors="replace")
    lines = [(f"line {i}", ln) for i, ln in enumerate(text.splitlines(), 1) if ln.strip()]
    return lines, hashlib.sha256(raw).hexdigest(), path.name


def claims_from_sources(sources, language: str = "en", fetch=None, require: bool = False) -> list:
    """Claims from the files and URLs in order. Each: id, claim, quote, source, location, sha256, confidence, status."""
    if not sources:
        if require:
            raise ValidationError("SOURCES is empty: give at least one file or web address the facts come from "
                                  "(a real run needs sources; dry run uses the built-in placeholder facts)")
        return []
    fetch = fetch or _fetch_default
    claims = []
    for source in sources:
        blocks, sha, name = _blocks_of(str(source), language, fetch)
        for location, block in blocks:
            for sentence in languages.profile(language).split_sentences(block):
                if not _is_claim(sentence):
                    continue
                claims.append({
                    "id": f"C{len(claims) + 1:03d}", "claim": sentence, "quote": sentence,
                    "source": name, "location": location, "sha256": sha,
                    "confidence": "source", "status": "ok",
                })
    if require and not claims:
        raise ValidationError("no factual sentences were found in SOURCES (each needs at least "
                              f"{MIN_WORDS} words); add sources with more text")
    return claims
