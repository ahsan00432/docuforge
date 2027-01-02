"""Model downloads: resume, retries, checksum, disk check, licence refusal, token never printed.

Everything runs against a local HTTP server that can serve Range requests and can fail on purpose. No model
is downloaded."""
import hashlib
import http.server
import io
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import model_fetch as M  # noqa: E402


class _Handler(http.server.BaseHTTPRequestHandler):
    files = {}          # path -> bytes
    fail_next = {}      # path -> number of 503 responses still to send
    seen_auth = []      # Authorization headers received
    seen_head = []      # paths probed with HEAD (size measurement)

    def log_message(self, *a):
        pass

    def do_HEAD(self):
        path = self.path.split("?")[0]
        self.seen_head.append(path)
        if path not in self.files:
            self.send_response(404)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(self.files[path])))
        self.end_headers()

    def do_GET(self):
        path = self.path.split("?")[0]
        self.seen_auth.append(self.headers.get("Authorization"))
        if self.fail_next.get(path, 0) > 0:
            self.fail_next[path] -= 1
            self.send_response(503)
            self.end_headers()
            return
        if path not in self.files:
            self.send_response(404)
            self.end_headers()
            return
        data = self.files[path]
        rng = self.headers.get("Range")
        if rng and rng.startswith("bytes="):
            start = int(rng[6:].split("-")[0])
            body = data[start:]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
        else:
            body = data
            self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture()
def server():
    _Handler.files = {"/repo/resolve/rev/model.bin": b"x" * 300_000}
    _Handler.fail_next = {}
    _Handler.seen_auth = []
    _Handler.seen_head = []
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def test_download_checks_size_and_checksum(server, tmp_path):
    data = _Handler.files["/repo/resolve/rev/model.bin"]
    r = M.fetch_file(server + "/repo/resolve/rev/model.bin", tmp_path / "model.bin",
                     expected_size=len(data), expected_sha256=_sha(data), sleep=lambda s: None)
    assert (tmp_path / "model.bin").read_bytes() == data
    assert r["bytes"] == len(data) and r["sha256"] == _sha(data) and not r["reused"]


def test_resume_continues_a_partial_file(server, tmp_path):
    data = _Handler.files["/repo/resolve/rev/model.bin"]
    part = tmp_path / "model.bin.part"
    part.write_bytes(data[:100_000])
    r = M.fetch_file(server + "/repo/resolve/rev/model.bin", tmp_path / "model.bin",
                     expected_size=len(data), expected_sha256=_sha(data), sleep=lambda s: None)
    assert r["resumed"] is True
    assert (tmp_path / "model.bin").read_bytes() == data
    assert not part.exists()


def test_transient_errors_are_retried(server, tmp_path):
    data = _Handler.files["/repo/resolve/rev/model.bin"]
    _Handler.fail_next = {"/repo/resolve/rev/model.bin": 2}
    waits = []
    M.fetch_file(server + "/repo/resolve/rev/model.bin", tmp_path / "model.bin", retries=3,
                 sleep=waits.append, expected_size=len(data))
    assert waits == [2, 4]                     # two retries, exponential back-off
    assert (tmp_path / "model.bin").read_bytes() == data


def test_gives_up_after_the_retry_limit(server, tmp_path):
    _Handler.fail_next = {"/repo/resolve/rev/model.bin": 10}
    with pytest.raises(M.FetchError, match="failed after 3 attempts"):
        M.fetch_file(server + "/repo/resolve/rev/model.bin", tmp_path / "model.bin", retries=3,
                     sleep=lambda s: None)
    assert not (tmp_path / "model.bin").exists()


def test_a_wrong_checksum_deletes_the_download(server, tmp_path):
    with pytest.raises(M.FetchError, match="checksum failed"):
        M.fetch_file(server + "/repo/resolve/rev/model.bin", tmp_path / "model.bin",
                     expected_sha256="0" * 64, sleep=lambda s: None)
    assert not (tmp_path / "model.bin").exists()
    assert not (tmp_path / "model.bin.part").exists()


def test_a_wrong_size_is_refused(server, tmp_path):
    with pytest.raises(M.FetchError, match="size check failed"):
        M.fetch_file(server + "/repo/resolve/rev/model.bin", tmp_path / "model.bin",
                     expected_size=5, sleep=lambda s: None)
    assert not (tmp_path / "model.bin.part").exists()


def test_disk_check_refuses_before_downloading(tmp_path, monkeypatch):
    monkeypatch.setattr(M.shutil, "disk_usage", lambda p: type("U", (), {"free": 10})())
    with pytest.raises(M.FetchError, match="not enough disk"):
        M.check_disk(tmp_path / "models", 1000)


def test_token_is_sent_but_never_printed(server, tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_SECRETVALUE123")
    logs = []
    spec = M.ModelSpec(name="t", stage="x", repo="repo", revision="a" * 40, license="mit",
                       files=(M.ModelFile("model.bin"),))
    monkeypatch.setattr(M, "file_url", lambda s, p: server + "/repo/resolve/rev/" + p)
    M.fetch_model(spec, tmp_path, log=logs.append, sleep=lambda s: None)
    assert _Handler.seen_auth[-1] == "Bearer hf_SECRETVALUE123"
    assert all("hf_SECRET" not in line for line in logs)
    assert not any("hf_SECRET" in p.read_text(errors="ignore") for p in tmp_path.rglob("*") if p.is_file())


def test_hunyuan_is_refused_in_excluded_regions(tmp_path):
    spec = M.spec_by_name("hunyuan_i2v")
    for loc in ("EU", "uk", "KR"):
        with pytest.raises(M.FetchError, match="excludes the EU, UK and South Korea"):
            M.fetch_model(spec, tmp_path, allowed_location=loc)
    assert not (tmp_path / "hunyuan_i2v").exists()


def test_manifest_is_pinned_and_licensed():
    assert M.check_manifest_shape() == []
    names = [s.name for s in M.MANIFEST]
    assert names == ["kokoro", "whisper", "flux2_klein", "hunyuan_i2v", "qwen_llm", "realesrgan_x4"]   # qwen_llm: item 10


def test_manifest_matches_the_verified_ids():
    """Repos and commit SHAs checked on the Hugging Face API (see the report)."""
    want = {
        "kokoro": ("hexgrad/Kokoro-82M", "f3ff3571791e39611d31c381e3a41a3af07b4987"),
        "whisper": ("deepdml/faster-whisper-large-v3-turbo-ct2", "4df90f75321148c3a29a9e2351b7ddf8f5b115a8"),
        "flux2_klein": ("black-forest-labs/FLUX.2-klein-4B", "e7b7dc27f91deacad38e78976d1f2b499d76a294"),
        "hunyuan_i2v": ("tencent/HunyuanVideo-1.5", "9b49404b3f5df2a8f0b31df27a0c7ab872e7b038"),
        "realesrgan_x4": ("ai-forever/Real-ESRGAN", "8110204ebf8d25c031b66c26c2d1098aa831157e"),
        "qwen_llm": ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28"),
    }
    for name, (repo, rev) in want.items():
        s = M.spec_by_name(name)
        assert (s.repo, s.revision) == (repo, rev), name


def test_no_model_is_used_without_a_file_list():
    for s in M.MANIFEST:
        assert s.files, s.name
        assert all(not f.path.startswith("/") and ".." not in f.path for f in s.files), s.name


# ---------- cross-session model resume ----------
def _spec(*paths):
    return M.ModelSpec(name="t", stage="x", repo="repo", revision="a" * 40, license="mit",
                       files=tuple(M.ModelFile(p) for p in paths))


def test_checksum_sidecar_detects_a_corrupt_file_and_redownloads_only_it(server, tmp_path, monkeypatch):
    data = _Handler.files["/repo/resolve/rev/model.bin"]
    models = tmp_path / "models"
    dest = models / "t" / "model.bin"
    dest.parent.mkdir(parents=True)
    dest.write_bytes(data)
    checksums = M.load_checksums(models)
    checksums["t/model.bin"] = {"size": len(data), "sha256": _sha(data)}
    M.save_checksums(models, checksums)

    dest.write_bytes(b"CORRUPT")                  # damaged between sessions
    monkeypatch.setattr(M, "file_url", lambda s, p: server + "/repo/resolve/rev/" + p)
    rep = M.fetch_model(_spec("model.bin"), models, sleep=lambda s: None)
    assert dest.read_bytes() == data
    assert rep["files"][0]["status"] == "redownloaded"
    assert M.load_checksums(models)["t/model.bin"]["sha256"] == _sha(data)
    assert not list(models.rglob("*.tmp"))


def test_resume_models_resumes_partial_and_skips_valid_files(server, tmp_path, monkeypatch):
    data = _Handler.files["/repo/resolve/rev/model.bin"]
    models = tmp_path / "models"
    good = models / "t" / "model.bin"
    good.parent.mkdir(parents=True)
    good.write_bytes(data)
    M.save_checksums(models, {"t/model.bin": {"size": len(data), "sha256": _sha(data)}})
    partial = models / "u" / "model.bin.part"
    partial.parent.mkdir(parents=True)
    partial.write_bytes(data[:100_000])

    spec_t = M.ModelSpec(name="t", stage="x", repo="repo", revision="a" * 40, license="mit",
                         files=(M.ModelFile("model.bin"),))
    spec_u = M.ModelSpec(name="u", stage="x", repo="repo", revision="a" * 40, license="mit",
                         files=(M.ModelFile("model.bin"),))
    spec_v = M.ModelSpec(name="v", stage="x", repo="repo", revision="a" * 40, license="mit",
                         files=(M.ModelFile("model.bin"),))
    monkeypatch.setattr(M, "file_url", lambda s, p: server + "/repo/resolve/rev/" + p)
    summary = M.resume_models([spec_t, spec_u, spec_v], models, sleep=lambda s: None)
    assert good.read_bytes() == data
    assert (models / "u" / "model.bin").read_bytes() == data and not partial.exists()
    assert not (models / "v" / "model.bin").exists(), "an unstarted model is not downloaded at startup"
    assert "t/model.bin" in summary["reused"] and "u/model.bin" in summary["resumed"]


# ---------- Phase 1, item 2: the disk check counts only the selected files ----------
def _usage(free):
    return type("U", (), {"free": free, "total": free, "used": 0})()


def _spec_files(files, total):
    return M.ModelSpec(name="t", stage="x", repo="repo", revision="a" * 40, license="mit",
                       files=tuple(files), repo_total_bytes=total)


def test_disk_check_counts_only_the_selected_files(server, tmp_path, monkeypatch):
    """The repo total is 1 PB, but only one 300 kB file is selected: the run must not refuse for the repo."""
    data = _Handler.files["/repo/resolve/rev/model.bin"]
    monkeypatch.setattr(M.shutil, "disk_usage", lambda p: _usage(free=5_000_000))
    monkeypatch.setattr(M, "file_url", lambda s, p: server + "/repo/resolve/rev/" + p)
    spec = _spec_files([M.ModelFile("model.bin", size_bytes=len(data), sha256=_sha(data))], total=10 ** 15)
    rep = M.fetch_model(spec, tmp_path / "models", sleep=lambda s: None)
    assert rep["files"][0]["status"] == "downloaded"


def test_disk_check_refuses_before_any_download_when_selected_files_do_not_fit(server, tmp_path, monkeypatch):
    data = _Handler.files["/repo/resolve/rev/model.bin"]
    monkeypatch.setattr(M.shutil, "disk_usage", lambda p: _usage(free=10_000))
    monkeypatch.setattr(M, "file_url", lambda s, p: server + "/repo/resolve/rev/" + p)
    spec = _spec_files([M.ModelFile("model.bin", size_bytes=len(data))], total=10 ** 15)
    with pytest.raises(M.FetchError, match="not enough disk"):
        M.fetch_model(spec, tmp_path / "models", sleep=lambda s: None)
    assert _Handler.seen_auth == []                    # nothing was downloaded


def test_unknown_sizes_are_measured_for_selected_files_only(server, tmp_path, monkeypatch):
    """A file with no size in the manifest is measured with HEAD; the other files of the repo are not probed."""
    monkeypatch.setattr(M.shutil, "disk_usage", lambda p: _usage(free=10_000))
    monkeypatch.setattr(M, "file_url", lambda s, p: server + "/repo/resolve/rev/" + p)
    spec = _spec_files([M.ModelFile("model.bin")], total=10 ** 15)
    with pytest.raises(M.FetchError, match="not enough disk"):
        M.fetch_model(spec, tmp_path / "models", sleep=lambda s: None)
    assert _Handler.seen_head == ["/repo/resolve/rev/model.bin"]
    assert _Handler.seen_auth == []


def test_reused_files_need_no_disk_space(server, tmp_path, monkeypatch):
    data = _Handler.files["/repo/resolve/rev/model.bin"]
    models = tmp_path / "models"
    dest = models / "t" / "model.bin"
    dest.parent.mkdir(parents=True)
    dest.write_bytes(data)
    checksums = M.load_checksums(models)
    checksums["t/model.bin"] = {"size": len(data), "sha256": _sha(data)}
    M.save_checksums(models, checksums)
    monkeypatch.setattr(M.shutil, "disk_usage", lambda p: _usage(free=0))
    monkeypatch.setattr(M, "file_url", lambda s, p: server + "/repo/resolve/rev/" + p)
    rep = M.fetch_model(_spec_files([M.ModelFile("model.bin")], total=10 ** 15), models, sleep=lambda s: None)
    assert rep["files"][0]["status"] == "reused"


def test_unknown_size_file_is_not_charged_the_whole_repo_size(server, tmp_path, monkeypatch):
    """Bug: a file with no manifest size was charged the repo total (1 PB here) and refused on a 5 MB disk."""
    monkeypatch.setattr(M.shutil, "disk_usage", lambda p: _usage(free=5_000_000))
    monkeypatch.setattr(M, "file_url", lambda s, p: server + "/repo/resolve/rev/" + p)
    rep = M.fetch_model(_spec_files([M.ModelFile("model.bin")], total=10 ** 15), tmp_path / "models",
                        sleep=lambda s: None)
    assert rep["files"][0]["status"] == "downloaded"


# ---------- Phase 1, item 3: HF_TOKEN is not forwarded on a redirect ----------
def test_hf_token_is_not_sent_to_the_host_a_redirect_points_to(tmp_path, monkeypatch):
    seen = {"first": [], "second": []}
    body = b"model-bytes"

    class Target(http.server.BaseHTTPRequestHandler):      # the CDN-like host the redirect points to
        def log_message(self, *a):
            pass

        def do_GET(self):
            seen["second"].append(self.headers.get("Authorization"))
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    class Origin(http.server.BaseHTTPRequestHandler):      # the Hugging Face-like host: answers with a redirect
        def log_message(self, *a):
            pass

        def do_GET(self):
            seen["first"].append(self.headers.get("Authorization"))
            self.send_response(302)
            self.send_header("Location", f"http://localhost:{target_port}/cdn/model.bin")
            self.send_header("Content-Length", "0")
            self.end_headers()

    target_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Target)
    target_port = target_srv.server_address[1]
    origin_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Origin)
    for srv in (target_srv, origin_srv):
        threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        monkeypatch.setenv("HF_TOKEN", "hf_TESTONLYTOKEN123")
        dest = tmp_path / "model.bin"
        M.fetch_file(f"http://127.0.0.1:{origin_srv.server_address[1]}/repo/resolve/rev/model.bin", dest,
                     sleep=lambda s: None)
        assert dest.read_bytes() == body
        assert seen["first"] == ["Bearer hf_TESTONLYTOKEN123"]   # the token did go to the origin...
        assert seen["second"] == [None]                           # ...and was not sent after the redirect
    finally:
        target_srv.shutdown()
        origin_srv.shutdown()


# Item 5 (request 3): real runs download to /kaggle/temp/models, never under /kaggle/working (20 GB limit);
# disk is checked for the whole run before the first download.

def test_a_real_run_never_puts_models_under_kaggle_working(monkeypatch):
    monkeypatch.setenv("DOCUFORGE_MODELS", "/kaggle/working/models")
    with pytest.raises(M.FetchError, match="kaggle/working"):
        M.default_models_dir()


def test_a_models_dir_inside_the_output_folder_is_refused(tmp_path):
    out = tmp_path / "working"
    with pytest.raises(M.FetchError, match="output"):
        M.safe_models_dir(out / "models", output_dir=out)
    assert M.safe_models_dir(tmp_path / "temp" / "models", output_dir=out) == tmp_path / "temp" / "models"


def test_the_kaggle_default_is_the_temp_folder(monkeypatch):
    monkeypatch.delenv("DOCUFORGE_MODELS", raising=False)
    monkeypatch.setattr(M.Path, "exists", lambda self: str(self) == "/kaggle/temp")
    assert str(M.default_models_dir()) == "/kaggle/temp/models"


def test_the_disk_preflight_counts_every_model_before_any_download(tmp_path, monkeypatch):
    specs = [M.ModelSpec(name="a", stage="x", repo="r", revision="a" * 40, license="mit", files=(),
                         repo_total_bytes=6 * 2**30),
             M.ModelSpec(name="b", stage="x", repo="r", revision="b" * 40, license="mit", files=(),
                         repo_total_bytes=4 * 2**30)]
    seen = {}
    monkeypatch.setattr(M, "check_disk", lambda target, need, margin=1.10: seen.update(need=need, target=target))
    M.preflight_disk(tmp_path / "models", specs)
    assert seen["need"] == 10 * 2**30 and seen["target"] == tmp_path / "models"
