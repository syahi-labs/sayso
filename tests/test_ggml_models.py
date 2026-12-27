"""Model management for the whisper.cpp backend: the registry, the folder, and the download.

No network: `ensure_model` is handed a fake opener that serves made-up bytes, and the registry is
patched to a tiny model whose size and SHA256 match them. Only the test about certificates starts a
server of its own, on this Mac."""
import dataclasses
import errno
import hashlib
import http.server
import io
import os
import shutil
import ssl
import subprocess
import threading
import urllib.request

import certifi
import pytest

from sayso.stt import models
from sayso.stt.models import (MODEL_NAMES, ModelDownloadError, Progress, default_models_dir,
                              ensure_model, get_model, model_path, model_present, model_verified,
                              models_dir, sidecar_path, verify_model)

PAYLOAD = bytes(range(256)) * 40          # 10 240 bytes
GOOD_SHA = hashlib.sha256(PAYLOAD).hexdigest()


class FakeResponse(io.BytesIO):
    def __init__(self, data, status=200, headers=None):
        super().__init__(data)
        self.status = status
        self.headers = headers or {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeNet:
    """A server for PAYLOAD that records the requests, honours Range unless told not to."""

    def __init__(self, payload=PAYLOAD, honour_range=True, fail=None, stop_at=None):
        self.payload, self.honour_range, self.fail, self.stop_at = payload, honour_range, fail, stop_at
        self.requests = []

    def __call__(self, request, timeout=None):
        self.requests.append((request.full_url, dict(request.header_items())))
        if self.fail:
            raise self.fail
        rng = request.get_header("Range")
        data = self.payload
        if self.stop_at is not None:
            data = data[:self.stop_at]
        if rng and self.honour_range:
            start = int(rng.split("=")[1].rstrip("-"))
            total = len(self.payload)
            return FakeResponse(data[start:], 206,
                                {"Content-Range": f"bytes {start}-{total - 1}/{total}"})
        return FakeResponse(data, 200)


@pytest.fixture(autouse=True)
def tiny_model(monkeypatch):
    monkeypatch.setattr(models, "MODELS", {
        "tiny-test": models.GgmlModel("tiny-test", len(PAYLOAD), GOOD_SHA, "test",
                                      "https://models.example.com/ggml-tiny-test.bin"),
        **models.MODELS})
    monkeypatch.setattr(models, "CHUNK_BYTES", 1000)


def roomy(_):
    return 10 ** 12


# ---- the registry -------------------------------------------------------------------------

def test_the_three_offered_models_and_the_default():
    assert MODEL_NAMES[0] == "large-v3-turbo-q5_0" == models.DEFAULT_MODEL
    assert {"large-v3-turbo-q5_0", "large-v3-turbo", "medium-q5_0"} <= set(MODEL_NAMES)


def test_every_model_has_a_64_digit_hash_and_a_size():
    for name in ("large-v3-turbo-q5_0", "large-v3-turbo", "medium-q5_0"):
        m = get_model(name)
        assert len(m.sha256) == 64 and set(m.sha256) <= set("0123456789abcdef")
        assert m.size > 100_000_000
        assert m.filename == f"ggml-{name}.bin"


def test_the_default_model_comes_from_our_own_host_not_from_hugging_face():
    url = get_model(models.DEFAULT_MODEL).url
    assert url == "https://models.syahi.sh/ggml-large-v3-turbo-q5_0.bin"
    assert "huggingface" not in url and "hf.co" not in url


@pytest.mark.parametrize("name", ["large-v3-turbo", "medium-q5_0"])
def test_an_optional_model_comes_from_the_official_repository_at_a_pinned_commit(name):
    assert get_model(name).url == ("https://huggingface.co/ggerganov/whisper.cpp/resolve/"
                                   f"5359861c739e955e79d9a303bcbc70fb988958b1/ggml-{name}.bin")


def test_the_pinned_default_file_is_still_the_official_one():
    m = get_model(models.DEFAULT_MODEL)
    assert (m.size, m.sha256) == (
        574_041_195, "394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2")


def test_both_models_on_our_host_take_its_name_from_one_place():
    from sayso.refine import smart_model

    assert smart_model.HOST is models.HOST
    assert smart_model.url().startswith(models.HOST + "/")
    assert get_model(models.DEFAULT_MODEL).url.startswith(models.HOST + "/")


@pytest.mark.parametrize("status", [404, 503])
def test_a_failed_download_from_our_host_is_not_tried_anywhere_else(tmp_path, status):
    import urllib.error

    net = FakeNet(fail=urllib.error.HTTPError("https://x", status, "no", {}, None))
    with pytest.raises(ModelDownloadError, match=f"HTTPError {status}"):
        ensure_model(models.DEFAULT_MODEL, tmp_path, opener=net, free_bytes=roomy)
    assert [url for url, _headers in net.requests] == [get_model(models.DEFAULT_MODEL).url]


def test_unknown_model_names_the_choices():
    with pytest.raises(ValueError, match="large-v3-turbo-q5_0"):
        get_model("huge")


# ---- where models live --------------------------------------------------------------------

def test_default_folder_on_a_mac(monkeypatch):
    monkeypatch.setattr(models.sys, "platform", "darwin")
    assert default_models_dir().parts[-4:] == ("Library", "Application Support", "Sayso", "models")


def test_default_folder_off_a_mac_is_the_xdg_data_folder(monkeypatch, tmp_path):
    monkeypatch.setattr(models.sys, "platform", "linux")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    assert default_models_dir() == tmp_path / "xdg" / "sayso" / "models"


def test_the_setting_beats_the_environment_beats_the_default(monkeypatch, tmp_path):
    monkeypatch.setenv(models.MODELS_DIR_ENV, str(tmp_path / "env"))
    assert models_dir("") == tmp_path / "env"
    assert models_dir(str(tmp_path / "cfg")) == tmp_path / "cfg"
    monkeypatch.delenv(models.MODELS_DIR_ENV)
    assert models_dir("") == default_models_dir()


# ---- presence -----------------------------------------------------------------------------

def test_present_only_at_the_full_size(tmp_path):
    path = model_path("tiny-test", tmp_path)
    assert not model_present("tiny-test", tmp_path)
    path.write_bytes(PAYLOAD[:100])
    assert not model_present("tiny-test", tmp_path)
    path.write_bytes(PAYLOAD)
    assert model_present("tiny-test", tmp_path)


def test_verify_model_hashes_the_file_in_place(tmp_path):
    path = model_path("tiny-test", tmp_path)
    assert verify_model("tiny-test", tmp_path) is False       # nothing there
    path.write_bytes(PAYLOAD)
    seen = []
    assert verify_model("tiny-test", tmp_path, seen.append) is True
    assert seen and all(p.phase == "verify" for p in seen) and seen[-1].done == len(PAYLOAD)
    path.write_bytes(PAYLOAD[:-1] + b"X")
    assert verify_model("tiny-test", tmp_path) is False


# ---- the download -------------------------------------------------------------------------

def test_a_model_already_on_disk_is_never_fetched(tmp_path):
    model_path("tiny-test", tmp_path).write_bytes(PAYLOAD)
    net = FakeNet()
    assert ensure_model("tiny-test", tmp_path, opener=net, free_bytes=roomy) == \
        model_path("tiny-test", tmp_path)
    assert net.requests == []


def test_download_verifies_then_takes_the_real_name(tmp_path):
    net = FakeNet()
    events: list[Progress] = []
    path = ensure_model("tiny-test", tmp_path, events.append, opener=net, free_bytes=roomy)
    assert path.read_bytes() == PAYLOAD
    assert not path.with_name(path.name + ".part").exists()
    assert net.requests[0][0] == get_model("tiny-test").url
    phases = [e.phase for e in events]
    assert phases[0] == "download" and phases[-1] == "done" and "verify" in phases
    downloads = [e.done for e in events if e.phase == "download"]
    assert downloads == sorted(downloads) and downloads[-1] == len(PAYLOAD)
    assert events[-1].fraction == 1.0
    assert all(e.model == "tiny-test" and e.total == len(PAYLOAD) for e in events)


def test_a_bad_hash_deletes_the_file_and_raises(tmp_path):
    net = FakeNet(payload=PAYLOAD[:-1] + b"X")
    with pytest.raises(ModelDownloadError, match="SHA256"):
        ensure_model("tiny-test", tmp_path, opener=net, free_bytes=roomy)
    assert [f.name for f in tmp_path.iterdir() if f.suffix != ".lock"] == []


def test_a_cut_connection_keeps_the_part_and_the_next_run_resumes_it(tmp_path):
    with pytest.raises(ModelDownloadError, match="resume"):
        ensure_model("tiny-test", tmp_path, opener=FakeNet(stop_at=4000), free_bytes=roomy)
    part = model_path("tiny-test", tmp_path).with_name("ggml-tiny-test.bin.part")
    assert part.stat().st_size == 4000
    net = FakeNet()
    path = ensure_model("tiny-test", tmp_path, opener=net, free_bytes=roomy)
    assert net.requests[0][1]["Range"] == "bytes=4000-"
    assert path.read_bytes() == PAYLOAD


def test_a_server_that_ignores_range_restarts_the_file(tmp_path):
    part = model_path("tiny-test", tmp_path).with_name("ggml-tiny-test.bin.part")
    part.write_bytes(b"junk-from-before")
    path = ensure_model("tiny-test", tmp_path, opener=FakeNet(honour_range=False),
                        free_bytes=roomy)
    assert path.read_bytes() == PAYLOAD


def test_a_complete_part_is_verified_without_asking_the_server(tmp_path):
    model_path("tiny-test", tmp_path).with_name("ggml-tiny-test.bin.part").write_bytes(PAYLOAD)
    net = FakeNet()
    path = ensure_model("tiny-test", tmp_path, opener=net, free_bytes=roomy)
    assert net.requests == [] and path.read_bytes() == PAYLOAD


def test_a_network_error_is_one_clean_line_with_no_url(tmp_path):
    net = FakeNet(fail=OSError("https://secret.example/path?token=abc refused"))
    with pytest.raises(ModelDownloadError) as err:
        ensure_model("tiny-test", tmp_path, opener=net, free_bytes=roomy)
    assert "OSError" in str(err.value) and "token" not in str(err.value)
    assert "secret" not in str(err.value) and err.value.__cause__ is None


@pytest.fixture()
def server_nobody_vouches_for(tmp_path):
    """A real https server on this Mac with a certificate made a moment ago: (address, certificate)."""
    if not shutil.which("openssl"):
        pytest.skip("no openssl to make a certificate with")
    key, certificate = tmp_path / "key.pem", tmp_path / "certificate.pem"
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "2",
                    "-subj", "/CN=localhost", "-addext", "subjectAltName=DNS:localhost",
                    "-keyout", str(key), "-out", str(certificate)], check=True, capture_output=True)

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):   # noqa: N802 - the name http.server asks for
            self.send_response(200)
            self.send_header("Content-Length", str(len(PAYLOAD)))
            self.end_headers()
            self.wfile.write(PAYLOAD)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(certificate, key)
    server.socket = context.wrap_socket(server.socket, server_side=True)
    server.handle_error = lambda request, address: None   # a client that hangs up is the point
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"https://localhost:{server.server_address[1]}/ggml-tiny-test.bin", certificate
    server.shutdown()
    server.server_close()


def test_a_server_whose_certificate_cannot_be_verified_is_refused_in_words(
        server_nobody_vouches_for, tmp_path, monkeypatch):
    address, certificate = server_nobody_vouches_for
    monkeypatch.setitem(models.MODELS, "tiny-test",
                        dataclasses.replace(models.MODELS["tiny-test"], url=address))
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    monkeypatch.setenv("SSL_CERT_FILE", certifi.where())
    with pytest.raises(ModelDownloadError) as err:
        ensure_model("tiny-test", tmp_path / "models", free_bytes=roomy)
    assert "the certificate of the server could not be verified" in str(err.value)
    assert not list((tmp_path / "models").glob("*.part"))
    # The same server, once the person vouches for it.
    monkeypatch.setenv("SSL_CERT_FILE", str(certificate))
    assert ensure_model("tiny-test", tmp_path / "models", free_bytes=roomy).read_bytes() == PAYLOAD


def test_not_enough_disk_is_refused_before_any_request(tmp_path):
    net = FakeNet()
    with pytest.raises(ModelDownloadError, match="disk space"):
        ensure_model("tiny-test", tmp_path, opener=net, free_bytes=lambda p: 10)
    assert net.requests == []


def test_the_request_names_no_user_data(tmp_path):
    net = FakeNet()
    ensure_model("tiny-test", tmp_path, opener=net, free_bytes=roomy)
    url, headers = net.requests[0]
    assert "?" not in url and set(headers) <= {"User-agent", "Range"}


# ---- trust: a file is hashed once, then remembered --------------------------------------------

def test_a_file_the_user_copied_in_is_hashed_once_then_remembered(tmp_path, monkeypatch):
    model_path("tiny-test", tmp_path).write_bytes(PAYLOAD)
    assert not model_verified("tiny-test", tmp_path)          # present is not verified
    ensure_model("tiny-test", tmp_path, opener=FakeNet(), free_bytes=roomy)
    assert model_verified("tiny-test", tmp_path) and sidecar_path("tiny-test", tmp_path).is_file()
    monkeypatch.setattr(models, "_sha256", lambda *a, **k: pytest.fail("hashed again"))
    net = FakeNet()
    ensure_model("tiny-test", tmp_path, opener=net, free_bytes=roomy)
    assert net.requests == []


def test_a_copied_in_file_with_the_wrong_hash_is_deleted(tmp_path):
    path = model_path("tiny-test", tmp_path)
    path.write_bytes(PAYLOAD[:-1] + b"X")
    with pytest.raises(ModelDownloadError, match="failed its SHA256 check and was deleted"):
        ensure_model("tiny-test", tmp_path, opener=FakeNet(), free_bytes=roomy)
    assert not path.exists()


def test_a_changed_file_is_no_longer_verified(tmp_path):
    ensure_model("tiny-test", tmp_path, opener=FakeNet(), free_bytes=roomy)
    path = model_path("tiny-test", tmp_path)
    assert model_verified("tiny-test", tmp_path)
    path.write_bytes(PAYLOAD)                                   # same size, new mtime
    os.utime(path, ns=(1, 1))
    assert not model_verified("tiny-test", tmp_path)
    side = sidecar_path("tiny-test", tmp_path)
    side.write_text("not json")
    assert not model_verified("tiny-test", tmp_path)


def test_a_download_leaves_the_verified_note(tmp_path):
    ensure_model("tiny-test", tmp_path, opener=FakeNet(), free_bytes=roomy)
    assert model_verified("tiny-test", tmp_path)


def test_the_part_is_flushed_to_disk_before_it_gets_its_name(tmp_path, monkeypatch):
    order = []
    real_fsync, real_replace = os.fsync, os.replace
    monkeypatch.setattr(os, "fsync", lambda fd: (order.append("fsync"), real_fsync(fd))[1])
    monkeypatch.setattr(os, "replace", lambda a, b: (order.append("replace"), real_replace(a, b))[1])
    ensure_model("tiny-test", tmp_path, opener=FakeNet(), free_bytes=roomy)
    assert order.index("fsync") < order.index("replace")


# ---- too big is corrupt ------------------------------------------------------------------------

def test_a_download_that_comes_out_larger_is_deleted_and_says_so(tmp_path):
    with pytest.raises(ModelDownloadError, match="larger than expected"):
        ensure_model("tiny-test", tmp_path, opener=FakeNet(payload=PAYLOAD + b"extra"),
                     free_bytes=roomy)
    assert [f.name for f in tmp_path.iterdir() if f.suffix != ".lock"] == []


def test_an_oversized_leftover_part_is_thrown_away_and_the_file_fetched_again(tmp_path):
    model_path("tiny-test", tmp_path).with_name("ggml-tiny-test.bin.part").write_bytes(PAYLOAD * 2)
    net = FakeNet()
    assert ensure_model("tiny-test", tmp_path, opener=net, free_bytes=roomy).read_bytes() == PAYLOAD
    assert "Range" not in net.requests[0][1]


def test_an_oversized_final_file_is_deleted_and_the_file_fetched_again(tmp_path):
    model_path("tiny-test", tmp_path).write_bytes(PAYLOAD + b"more")
    assert ensure_model("tiny-test", tmp_path, opener=FakeNet(), free_bytes=roomy
                        ).read_bytes() == PAYLOAD


# ---- https only ---------------------------------------------------------------------------------

def _redirect(new_url):
    handler = models._HttpsOnlyRedirect()
    req = urllib.request.Request("https://huggingface.co/x")
    return handler.redirect_request(req, io.BytesIO(), 302, "Found", {}, new_url)


def test_a_redirect_to_http_is_refused():
    with pytest.raises(ModelDownloadError, match="not https"):
        _redirect("http://cdn.example/file")
    with pytest.raises(ModelDownloadError, match="not https"):
        _redirect("ftp://cdn.example/file")


def test_a_redirect_to_https_is_followed():
    assert _redirect("https://cdn-lfs.huggingface.co/file").full_url == \
        "https://cdn-lfs.huggingface.co/file"


@pytest.mark.parametrize("new", ["https://huggingface.co/file", "https://cdn.example/file",
                                 "https://models.syahi.sh.example.com/file",
                                 "http://models.syahi.sh/file"])
def test_a_file_on_our_host_is_never_redirected_to_another(new):
    handler = models._HttpsOnlyRedirect()
    req = urllib.request.Request(f"{models.HOST}/ggml-large-v3-turbo-q5_0.bin")
    with pytest.raises(ModelDownloadError, match="refused"):
        handler.redirect_request(req, io.BytesIO(), 302, "Found", {}, new)


def test_a_redirect_that_stays_on_our_host_is_followed():
    handler = models._HttpsOnlyRedirect()
    req = urllib.request.Request(f"{models.HOST}/a.bin")
    new = f"{models.HOST}/b.bin"
    assert handler.redirect_request(req, io.BytesIO(), 302, "Found", {}, new).full_url == new


def test_a_full_disk_while_writing_is_said_as_that(tmp_path, monkeypatch):
    class Full(FakeResponse):
        def read(self, *args):
            raise OSError(errno.ENOSPC, "No space left on device")

    with pytest.raises(ModelDownloadError, match="no space left"):
        ensure_model("tiny-test", tmp_path, opener=lambda *a, **k: Full(b""), free_bytes=roomy)


def test_the_default_opener_uses_the_https_only_redirect_handler(monkeypatch):
    seen = {}

    class Opener:
        def open(self, request, timeout=None):
            seen["timeout"] = timeout
            return "response"

    def build_opener(*handlers):
        seen["handlers"] = handlers
        return Opener()

    monkeypatch.setattr(urllib.request, "build_opener", build_opener)
    assert models._https_urlopen(urllib.request.Request("https://x"), timeout=3) == "response"
    assert seen["handlers"] == (models._HttpsOnlyRedirect,) and seen["timeout"] == 3


def test_a_model_url_that_is_not_https_is_never_opened(tmp_path, monkeypatch):
    monkeypatch.setitem(models.MODELS, "tiny-test", dataclasses.replace(
        get_model("tiny-test"), url="http://models.example.com/ggml-tiny-test.bin"))
    net = FakeNet()
    with pytest.raises(ModelDownloadError, match="not https"):
        ensure_model("tiny-test", tmp_path, opener=net, free_bytes=roomy)
    assert net.requests == []


# ---- two processes -----------------------------------------------------------------------------

def test_the_download_runs_under_an_exclusive_lock_on_a_lock_file(tmp_path):
    import fcntl

    seen = {}

    class LockCheckingNet(FakeNet):
        def __call__(self, request, timeout=None):
            lock = model_path("tiny-test", tmp_path).with_name("ggml-tiny-test.bin.lock")
            with open(lock, "a+b") as other:
                try:
                    fcntl.flock(other.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    seen["held"] = False
                except OSError:
                    seen["held"] = True
            return super().__call__(request, timeout)

    ensure_model("tiny-test", tmp_path, opener=LockCheckingNet(), free_bytes=roomy)
    assert seen["held"] is True


def test_a_second_caller_waits_then_finds_the_file_done_and_downloads_nothing(tmp_path):
    first_in, release = threading.Event(), threading.Event()

    class SlowNet(FakeNet):
        def __call__(self, request, timeout=None):
            first_in.set()
            assert release.wait(5)
            return super().__call__(request, timeout)

    slow, quick, out = SlowNet(), FakeNet(), {}
    t1 = threading.Thread(target=lambda: ensure_model("tiny-test", tmp_path, opener=slow,
                                                      free_bytes=roomy))
    t2 = threading.Thread(target=lambda: out.update(
        path=ensure_model("tiny-test", tmp_path, opener=quick, free_bytes=roomy)))
    t1.start()
    assert first_in.wait(5)
    t2.start()
    t2.join(0.3)
    assert t2.is_alive()                      # blocked on the lock, not downloading in parallel
    release.set()
    t1.join(5)
    t2.join(5)
    assert quick.requests == [] and out["path"].read_bytes() == PAYLOAD


# ---- the shared download loop (fetch_part) ---------------------------------------------------

class Served:
    """A fake server that answers every request with the given replies in turn."""

    def __init__(self, *replies):
        self.replies, self.requests, self.served = list(replies), [], []

    def __call__(self, request, timeout=None):
        self.requests.append(dict(request.header_items()))
        reply = self.replies.pop(0)
        self.served.append(reply)
        return reply


def test_a_resume_with_the_right_content_range_is_one_request(tmp_path):
    part = model_path("tiny-test", tmp_path).with_name("ggml-tiny-test.bin.part")
    part.write_bytes(PAYLOAD[:3000])
    net = FakeNet()
    ensure_model("tiny-test", tmp_path, opener=net, free_bytes=lambda p: 10 ** 12)
    assert len(net.requests) == 1 and net.requests[0][1]["Range"] == "bytes=3000-"
    assert model_path("tiny-test", tmp_path).read_bytes() == PAYLOAD


def test_a_206_that_starts_elsewhere_asks_again_for_the_whole_file(tmp_path):
    part = model_path("tiny-test", tmp_path).with_name("ggml-tiny-test.bin.part")
    part.write_bytes(PAYLOAD[:3000])
    size = len(PAYLOAD)
    elsewhere = {"Content-Range": f"bytes 1000-{size - 1}/{size}"}
    net = Served(FakeResponse(PAYLOAD[1000:], 206, elsewhere),
                 FakeResponse(PAYLOAD, 200, {"Content-Length": str(size)}))
    ensure_model("tiny-test", tmp_path, opener=net, free_bytes=lambda p: 10 ** 12)
    assert net.requests[0]["Range"] == "bytes=3000-" and "Range" not in net.requests[1]
    assert model_path("tiny-test", tmp_path).read_bytes() == PAYLOAD


def test_a_206_with_no_content_range_is_not_trusted(tmp_path):
    part = model_path("tiny-test", tmp_path).with_name("ggml-tiny-test.bin.part")
    part.write_bytes(PAYLOAD[:3000])
    net = Served(FakeResponse(PAYLOAD[3000:], 206), FakeResponse(PAYLOAD, 200))
    ensure_model("tiny-test", tmp_path, opener=net, free_bytes=lambda p: 10 ** 12)
    assert len(net.requests) == 2
    assert model_path("tiny-test", tmp_path).read_bytes() == PAYLOAD


def test_a_content_length_that_is_not_the_model_size_writes_nothing(tmp_path):
    net = Served(FakeResponse(PAYLOAD, 200, {"Content-Length": str(len(PAYLOAD) + 1)}))
    with pytest.raises(ModelDownloadError, match="wrong size.*nothing new was written"):
        ensure_model("tiny-test", tmp_path, opener=net, free_bytes=lambda p: 10 ** 12)
    assert not model_path("tiny-test", tmp_path).with_name("ggml-tiny-test.bin.part").exists()


def test_a_wrong_content_length_on_a_resume_keeps_the_good_part(tmp_path):
    part = model_path("tiny-test", tmp_path).with_name("ggml-tiny-test.bin.part")
    part.write_bytes(PAYLOAD[:3000])
    size = len(PAYLOAD)
    reply = FakeResponse(PAYLOAD[3000:], 206, {"Content-Range": f"bytes 3000-{size - 1}/{size}",
                                               "Content-Length": str(size)})
    with pytest.raises(ModelDownloadError, match="nothing new was written"):
        ensure_model("tiny-test", tmp_path, opener=Served(reply), free_bytes=lambda p: 10 ** 12)
    assert part.read_bytes() == PAYLOAD[:3000]          # the earlier bytes are kept, untouched


def test_a_server_that_sends_too_much_is_cut_off_at_the_size_and_deleted(tmp_path):
    reply = FakeResponse(PAYLOAD * 3, 200)          # no Content-Length to warn us
    with pytest.raises(ModelDownloadError, match="larger than expected"):
        ensure_model("tiny-test", tmp_path, opener=Served(reply), free_bytes=lambda p: 10 ** 12)
    assert reply.tell() <= len(PAYLOAD) + models.CHUNK_BYTES   # stopped reading at the size
    assert not model_path("tiny-test", tmp_path).with_name("ggml-tiny-test.bin.part").exists()
    assert not model_path("tiny-test", tmp_path).exists()


def test_an_http_error_keeps_its_status(tmp_path):
    import urllib.error

    err = urllib.error.HTTPError("https://x", 404, "Not Found", {}, None)
    with pytest.raises(ModelDownloadError, match="HTTPError 404") as info:
        ensure_model("tiny-test", tmp_path, opener=FakeNet(fail=err), free_bytes=lambda p: 10 ** 12)
    assert info.value.status == 404
    assert "run again" not in str(info.value)     # running again cannot fix a 404


def test_a_dropped_connection_or_a_5xx_keeps_the_run_again_hint(tmp_path):
    import urllib.error

    for err in (urllib.error.URLError("down"),
                urllib.error.HTTPError("https://x", 503, "Unavailable", {}, None)):
        with pytest.raises(ModelDownloadError, match="run again to resume") as info:
            ensure_model("tiny-test", tmp_path, opener=FakeNet(fail=err),
                         free_bytes=lambda p: 10 ** 12)
    assert info.value.status == 503 and "HTTPError 503" in str(info.value)
