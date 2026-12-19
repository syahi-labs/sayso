"""The Smart model file: the pinned source and its download. No network: a fake opener serves made-up
bytes and the pins are patched to match them."""
import hashlib
import io
import json
import os

import pytest

from sayso.refine import smart_model as sm
from sayso.stt import models
from sayso.stt.models import ModelDownloadError

PAYLOAD = bytes(range(256)) * 40
GOOD_SHA = hashlib.sha256(PAYLOAD).hexdigest()


@pytest.fixture(autouse=True)
def no_real_network(monkeypatch):
    """The Smart source is a real host now, so a test that forgets its fake opener must fail
    here, not fetch a 397 MB file."""
    def refuse(*a, **k):
        raise AssertionError("a test reached the real model download")
    monkeypatch.setattr(models, "_https_urlopen", refuse)


class Resp(io.BytesIO):
    def __init__(self, data, status=200):
        super().__init__(data)
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class Net:
    def __init__(self, payload=PAYLOAD, honour_range=True, fail=None):
        self.payload, self.honour_range, self.fail = payload, honour_range, fail
        self.requests = []

    def __call__(self, request, timeout=None):
        self.requests.append((request.full_url, dict(request.header_items())))
        if self.fail:
            raise self.fail
        rng = request.get_header("Range")
        if rng and self.honour_range:
            start, total = int(rng.split("=")[1].rstrip("-")), len(self.payload)
            resp = Resp(self.payload[start:], 206)
            resp.headers = {"Content-Range": f"bytes {start}-{total - 1}/{total}"}
            return resp
        return Resp(self.payload)


@pytest.fixture
def tiny(monkeypatch):
    monkeypatch.setattr(sm, "SIZE", len(PAYLOAD))
    monkeypatch.setattr(sm, "SHA256", GOOD_SHA)
    monkeypatch.setattr(models, "CHUNK_BYTES", 1000)


def roomy(_):
    return 10 ** 12


# ---- the pins -------------------------------------------------------------------------------

def test_the_pins_are_the_v3_q4_k_m_export():
    assert sm.SIZE == 396_704_608
    assert sm.SHA256 == "892fa1cd309d6cb5f9a7def0a42eb35f57fb9f91d674e50be4703db44462f4af"
    assert sm.FILENAME.endswith("q4_k_m.gguf")


def test_the_url_is_the_pinned_file_on_our_own_host_on_https():
    assert sm.url() == "https://models.syahi.sh/sayso-smart-v3-q4_k_m.gguf"
    assert sm.url() == f"https://models.syahi.sh/{sm.FILENAME}"


def test_the_download_is_turned_on():
    # The host is not pinned to a commit, so the SHA256 and size are what pin the file; the
    # wrong-hash and wrong-size tests below are the ones that make that true.
    assert sm.DOWNLOAD_ENABLED is True and sm.is_published() is True


def test_the_flag_turns_the_download_off(monkeypatch):
    monkeypatch.setattr(sm, "DOWNLOAD_ENABLED", False)
    assert sm.is_published() is False


def test_the_unpublished_state_never_touches_the_network(tmp_path, monkeypatch):
    monkeypatch.setattr(sm, "DOWNLOAD_ENABLED", False)
    called = []
    with pytest.raises(ModelDownloadError, match="not published yet"):
        sm.ensure_model(tmp_path, opener=lambda *a, **k: called.append(1), free_bytes=lambda p: 10 ** 12)
    assert not called


# ---- download ---------------------------------------------------------------------------------

def test_download_verifies_then_names_the_file_and_reports_progress(tiny, tmp_path):
    net, seen = Net(), []
    path = sm.ensure_model(tmp_path, seen.append, opener=net, free_bytes=roomy)
    assert path == tmp_path / sm.FILENAME and path.read_bytes() == PAYLOAD
    assert net.requests[0][0] == sm.url() and "Range" not in net.requests[0][1]
    assert not (tmp_path / (sm.FILENAME + ".part")).exists()
    phases = [p.phase for p in seen]
    assert phases[0] == "download" and "verify" in phases and phases[-1] == "done"
    assert sm.model_present(tmp_path) and sm.model_verified(tmp_path)


def test_a_second_call_returns_at_once_without_hashing_or_the_network(tiny, tmp_path):
    sm.ensure_model(tmp_path, opener=Net(), free_bytes=roomy)
    net = Net(fail=OSError("no network"))
    assert sm.ensure_model(tmp_path, opener=net, free_bytes=roomy).exists() and not net.requests


def test_a_part_file_is_resumed_with_a_range_request(tiny, tmp_path):
    (tmp_path / (sm.FILENAME + ".part")).write_bytes(PAYLOAD[:3000])
    net = Net()
    sm.ensure_model(tmp_path, opener=net, free_bytes=roomy)
    assert net.requests[0][1]["Range"] == "bytes=3000-"
    assert (tmp_path / sm.FILENAME).read_bytes() == PAYLOAD


def test_a_server_that_ignores_range_restarts_cleanly(tiny, tmp_path):
    (tmp_path / (sm.FILENAME + ".part")).write_bytes(PAYLOAD[:3000])
    sm.ensure_model(tmp_path, opener=Net(honour_range=False), free_bytes=roomy)
    assert (tmp_path / sm.FILENAME).read_bytes() == PAYLOAD


def test_a_wrong_hash_is_deleted_and_never_gets_the_real_name(tiny, tmp_path):
    bad = bytes(reversed(PAYLOAD))
    with pytest.raises(ModelDownloadError, match="SHA256"):
        sm.ensure_model(tmp_path, opener=Net(payload=bad), free_bytes=roomy)
    assert sorted(p.name for p in tmp_path.iterdir() if p.suffix not in (".lock",)) == []


def test_a_short_download_keeps_the_part_for_the_next_run(tiny, tmp_path):
    with pytest.raises(ModelDownloadError, match="stopped at"):
        sm.ensure_model(tmp_path, opener=Net(payload=PAYLOAD[:4000]), free_bytes=roomy)
    assert (tmp_path / (sm.FILENAME + ".part")).stat().st_size == 4000
    assert not (tmp_path / sm.FILENAME).exists()


def test_a_download_that_comes_out_too_large_is_deleted(tiny, tmp_path):
    with pytest.raises(ModelDownloadError, match="larger than expected"):
        sm.ensure_model(tmp_path, opener=Net(payload=PAYLOAD + b"x"), free_bytes=roomy)
    assert not (tmp_path / (sm.FILENAME + ".part")).exists()


def test_a_network_error_is_one_clean_line_without_the_url(tiny, tmp_path):
    with pytest.raises(ModelDownloadError) as err:
        sm.ensure_model(tmp_path, opener=Net(fail=OSError("boom https://x/?token=secret")),
                        free_bytes=roomy)
    assert "secret" not in str(err.value) and "OSError" in str(err.value)


def test_not_enough_disk_is_refused_before_any_request(tiny, tmp_path):
    net = Net()
    with pytest.raises(ModelDownloadError, match="not enough disk space"):
        sm.ensure_model(tmp_path, opener=net, free_bytes=lambda p: 100)
    assert not net.requests


def test_a_file_the_user_copied_in_is_hashed_once_and_remembered(tiny, tmp_path):
    (tmp_path / sm.FILENAME).write_bytes(PAYLOAD)
    assert sm.model_present(tmp_path) and not sm.model_verified(tmp_path)
    sm.ensure_model(tmp_path, opener=Net(fail=OSError("no network")), free_bytes=roomy)
    assert sm.model_verified(tmp_path)
    note = json.loads(sm.sidecar_path(tmp_path).read_text())
    assert note["sha256"] == GOOD_SHA and note["size"] == len(PAYLOAD)


def test_a_copied_in_file_with_the_right_size_but_wrong_bytes_is_deleted(tiny, tmp_path):
    (tmp_path / sm.FILENAME).write_bytes(bytes(reversed(PAYLOAD)))
    with pytest.raises(ModelDownloadError, match="SHA256"):
        sm.ensure_model(tmp_path, opener=Net(), free_bytes=roomy)
    assert not (tmp_path / sm.FILENAME).exists()


def test_a_file_of_the_wrong_size_is_removed_and_fetched_again(tiny, tmp_path):
    (tmp_path / sm.FILENAME).write_bytes(b"short")
    sm.ensure_model(tmp_path, opener=Net(), free_bytes=roomy)
    assert (tmp_path / sm.FILENAME).read_bytes() == PAYLOAD


def test_a_touched_file_loses_its_verified_mark(tiny, tmp_path):
    sm.ensure_model(tmp_path, opener=Net(), free_bytes=roomy)
    path = tmp_path / sm.FILENAME
    os.utime(path, ns=(1, 1))
    assert not sm.model_verified(tmp_path)


# ---- where it is read from -----------------------------------------------------------------

def test_usable_path_prefers_the_copy_inside_the_app(tiny, tmp_path, monkeypatch):
    app, folder = tmp_path / "app", tmp_path / "folder"
    app.mkdir(), folder.mkdir()
    (app / sm.FILENAME).write_bytes(PAYLOAD)
    (folder / sm.FILENAME).write_bytes(PAYLOAD)
    monkeypatch.setattr(models, "bundled_models_dir", lambda: app)
    assert sm.usable_path(folder) == app / sm.FILENAME


def test_usable_path_falls_back_to_the_models_folder_and_then_none(tiny, tmp_path, monkeypatch):
    monkeypatch.setattr(models, "bundled_models_dir", lambda: None)
    assert sm.usable_path(tmp_path) is None
    (tmp_path / sm.FILENAME).write_bytes(PAYLOAD)
    assert sm.usable_path(tmp_path) == tmp_path / sm.FILENAME


def test_a_bundled_file_of_the_wrong_size_does_not_count(tiny, tmp_path):
    (tmp_path / sm.FILENAME).write_bytes(b"short")
    assert sm.bundled_model_path(tmp_path) is None


def test_the_models_folder_is_the_speech_models_folder(monkeypatch, tmp_path):
    monkeypatch.setenv(models.MODELS_DIR_ENV, str(tmp_path))
    assert sm.model_path() == tmp_path / sm.FILENAME


# ---- review fixes ----------------------------------------------------------------------------

def test_ready_path_trusts_a_verified_file_without_reading_it(tiny, tmp_path, monkeypatch):
    sm.ensure_model(tmp_path, opener=Net(), free_bytes=roomy)
    monkeypatch.setattr(models, "_sha256", lambda *a, **k: pytest.fail("must not hash"))
    monkeypatch.setattr(models, "bundled_models_dir", lambda: None)
    assert sm.ready_path(tmp_path) == tmp_path / sm.FILENAME


def test_ready_path_hashes_a_size_only_match_once_and_remembers(tiny, tmp_path, monkeypatch):
    monkeypatch.setattr(models, "bundled_models_dir", lambda: None)
    (tmp_path / sm.FILENAME).write_bytes(PAYLOAD)
    assert sm.ready_path(tmp_path) == tmp_path / sm.FILENAME and sm.model_verified(tmp_path)


def test_ready_path_refuses_a_same_size_file_with_the_wrong_bytes_and_keeps_it(tiny, tmp_path, monkeypatch):
    monkeypatch.setattr(models, "bundled_models_dir", lambda: None)
    (tmp_path / sm.FILENAME).write_bytes(bytes(reversed(PAYLOAD)))
    assert sm.ready_path(tmp_path) is None and (tmp_path / sm.FILENAME).exists()
    sm.discard(tmp_path)
    assert not (tmp_path / sm.FILENAME).exists()


def test_ready_path_is_none_with_no_file(tiny, tmp_path, monkeypatch):
    monkeypatch.setattr(models, "bundled_models_dir", lambda: None)
    assert sm.ready_path(tmp_path) is None


def test_the_download_url_is_https_and_a_tag_build_needs_a_published_model():
    assert sm.URL_TEMPLATE.startswith("https://")
    import pathlib
    ci = (pathlib.Path(__file__).resolve().parent.parent / ".github" / "workflows" / "build.yml").read_text(
        encoding="utf-8")
    assert "smart_model.is_published()" in ci and "startsWith(github.ref, 'refs/tags/')" in ci


# ---- a server that misbehaves ---------------------------------------------------------------

class LocalServer:
    """A stand-in for the host, with real HTTP headers (`http.client.HTTPMessage`), serving
    whatever body it is given. No socket: the suite never touches the network."""

    def __init__(self, body, status=200, length=None):
        import http.client

        self.body, self.status = body, status
        self.headers = http.client.HTTPMessage()
        if length is not None:
            self.headers["Content-Length"] = str(length)
        self.sent = None

    def __call__(self, request, timeout=None):
        self.sent = Resp(self.body, self.status)
        self.sent.headers = self.headers
        return self.sent


def test_a_server_sending_three_times_the_file_stops_at_the_size_and_keeps_nothing(tiny, tmp_path):
    server = LocalServer(PAYLOAD * 3)
    with pytest.raises(ModelDownloadError, match="larger than expected"):
        sm.ensure_model(tmp_path, opener=server, free_bytes=roomy)
    assert server.sent.tell() <= sm.SIZE + models.CHUNK_BYTES
    assert not (tmp_path / (sm.FILENAME + ".part")).exists() and not sm.model_present(tmp_path)


def test_a_content_length_other_than_the_pinned_size_is_refused(tiny, tmp_path):
    with pytest.raises(ModelDownloadError, match="wrong size.*nothing new was written"):
        sm.ensure_model(tmp_path, opener=LocalServer(PAYLOAD * 3, length=len(PAYLOAD) * 3),
                        free_bytes=roomy)
    assert not (tmp_path / (sm.FILENAME + ".part")).exists()


def test_a_404_keeps_its_status_in_the_error(tiny, tmp_path):
    import urllib.error

    err = urllib.error.HTTPError(sm.url(), 404, "Not Found", {}, None)
    with pytest.raises(ModelDownloadError, match="HTTPError 404") as info:
        sm.ensure_model(tmp_path, opener=Net(fail=err), free_bytes=roomy)
    assert info.value.status == 404 and "run again" not in str(info.value)
