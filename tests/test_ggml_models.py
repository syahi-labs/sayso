"""Model management for the whisper.cpp backend: the registry, the folder, and the download.

No network: `ensure_model` is handed a fake opener that serves made-up bytes, and the registry is
patched to a tiny model whose size and SHA256 match them."""
import hashlib
import io

import pytest

from sayso.stt import models
from sayso.stt.models import (MODEL_NAMES, ModelDownloadError, Progress, default_models_dir,
                              ensure_model, get_model, model_path, model_present, models_dir,
                              verify_model)

PAYLOAD = bytes(range(256)) * 40          # 10 240 bytes
GOOD_SHA = hashlib.sha256(PAYLOAD).hexdigest()


class FakeResponse(io.BytesIO):
    def __init__(self, data, status=200):
        super().__init__(data)
        self.status = status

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
            return FakeResponse(data[start:], 206)
        return FakeResponse(data, 200)


@pytest.fixture(autouse=True)
def tiny_model(monkeypatch):
    monkeypatch.setattr(models, "MODELS", {
        "tiny-test": models.GgmlModel("tiny-test", len(PAYLOAD), GOOD_SHA, "test"),
        **models.MODELS})
    monkeypatch.setattr(models, "CHUNK_BYTES", 1000)


def roomy(_):
    return 10 ** 12


# ---- the registry -------------------------------------------------------------------------

def test_the_three_offered_models_and_the_default():
    assert MODEL_NAMES[0] == "large-v3-turbo-q5_0" == models.DEFAULT_MODEL
    assert {"large-v3-turbo-q5_0", "large-v3-turbo", "medium-q5_0"} <= set(MODEL_NAMES)


def test_every_model_has_a_64_digit_hash_a_size_and_a_pinned_official_url():
    for name in ("large-v3-turbo-q5_0", "large-v3-turbo", "medium-q5_0"):
        m = get_model(name)
        assert len(m.sha256) == 64 and set(m.sha256) <= set("0123456789abcdef")
        assert m.size > 100_000_000
        assert m.url == (f"https://huggingface.co/ggerganov/whisper.cpp/resolve/"
                         f"{models.REVISION}/ggml-{name}.bin")
        assert m.filename == f"ggml-{name}.bin"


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
    assert list(tmp_path.iterdir()) == []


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
