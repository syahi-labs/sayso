"""Model download progress, cancel and retry, with no network and no real model."""
import hashlib
import threading
from pathlib import Path

import pytest
from app_fakes import FakeSource, run_now
from sayso.app import download as dl
from sayso.app.download import ModelDownload
from sayso.stt import models
from sayso.stt.whisper_local import FASTER_WHISPER_REPOS, FASTER_WHISPER_SIZES
from test_ggml_models import GOOD_SHA, PAYLOAD, FakeNet


@pytest.fixture(autouse=True)
def no_hugging_face(monkeypatch):
    """No test here reaches Hugging Face, even with the code under test broken: a real fetch is
    refused at its first request (huggingface_hub asks for the repository's file list before it
    downloads anything). The tests that look at requests patch this again themselves."""
    import httpx

    def refuse(self, request, *args, **kwargs):
        raise httpx.ConnectError("no network in tests", request=request)

    monkeypatch.setattr(httpx.Client, "send", refuse)


def make(source, free=10 ** 12, changes=None):
    return ModelDownload(source, run_async=run_now, free_bytes=lambda _p: free,
                         on_change=(lambda: changes.append(1)) if changes is not None else None)


def test_format_bytes():
    assert dl.format_bytes(0) == "0 MB"
    assert dl.format_bytes(574_041_195) == "574 MB"
    assert dl.format_bytes(1_530_000_000) == "1.5 GB"


def test_a_model_already_there_is_done_and_never_fetched():
    src = FakeSource(present=True)
    d = make(src)
    assert d.state == dl.DONE and d.view().caption == "Downloaded."
    assert d.start() is False and src.fetches == 0


def test_a_bundled_model_counts_as_done():
    assert make(FakeSource(bundled=True)).state == dl.DONE


def test_progress_is_reported_as_a_fraction_and_words():
    seen = []

    def script(report, src):
        for done in (250, 500, 1000):
            report("download", done, 1000)
            seen.append(d.view())
        report("done", 1000, 1000)

    d = make(FakeSource(script=script))
    assert d.start() is True
    assert [round(v.fraction, 2) for v in seen] == [0.25, 0.5, 1.0]
    assert seen[1].caption == "Downloading… 0 MB of 0 MB (50%)."
    assert seen[1].can_cancel and not seen[1].can_retry
    assert d.state == dl.DONE and d.view().fraction == 1.0


def test_the_verify_phase_says_so_and_cannot_be_cancelled():
    seen = []

    def script(report, src):
        report("verify", 500, 1000)
        seen.append(d.view())

    d = make(FakeSource(script=script))
    d.start()
    assert seen[0].state == dl.VERIFYING and seen[0].caption == "Verifying download…"
    assert not seen[0].can_cancel


def test_not_enough_disk_is_refused_before_any_download_with_the_numbers():
    src = FakeSource()
    src.size_bytes = 600_000_000
    d = make(src, free=100_000_000)
    assert d.start() is False
    v = d.view()
    assert v.state == dl.FAILED and v.can_retry
    assert "not enough free space" in v.caption
    assert "about 660 MB and 100 MB is free" in v.caption
    assert src.fetches == 0


def test_cancel_stops_the_fetch_and_a_retry_runs_again():
    def script(report, src):
        report("download", 100, 1000)
        d.cancel()
        report("download", 200, 1000)    # raises DownloadCancelled

    src = FakeSource(script=script)
    d = make(src)
    d.start()
    assert d.state == dl.CANCELLED and d.view().can_retry
    assert "continue where it stopped" in d.view().caption
    src.script = None
    assert d.start() is True
    assert d.state == dl.DONE and src.fetches == 2


def test_cancel_also_wins_when_the_fetcher_wraps_the_error():
    # ensure_model turns anything the callback raises into its own ModelDownloadError
    def script(report, src):
        d.cancel()
        try:
            report("download", 1, 1000)
        except Exception:
            raise models.ModelDownloadError("could not download x (DownloadCancelled)") from None

    d = make(FakeSource(script=script))
    d.start()
    assert d.state == dl.CANCELLED


def test_a_failure_is_one_plain_sentence_and_can_be_retried():
    def boom(report, src):
        raise models.ModelDownloadError("could not download x (URLError); put ggml-x.bin in /Users/me/m")

    src = FakeSource(script=boom)
    d = make(src)
    d.start()
    v = d.view()
    assert v.state == dl.FAILED and v.can_retry
    assert "internet connection" in v.caption and "/Users" not in v.caption and "URLError" not in v.caption


def test_a_disk_error_from_the_downloader_is_translated():
    def boom(report, src):
        raise models.ModelDownloadError("not enough disk space for x: needs about 600 MB free in /p")

    d = make(FakeSource(script=boom))
    d.start()
    assert d.view().caption.startswith("There is not enough free space for the speech model")


def test_a_fetch_that_leaves_nothing_on_disk_is_a_failure():
    src = FakeSource()
    src.fetch = lambda report: None   # claims success, writes nothing
    d = make(src)
    d.start()
    assert d.state == dl.FAILED


def test_the_ui_hears_about_every_change():
    changes = []
    d = make(FakeSource(script=lambda r, s: r("download", 500, 1000)), changes=changes)
    d.start()
    assert len(changes) >= 3


@pytest.mark.parametrize("there", [True, False])
@pytest.mark.parametrize("state", [dl.IDLE, dl.DOWNLOADING, dl.VERIFYING, dl.DONE, dl.FAILED,
                                   dl.CANCELLED])
def test_a_new_look_finds_the_file_or_its_absence_and_loses_nothing_else(state, there):
    """One that is under way goes on, and one that failed keeps saying why."""
    changes = []
    d = make(FakeSource(present=there), changes=changes)
    d._set(state=state, done=1, total=2, error="It failed.")
    before = d.view()
    changes.clear()
    d.look_again()
    if state in (dl.DOWNLOADING, dl.VERIFYING) or there == (state == dl.DONE):
        assert d.view() == before and changes == []
    else:
        assert d.state == (dl.DONE if there else dl.IDLE) and changes == [1]


def test_a_new_look_finds_a_model_that_came_with_the_app():
    source = FakeSource()
    d = make(source)
    source._bundled = True
    d.look_again()
    assert d.state == dl.DONE


def test_a_second_start_while_downloading_is_ignored():
    started = []

    def script(report, src):
        started.append(d.start())   # re-entrant press while in flight

    d = make(FakeSource(script=script))
    d.start()
    assert started == [False]


def test_nothing_is_fetched_until_start(tmp_path):
    src = FakeSource()
    make(src)
    assert src.fetches == 0


# ---- the real downloader, tiny model, fake network -------------------------------------------

def tiny(monkeypatch):
    monkeypatch.setattr(models, "MODELS", {
        "tiny-test": models.GgmlModel("tiny-test", len(PAYLOAD), GOOD_SHA, "test",
                                      "https://models.example.com/ggml-tiny-test.bin"),
        **models.MODELS})
    monkeypatch.setattr(models, "CHUNK_BYTES", 1000)


def test_ggml_source_downloads_with_real_progress_and_verifies(tmp_path, monkeypatch):
    tiny(monkeypatch)
    net = FakeNet()
    src = dl.GgmlSource("tiny-test", tmp_path, opener=net, free_bytes=lambda _p: 10 ** 12)
    assert not src.present()
    d = ModelDownload(src, run_async=run_now, free_bytes=lambda _p: 10 ** 12)
    fractions = []
    orig = d._report
    d._report = lambda *a: (orig(*a), fractions.append(d.view().fraction))
    d.start()
    assert d.state == dl.DONE and src.present()
    assert fractions == sorted(fractions) and fractions[0] < 1 and fractions[-1] == 1.0
    assert len(net.requests) == 1


def test_ggml_cancel_keeps_the_part_and_the_retry_resumes_it(tmp_path, monkeypatch):
    tiny(monkeypatch)
    net = FakeNet()
    src = dl.GgmlSource("tiny-test", tmp_path, opener=net, free_bytes=lambda _p: 10 ** 12)
    d = ModelDownload(src, run_async=run_now, free_bytes=lambda _p: 10 ** 12)
    count = []
    orig = d._report

    def cancel_after_two(phase, done, total):
        count.append(done)
        if len(count) == 2:
            d.cancel()
        orig(phase, done, total)

    d._report = cancel_after_two
    d.start()
    assert d.state == dl.CANCELLED
    part = tmp_path / "ggml-tiny-test.bin.part"
    assert part.is_file() and 0 < part.stat().st_size < len(PAYLOAD)
    d._report = orig
    d.start()
    assert d.state == dl.DONE and src.present()
    assert "Range" in net.requests[1][1]


def test_source_for_follows_the_backend():
    import dataclasses
    from sayso.config import Config
    cfg = Config()
    with_stt = lambda **kw: dataclasses.replace(cfg, stt=dataclasses.replace(cfg.stt, **kw))
    assert isinstance(dl.source_for(cfg), dl.HubSource)
    assert isinstance(dl.source_for(with_stt(backend="whispercpp")), dl.GgmlSource)
    assert dl.source_for(with_stt(backend="remote", remote_fallback=False)) is None
    assert isinstance(dl.source_for(with_stt(backend="remote", remote_fallback=True)), dl.HubSource)


def test_hub_source_present_follows_the_cache_layout(tmp_path):
    src = dl.HubSource("medium", hub_dir=tmp_path)
    assert not src.present()
    snap = tmp_path / "models--Systran--faster-whisper-medium" / "snapshots" / "abc"
    snap.mkdir(parents=True)
    (snap / "model.bin").write_bytes(b"x")
    assert src.present()


def test_hub_fetch_reports_bytes_and_can_be_cancelled(tmp_path, monkeypatch):
    import huggingface_hub

    def fake_snapshot(repo, allow_patterns=None, tqdm_class=None, cache_dir=None, token=None):
        assert repo == "Systran/faster-whisper-medium"
        assert token is False
        bar = tqdm_class(total=1000, unit="B", disable=True)
        bar.update(300)
        bar.update(300)
        bar.close()

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot)
    src = dl.HubSource("medium", hub_dir=tmp_path)
    seen = []
    src.fetch(lambda phase, done, total: seen.append((phase, done, total)))
    assert [s[1] for s in seen[:2]] == [300, 600] and seen[-1][0] == "done"

    def stop(phase, done, total):
        raise dl.DownloadCancelled()

    import pytest
    with pytest.raises(dl.DownloadCancelled):
        src.fetch(stop)


@pytest.mark.parametrize("name", sorted(FASTER_WHISPER_REPOS))
def test_the_app_downloads_the_model_faster_whisper_loads(name, tmp_path, monkeypatch):
    """For every name faster-whisper accepts, the download asks for the repository faster-whisper
    loads for it, and once that is on disk the app sees it and offers no download."""
    import huggingface_hub
    from faster_whisper.utils import _MODELS
    from huggingface_hub.file_download import repo_folder_name

    asked = []

    def fake_snapshot(repo, allow_patterns=None, tqdm_class=None, cache_dir=None, token=None):
        asked.append(repo)
        assert token is False
        folder = Path(cache_dir) / repo_folder_name(repo_id=repo, repo_type="model")
        snap = folder / "snapshots" / "abc"
        snap.mkdir(parents=True)
        (snap / "model.bin").write_bytes(b"x")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot)
    src = dl.HubSource(name, hub_dir=tmp_path)
    assert not src.present()
    src.fetch(lambda phase, done, total: None)
    assert asked == [_MODELS[name]]
    assert src.present()


def test_a_download_into_a_moved_cache_ends_as_downloaded(tmp_path, monkeypatch):
    """With HF_HOME or the like set (an app started from a terminal sees them), huggingface_hub
    downloads into that folder. The app looks there too, so the download ends as "Downloaded.",
    not as "The download stopped", and the free space is that of the same disk."""
    import huggingface_hub
    import huggingface_hub.constants
    from huggingface_hub.file_download import repo_folder_name

    moved = tmp_path / "other-disk" / "hub"
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(moved))

    def fake_snapshot(repo, allow_patterns=None, tqdm_class=None, cache_dir=None, token=None):
        # As the real one: no cache_dir, so huggingface_hub's own folder.
        assert cache_dir is None
        folder = Path(huggingface_hub.constants.HF_HUB_CACHE)
        snap = folder / repo_folder_name(repo_id=repo, repo_type="model") / "snapshots" / "abc"
        snap.mkdir(parents=True)
        (snap / "model.bin").write_bytes(b"x")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot)
    measured = []
    d = ModelDownload(dl.HubSource("medium"), run_async=run_now,
                      free_bytes=lambda path: measured.append(path) or 10 ** 12)
    assert d.state == dl.IDLE and d.source.folder() == moved
    assert d.start() is True
    assert d.state == dl.DONE and d.view().caption == "Downloaded."
    assert measured == [moved]


def test_one_table_has_a_size_for_every_model_faster_whisper_loads():
    """Every row against a fixed figure, so a slip in one of them shows: the tests below compare
    the app with the table, this one the table with the sizes."""
    assert set(FASTER_WHISPER_SIZES) == set(FASTER_WHISPER_REPOS.values())
    assert FASTER_WHISPER_SIZES == {
        "Systran/faster-whisper-tiny.en": 76_000_000,
        "Systran/faster-whisper-tiny": 76_000_000,
        "Systran/faster-whisper-base.en": 146_000_000,
        "Systran/faster-whisper-base": 146_000_000,
        "Systran/faster-whisper-small.en": 487_000_000,
        "Systran/faster-whisper-small": 487_000_000,
        "Systran/faster-whisper-medium.en": 1_530_000_000,
        "Systran/faster-whisper-medium": 1_530_000_000,
        "Systran/faster-whisper-large-v1": 3_090_000_000,
        "Systran/faster-whisper-large-v2": 3_090_000_000,
        "Systran/faster-whisper-large-v3": 3_090_000_000,
        "Systran/faster-distil-whisper-large-v2": 1_520_000_000,
        "Systran/faster-distil-whisper-medium.en": 790_000_000,
        "Systran/faster-distil-whisper-small.en": 340_000_000,
        "Systran/faster-distil-whisper-large-v3": 1_520_000_000,
        "distil-whisper/distil-large-v3.5-ct2": 1_520_000_000,
        "mobiuslabsgmbh/faster-whisper-large-v3-turbo": 1_620_000_000,
    }


def test_a_download_into_a_folder_sayso_may_not_open_says_why_it_failed(locked_folder,
                                                                        monkeypatch):
    """The guide's download into such a folder ends with the sentence about its permissions, not
    a Python error. The free-space check cannot look there either, so it lets the download try."""
    import huggingface_hub

    def makes_its_folder(repo_id, **kwargs):   # a stand-in: huggingface_hub makes this folder
        (Path(kwargs["cache_dir"]) / "models--x").mkdir(parents=True)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", makes_its_folder)
    d = ModelDownload(dl.HubSource("medium", hub_dir=locked_folder / "hub"), run_async=run_now)
    assert d.state == dl.IDLE and d.start() is True
    assert d.state == dl.FAILED
    assert d.view().caption == ("Sayso cannot write to the folder where the model is kept. "
                                "Check its permissions.")


@pytest.mark.parametrize("name", sorted(FASTER_WHISPER_REPOS))
def test_the_size_the_app_shows_is_the_one_of_the_repository_it_fetches(name, tmp_path):
    """`large` fetches large-v3: the app showed 1.6 GB for it, half of its 3.1 GB, and let the
    download start with 2 GB free. Every size comes from one table, keyed by repository."""
    size = FASTER_WHISPER_SIZES[FASTER_WHISPER_REPOS[name]]
    src = dl.HubSource(name, hub_dir=tmp_path)
    assert src.size_bytes == size
    assert make(src).view().caption == f"Not downloaded yet ({dl.format_bytes(size)})."


def test_the_free_space_check_uses_the_size_of_the_repository(tmp_path):
    started = []    # nothing is ever fetched here, whatever the check decides
    d = ModelDownload(dl.HubSource("large", hub_dir=tmp_path), run_async=started.append,
                      free_bytes=lambda _p: 2_000_000_000)
    assert d.start() is False and started == []
    assert "It needs about 3.4 GB and 2.0 GB is free" in d.view().caption
    assert make(dl.HubSource("large", hub_dir=tmp_path), free=3_500_000_000).state == dl.IDLE


def test_a_repository_id_with_no_size_in_the_table_gets_the_unknown_size(tmp_path):
    assert dl.HUB_UNKNOWN_SIZE == 1_600_000_000      # a fixed figure too: about large-v3-turbo's
    assert dl.HubSource("Kavya-Labs/whisper-hinglish-ct2", hub_dir=tmp_path).size_bytes \
        == dl.HUB_UNKNOWN_SIZE


def test_the_app_download_sends_no_saved_token(tmp_path, monkeypatch):
    """The models are public: a Hugging Face token saved on this Mac must not go out with the
    download a person starts in the app. huggingface_hub is the real one; its requests are kept
    and refused."""
    import httpx
    import huggingface_hub.constants
    from huggingface_hub.errors import LocalEntryNotFoundError

    monkeypatch.setenv("HF_TOKEN", "hf_madeUpTestToken0000")   # what `hf auth login` would give
    # As when the person has set HF_HUB_DISABLE_IMPLICIT_TOKEN=0: importing sayso sets it to 1,
    # and then no token would go out even without the argument this test is about.
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_DISABLE_IMPLICIT_TOKEN", False)
    sent = []

    def refuse(self, request, *args, **kwargs):
        sent.append(request)
        raise httpx.ConnectError("no network in tests", request=request)

    monkeypatch.setattr(httpx.Client, "send", refuse)
    with pytest.raises(LocalEntryNotFoundError):   # nothing on disk and no network
        dl.HubSource("large-v3-turbo", hub_dir=tmp_path).fetch(lambda phase, done, total: None)
    asked = "/api/models/mobiuslabsgmbh/faster-whisper-large-v3-turbo/"
    assert any(asked in str(r.url) for r in sent)   # the download did start
    assert [str(r.url) for r in sent if "authorization" in r.headers] == []


def test_ggml_bundled_uses_the_shared_helper(tmp_path, monkeypatch):
    tiny(monkeypatch)
    src = dl.GgmlSource("tiny-test", tmp_path)
    assert not src.bundled()
    (tmp_path / "ggml-tiny-test.bin").write_bytes(PAYLOAD)
    monkeypatch.setattr(models, "bundled_models_dir", lambda: tmp_path)
    assert src.bundled()
    assert ModelDownload(src, run_async=run_now).state == dl.DONE


def test_the_faster_whisper_source_is_never_bundled():
    assert dl.HubSource("medium").bundled() is False


def _auto(monkeypatch, backend, why=""):
    from sayso import factories
    monkeypatch.setattr(factories, "resolve_backend", lambda cfg: (backend, why))


def test_auto_on_apple_silicon_needs_the_ggml_model(monkeypatch):
    from sayso.config import Config
    cfg = Config()
    assert cfg.stt.backend == "auto"
    _auto(monkeypatch, "whispercpp")
    src = dl.source_for(cfg)
    assert isinstance(src, dl.GgmlSource) and src.name == cfg.stt.whispercpp_model


def test_auto_that_falls_back_needs_the_faster_whisper_model(monkeypatch):
    from sayso.config import Config
    _auto(monkeypatch, "whisper", "not Apple Silicon")
    assert isinstance(dl.source_for(Config()), dl.HubSource)


def test_a_full_disk_is_the_space_sentence_whatever_the_error_says():
    def boom(report, src):
        raise models.ModelDownloadError("could not download x (OSError)")

    d = ModelDownload(FakeSource(script=boom), run_async=run_now, free_bytes=lambda p: 10_000_000 if boom else 0)
    d._free = lambda p: 10 ** 12 if d.state == dl.IDLE else 1000
    d.start()
    assert "not enough free space" in d.view().caption


def test_enospc_from_the_hub_is_the_space_sentence():
    import errno
    exc = OSError(errno.ENOSPC, "No space left on device")
    assert "not enough free space" in dl.friendly_download_error(exc, FakeSource())


def test_a_4xx_on_a_speech_model_says_it_is_not_available():
    from sayso.stt.models import ModelDownloadError

    exc = ModelDownloadError("could not download x (HTTPError 403); the server does not have "
                             "the file right now", status=403)
    text = dl.friendly_download_error(exc, FakeSource())
    assert "not available from the server right now" in text and "connection" not in text


@pytest.mark.parametrize("status", [500, 502, 503])
def test_an_error_of_the_server_is_not_called_a_dropped_connection(status):
    from sayso.stt.models import ModelDownloadError

    exc = ModelDownloadError(f"could not download it (HTTPError {status}); run again", status=status)
    text = dl.friendly_download_error(exc, FakeSource())
    assert "server" in text and "Try again later" in text and "internet" not in text


def test_a_certificate_that_could_not_be_verified_is_not_called_a_dropped_connection():
    from sayso.stt.models import ModelDownloadError

    exc = ModelDownloadError("could not download it (the certificate of the server could not be "
                             "verified); run again")
    text = dl.friendly_download_error(exc, FakeSource())
    assert "make sure that it reached the right server" in text and "date and time" in text
    assert "stopped the download" in text and "dropped" not in text


@pytest.mark.parametrize("why", ["a connection that is not https", "another host"])
def test_a_refused_redirect_is_not_called_a_dropped_connection(why):
    from sayso.stt.models import ModelDownloadError

    exc = ModelDownloadError(f"the server redirected to {why}; refused")
    text = dl.friendly_download_error(exc, FakeSource())
    assert "not available from the server right now" in text and "connection" not in text
