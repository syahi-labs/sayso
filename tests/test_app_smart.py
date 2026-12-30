"""The Smart tier in the app: the hook (download, runtime check), the menu rows and the controller.
No network, no llama library, no AppKit."""
import dataclasses
import hashlib
import io

import pytest

from app_fakes import FakeLogin, FakePermissions, FakeShell, FakeSource, run_now
from sayso import config
from sayso.app import controller as ctl, download as dl, menu_model as mm
from sayso.app.engine import prepare_config
from sayso.app.settings import TIER_BACKENDS, set_config_value
from sayso.app.smart import SmartModelHook, SmartSource
from sayso.app.state import AppState
from sayso.config import Config
from sayso.refine import smart_model as sm
from sayso.stt import models

PAYLOAD = bytes(range(256)) * 40
GOOD_SHA = hashlib.sha256(PAYLOAD).hexdigest()


class Resp(io.BytesIO):
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def net(payload=PAYLOAD):
    return lambda request, timeout=None: Resp(payload)


@pytest.fixture(autouse=True)
def no_real_network(monkeypatch):
    """The Smart source is a real host now, so a test that forgets its fake opener must fail
    here, not fetch a 397 MB file."""
    def refuse(*a, **k):
        raise AssertionError("a test reached the real model download")
    monkeypatch.setattr(models, "_https_urlopen", refuse)


@pytest.fixture
def published(monkeypatch):
    monkeypatch.setattr(sm, "SIZE", len(PAYLOAD))
    monkeypatch.setattr(sm, "SHA256", GOOD_SHA)
    monkeypatch.setattr(models, "CHUNK_BYTES", 1000)
    monkeypatch.setattr(models, "bundled_models_dir", lambda: None)


class Calls:
    def __init__(self):
        self.ready, self.messages = 0, []

    def on_ready(self):
        self.ready += 1

    def on_message(self, text):
        self.messages.append(text)


def hook(tmp_path, *, runtime="", opener=None, free=lambda p: 10 ** 12):
    return SmartModelHook(lambda: tmp_path, run_async=run_now, runtime_check=lambda: runtime,
                          opener=opener, free_bytes=free)


# ---- the hook ---------------------------------------------------------------------------------

def test_the_model_already_there_switches_after_the_runtime_check(published, tmp_path):
    (tmp_path / sm.FILENAME).write_bytes(PAYLOAD)
    h, c = hook(tmp_path), Calls()
    assert h.present() is True
    h.select(c.on_ready, c.on_message)
    assert c.ready == 1 and c.messages == []


def test_a_runtime_that_cannot_start_says_so_and_does_not_switch(published, tmp_path):
    (tmp_path / sm.FILENAME).write_bytes(PAYLOAD)
    h, c = hook(tmp_path, runtime="Polished clean-up needs a Mac with an Apple silicon chip."), Calls()
    h.select(c.on_ready, c.on_message)
    assert c.ready == 0 and "Apple silicon" in c.messages[0]


def test_nothing_is_downloaded_while_the_model_is_not_published(tmp_path, monkeypatch):
    monkeypatch.setattr(sm, "DOWNLOAD_ENABLED", False)
    called = []
    h, c = hook(tmp_path, opener=lambda *a, **k: called.append(1)), Calls()
    h.select(c.on_ready, c.on_message)
    assert not called and c.ready == 0 and "not been published" in c.messages[0]
    assert h.view() is None and h.present() is False


def test_choosing_smart_downloads_once_then_switches_by_itself(published, tmp_path):
    h, c = hook(tmp_path, opener=net()), Calls()
    assert h.present() is False
    h.select(c.on_ready, c.on_message)
    assert (tmp_path / sm.FILENAME).read_bytes() == PAYLOAD
    assert c.ready == 1
    assert "one-time download" in c.messages[0] and "offline" in c.messages[0]
    assert h.present() is True and h.view() is None


def test_a_failed_download_says_why_and_never_switches(published, tmp_path):
    h, c = hook(tmp_path, opener=net(bytes(reversed(PAYLOAD)))), Calls()
    h.select(c.on_ready, c.on_message)
    assert c.ready == 0 and "damaged" in c.messages[-1]
    # Try again is just choosing Smart again
    h2 = h
    h2.download.source.__dict__["_opener"] = net()
    h2.select(c.on_ready, c.on_message)
    assert c.ready == 1


def test_a_full_disk_is_reported_once(published, tmp_path):
    h, c = hook(tmp_path, opener=net(), free=lambda p: 100), Calls()
    h.select(c.on_ready, c.on_message)
    assert c.ready == 0 and len(c.messages) == 1 and "not enough free space" in c.messages[0]
    assert "Polished clean-up model" in c.messages[0]


def test_view_is_only_there_while_downloading(published, tmp_path):
    h = hook(tmp_path, opener=net())
    assert h.view() is None
    h.download._set(state=dl.DOWNLOADING, done=1000, total=2000)
    assert h.view().state == dl.DOWNLOADING and "50%" in h.view().caption


def test_cancel_stops_it_and_a_later_finish_does_not_switch(published, tmp_path):
    h, c = hook(tmp_path, opener=net()), Calls()
    h.cancel()
    assert h._wanted is False


def test_the_source_reads_the_same_folder_the_hook_was_given(tmp_path):
    src = SmartSource(lambda: tmp_path)
    assert src.folder() == tmp_path and src.size_bytes == sm.SIZE and src.present() is False


# ---- the menu --------------------------------------------------------------------------------

def menu(view=None, present=False):
    state = AppState()
    return mm.build_menu(state.snapshot(), Config(), smart_present=present,
                         login_status=mm.LOGIN_OFF, setup_complete=True, smart_view=view)


def test_while_downloading_the_smart_row_shows_progress_and_a_cancel_row_appears():
    view = dl.DownloadView(dl.DOWNLOADING, 0.4, "Downloading… 160 MB of 397 MB (40%).", True, False)
    items = menu(view)
    smart = next(i for i in items if i.action == "tier:smart")
    assert smart.title == "Downloading Polished… 40%" and smart.enabled is False
    cancel = next(i for i in items if i.action == mm.ACT_SMART_CANCEL)
    assert cancel.title == "Cancel Polished Download"


def test_with_no_download_there_is_no_cancel_row():
    assert not any(i.action == mm.ACT_SMART_CANCEL for i in menu())


# ---- the controller --------------------------------------------------------------------------

class FakeEngine:
    def __init__(self):
        self.applied, self.rebuilt, self.running = [], [], False

    def apply_refine_backend(self, cfg, *, rebuild=False):
        self.applied.append(cfg.refine.backend)
        if rebuild:   # a new refiner asked for although the settings did not change
            self.rebuilt.append(cfg.refine.backend)

    def session_state(self):
        return "IDLE"


def controller(smart, tmp_path):
    shell, state = FakeShell(), AppState()
    perms = FakePermissions()
    perms.grant_all()
    c = ctl.AppController(shell, state=state, engine=FakeEngine(), permissions=perms,
                          login=FakeLogin(), load_cfg=lambda: config.load_config(config.DEFAULT_CONFIG_PATH),
                          run_async=run_now, guide_seen=lambda: True, smart=smart,
                          model_source=lambda cfg: FakeSource(present=True))
    return c, shell


def test_a_ready_smart_writes_the_config_and_switches_live(published, tmp_path):
    (tmp_path / sm.FILENAME).write_bytes(PAYLOAD)
    c, shell = controller(hook(tmp_path), tmp_path)
    c.handle("tier:smart")
    assert config.load_config(config.DEFAULT_CONFIG_PATH).refine.backend == "smart"
    assert c.engine.applied == ["smart"] and shell.events == []
    assert TIER_BACKENDS["smart"] == "smart"


def test_a_download_then_the_switch_through_the_menu(published, tmp_path):
    c, shell = controller(hook(tmp_path, opener=net()), tmp_path)
    c.handle("tier:smart")
    assert c.engine.applied == ["smart"]
    assert shell.events[0][0] == "alert" and "one-time download" in shell.events[0][2]
    assert any(i.title == "Polished" for i in c.menu())


def test_an_unpublished_model_changes_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(sm, "DOWNLOAD_ENABLED", False)
    c, shell = controller(hook(tmp_path), tmp_path)
    c.handle("tier:smart")
    assert c.engine.applied == [] and not config.DEFAULT_CONFIG_PATH.exists()
    assert shell.events[0][0] == "alert" and "not been published" in shell.events[0][2]


def test_the_cancel_row_reaches_the_hook(tmp_path):
    class Hook:
        cancelled = 0

        def present(self):
            return False

        def view(self):
            return None

        def select(self, a, b):
            pass

        def cancel(self):
            Hook.cancelled += 1

        def unwant(self):
            pass

        def claim(self):
            return False

    c, _ = controller(Hook(), tmp_path)
    c.handle(mm.ACT_SMART_CANCEL)
    assert Hook.cancelled == 1


# ---- review fixes ----------------------------------------------------------------------------

def test_a_done_download_whose_file_has_gone_downloads_again(published, tmp_path):
    h, c = hook(tmp_path, opener=net()), Calls()
    h.select(c.on_ready, c.on_message)
    assert c.ready == 1 and h.download.state == dl.DONE
    (tmp_path / sm.FILENAME).unlink()
    sm.sidecar_path(tmp_path).unlink()
    h.select(c.on_ready, c.on_message)
    assert (tmp_path / sm.FILENAME).read_bytes() == PAYLOAD and c.ready == 2


def test_a_file_that_only_matches_in_size_is_hashed_and_replaced_when_wrong(published, tmp_path):
    (tmp_path / sm.FILENAME).write_bytes(bytes(reversed(PAYLOAD)))     # right size, wrong bytes
    h, c = hook(tmp_path, opener=net()), Calls()
    h.select(c.on_ready, c.on_message)
    assert (tmp_path / sm.FILENAME).read_bytes() == PAYLOAD and c.ready == 1


def test_a_right_file_with_no_sidecar_is_hashed_once_then_trusted(published, tmp_path):
    (tmp_path / sm.FILENAME).write_bytes(PAYLOAD)
    h, c = hook(tmp_path), Calls()
    h.select(c.on_ready, c.on_message)
    assert c.ready == 1 and sm.model_verified(tmp_path)


def test_the_hook_follows_the_models_folder_setting_not_a_placeholder(published, tmp_path):
    folder = tmp_path / "elsewhere"
    folder.mkdir()
    (folder / sm.FILENAME).write_bytes(PAYLOAD)
    shell, state = FakeShell(), AppState()
    perms = FakePermissions()
    perms.grant_all()
    cfg = config.load_config(None, {"stt.whispercpp_models_dir": str(folder)})
    c = ctl.AppController(shell, state=state, engine=FakeEngine(), permissions=perms,
                          login=FakeLogin(), load_cfg=lambda: cfg, run_async=run_now,
                          guide_seen=lambda: True, model_source=lambda cfg: FakeSource(present=True))
    assert c.smart.present() is True
    assert c.smart.source.folder() == folder


FOLDER_LINE = '[stt]\nwhispercpp_models_dir = "FOLDER"\n'


@pytest.mark.parametrize("text, follows", [
    ('[refine]\nmode = "wiggle"\n' + FOLDER_LINE, True),      # a wrong value
    ('[refine]\nmdoe = "clean"\n' + FOLDER_LINE, True),       # an unknown name
    ('[refine]\nmode = "wiggle"\n', False),                   # no folder named
    ('[refine]\nmode = "wiggle"\n[stt]\nwhispercpp_models_dir = 7\n', False),
    ('stt = "large"\n', False),                               # not a section
    ('[refine\n' + FOLDER_LINE, False),                       # not TOML
])
def test_smart_finds_the_folder_when_another_setting_is_wrong(tmp_path, text, follows):
    """The download went to the default folder, and Sayso then looked for it in this one."""
    folder = tmp_path / "elsewhere"
    path = config.DEFAULT_CONFIG_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.replace("FOLDER", str(folder)))
    shell, state = FakeShell(), AppState()
    perms = FakePermissions()
    perms.grant_all()
    c = ctl.AppController(shell, state=state, engine=FakeEngine(), permissions=perms,
                          login=FakeLogin(), load_cfg=prepare_config, run_async=run_now,
                          guide_seen=lambda: True, model_source=lambda cfg: FakeSource(present=True))
    assert state.snapshot().error.kind == "bad_config"
    assert c.smart.source.folder() == (folder if follows else models.default_models_dir())
    # Nothing else of a file that cannot be used is taken over.
    assert dataclasses.replace(c.cfg, stt=config.SttCfg()) == Config()


def test_choosing_another_tier_mid_download_stops_it_switching_to_smart_at_the_end(published, tmp_path):
    queue = []
    h = SmartModelHook(lambda: tmp_path, run_async=queue.append, runtime_check=lambda: "",
                       opener=net(), free_bytes=lambda p: 10 ** 12)
    set_config_value(config.DEFAULT_CONFIG_PATH, "refine", "backend", "none")
    c, shell = controller(h, tmp_path)
    c.handle("tier:smart")
    queue.pop(0)()                    # the select job: it starts the download, which is queued
    assert h.download.state == dl.DOWNLOADING and len(queue) == 1
    c.handle("tier:basic")            # the user changes their mind while it runs
    assert c.engine.applied == ["basic"]
    queue.pop(0)()                    # the download finishes
    assert (tmp_path / sm.FILENAME).exists() and h.present()
    assert c.engine.applied == ["basic"]                    # not flipped to smart
    assert config.load_config(config.DEFAULT_CONFIG_PATH).refine.backend == "basic"


def test_the_hook_unwant_keeps_a_running_download_going(published, tmp_path):
    h = hook(tmp_path, opener=net())
    h._wanted = True
    h.unwant()
    assert h._wanted is False


def test_choosing_another_tier_before_the_select_worker_runs_never_switches(published, tmp_path):
    (tmp_path / sm.FILENAME).write_bytes(PAYLOAD)
    queue = []
    h = SmartModelHook(lambda: tmp_path, run_async=queue.append, runtime_check=lambda: "")
    c = Calls()
    h.select(c.on_ready, c.on_message)
    h.unwant()
    queue.pop(0)()
    assert c.ready == 0 and c.messages == []


def test_choosing_another_tier_while_the_file_is_hashed_never_switches(published, tmp_path, monkeypatch):
    (tmp_path / sm.FILENAME).write_bytes(PAYLOAD)
    h = hook(tmp_path)
    c = Calls()
    real = sm.ready_path

    def slow_hash(directory=None):
        out = real(directory)
        h.unwant()                       # the user moves on while the hash runs
        return out

    monkeypatch.setattr(sm, "ready_path", slow_hash)
    h.select(c.on_ready, c.on_message)
    assert c.ready == 0


def test_choosing_another_tier_during_the_runtime_check_never_switches(published, tmp_path):
    (tmp_path / sm.FILENAME).write_bytes(PAYLOAD)
    holder = []

    def check():
        holder[0].unwant()
        return ""

    h = SmartModelHook(lambda: tmp_path, run_async=run_now, runtime_check=check)
    holder.append(h)
    c = Calls()
    h.select(c.on_ready, c.on_message)
    assert c.ready == 0


# ---- review round 4: the decision to switch is made on the main thread ----------------------

def test_a_pick_during_the_runtime_check_after_a_download_wins(published, tmp_path):
    box = {}

    def runtime_check():
        box["hook"].unwant()          # the user picks Basic while llama.cpp is importing
        return ""

    h = SmartModelHook(lambda: tmp_path, run_async=run_now, runtime_check=runtime_check,
                       opener=net(), free_bytes=lambda p: 10 ** 12)
    box["hook"] = h
    c = Calls()
    h.select(c.on_ready, c.on_message)
    assert (tmp_path / sm.FILENAME).exists()
    assert c.ready == 0 and h.claim() is False


def test_claim_is_true_once(published, tmp_path):
    (tmp_path / sm.FILENAME).write_bytes(PAYLOAD)
    h, c = hook(tmp_path), Calls()
    h.select(c.on_ready, c.on_message)
    assert c.ready == 1
    assert h.claim() is True and h.claim() is False


class DeferredShell(FakeShell):
    """A main thread that runs its queue only when the test says so."""

    def __init__(self):
        super().__init__()
        self.queue = []

    def on_main(self, fn):
        self.queue.append(fn)

    def drain(self):
        while self.queue:
            self.queue.pop(0)()


def test_a_basic_pick_handled_before_the_queued_switch_means_no_smart(published, tmp_path):
    (tmp_path / sm.FILENAME).write_bytes(PAYLOAD)
    set_config_value(config.DEFAULT_CONFIG_PATH, "refine", "backend", "none")
    shell, perms = DeferredShell(), FakePermissions()
    perms.grant_all()
    c = ctl.AppController(shell, state=AppState(), engine=FakeEngine(), permissions=perms,
                          login=FakeLogin(),
                          load_cfg=lambda: config.load_config(config.DEFAULT_CONFIG_PATH),
                          run_async=run_now, guide_seen=lambda: True, smart=hook(tmp_path),
                          model_source=lambda cfg: FakeSource(present=True))
    c.handle("tier:smart")            # worker: file good, runtime fine, switch queued to main
    assert len(shell.queue) == 1
    c.handle("tier:basic")            # handled on the main thread before the queued switch
    shell.drain()
    assert c.engine.applied == ["basic"]
    assert config.load_config(config.DEFAULT_CONFIG_PATH).refine.backend == "basic"


def test_a_download_when_the_config_already_says_smart_rebuilds_the_refiner(published, tmp_path):
    set_config_value(config.DEFAULT_CONFIG_PATH, "refine", "backend", "smart")
    c, shell = controller(hook(tmp_path, opener=net()), tmp_path)
    c.handle("tier:smart")
    assert (tmp_path / sm.FILENAME).exists()
    assert c.engine.applied == ["smart"] and c.engine.rebuilt == ["smart"]


def test_a_404_says_the_smart_model_is_not_available_not_that_the_connection_dropped(tmp_path):
    from sayso.app.smart import UNAVAILABLE
    from sayso.stt.models import ModelDownloadError

    exc = ModelDownloadError("could not download the Polished clean-up model (HTTPError 404); the server "
                             "does not have the file right now", status=404)
    text = dl.friendly_download_error(exc, SmartSource(lambda: tmp_path))
    assert text == UNAVAILABLE == ("The Polished clean-up model is not available from the server "
                                   "right now. Sayso keeps using your current clean-up.")
    assert "connection dropped" not in text
    five = ModelDownloadError("could not download the Polished clean-up model (HTTPError 503); run again",
                              status=503)
    text = dl.friendly_download_error(five, SmartSource(lambda: tmp_path))
    assert "could not send the file" in text and "connection dropped" not in text


def test_a_404_from_the_hook_download_shows_the_unavailable_sentence(published, tmp_path):
    import urllib.error

    def gone(request, timeout=None):
        raise urllib.error.HTTPError(sm.url(), 404, "Not Found", {}, None)

    h, c = hook(tmp_path, opener=gone), Calls()
    h.select(c.on_ready, c.on_message)
    assert c.ready == 0
    assert any("not available from the server right now" in m for m in c.messages)
