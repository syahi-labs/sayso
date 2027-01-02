"""Transcribe Again behind the window: a recording of the history read once more (again.py), the line
it adds and the recording two lines share (history.py), and the engine that starts and ends it. Real
history files, a real Session and a real Engine; speech and clean-up are stand-ins."""
import contextlib
import dataclasses
import errno
import gc
import http.server
import json
import os
import ssl
import threading
import time
import urllib.error
import wave

import numpy as np
import pytest
from fakes import FakeInjector, FakeRefiner, FakeTranscriber, build, with_own_server
from test_openai_refiner import RawServer
from test_smart_refiner import FakeLlama, refiner as smart

from sayso import again, cli, connect, session as session_module, status
from sayso.app.engine import Engine
from sayso.app.home.history_view import read_dictations
from sayso.app.state import AppState
from sayso.config import Config
from sayso.history import RECORDING_STAYED, SECONDS_PER_DAY, History, line_id
from sayso.names import NameCorrector
from sayso.refine.base import RefineResult
from sayso.refine.openai_refiner import OpenAIRefiner
from sayso.session import IDLE, PROCESSING, RECORDING
from sayso.stt.base import DecodeAborted, Transcript
from sayso.stt.remote import RemoteTranscriber
from sayso.stt.whisper_local import WhisperLocalTranscriber


class Speech(FakeTranscriber):
    """Speech that can be told to stop, as whisper.cpp and a server can: `stoppable` hands out a
    reader over the same model. `during` runs in the middle of the reading."""

    def __init__(self, text="um we meet tomorrow", **kw):
        super().__init__(text, **kw)
        self.during, self.error, self.heard = (lambda: None), None, []

    def stoppable(self, stop):
        return Reader(self, stop)


class Reader:
    name, last_reason = "fake-stt", ""

    def __init__(self, speech, stop):
        self.speech, self.stop = speech, stop

    def transcribe(self, audio, sr, language):
        if self.stop():
            raise DecodeAborted()
        self.speech.during()
        if self.stop():
            raise DecodeAborted()
        if self.speech.error is not None:
            raise self.speech.error
        self.speech.heard.append((len(audio), sr, language))
        return Transcript(self.speech.text, "hi", len(audio) / sr, self.name)


class CleanUp(FakeRefiner):
    """Clean-up that can be told to stop, as the model on this Mac: it then gives up, and what it
    returns looks like any other time it could not help."""
    takes_stop = True

    def __init__(self, out="We meet tomorrow."):
        super().__init__(out)
        self.during, self.said_stop = (lambda: None), None

    def refine(self, text, mode, stop=None):
        self.modes.append(mode)
        self.during()
        self.said_stop = stop()
        if self.said_stop:
            return RefineResult(text, True, "stopped", self.name)
        return RefineResult(self.out, False, "", self.name)


class Mac:
    """A Mac with one saved dictation, `did`, and Sayso running."""

    def __init__(self, folder, cfg=None, **parts):
        self.path = folder / "data" / "history.jsonl"
        self.history = History(self.path, keep_audio_days=3)
        self.did = self.dictated("um we meat tomorrow", "We meat tomorrow.",
                                 ts="2026-12-23T10:15:00+05:30")
        self.speech, self.clean_up, self.records = Speech(), CleanUp(), []
        self.session, self.parts = build(cfg=cfg, **{
            "history": self.history, "transcriber": self.speech, "refiner": self.clean_up,
            "on_record": self.records.append, **parts})
        self.engine = Engine(AppState())
        self.engine.session = self.session

    def dictated(self, raw, refined, seconds=2.0, **fields):
        """One dictation in the history, with its recording. Returns its id."""
        rate = 48000   # a microphone's own; read again, it is 16,000
        tone = 0.2 * np.sin(np.arange(int(seconds * rate)) / 20.0).astype(np.float32)
        self.history.append({"status": "ok", "raw": raw, "refined": refined, "audio_s": seconds,
                             "mode": "clean", "audio_path": self.history.save_audio(tone, rate),
                             **fields})
        return line_id(self.lines()[-1])

    def lines(self):
        return [line for line in self.path.read_bytes().split(b"\n") if line.strip()]

    def recs(self):
        return [json.loads(line) for line in self.lines()]

    def recordings(self):
        return sorted(p.name for p in self.history.audio_dir.iterdir())

    def again(self, did=None):
        return self.engine.read_again(did or self.did, self.path)


@pytest.fixture
def mac(tmp_path):
    return Mac(tmp_path)


# ---- what comes out of it ------------------------------------------------------------------------

def test_the_new_text_is_one_more_line_and_the_old_line_and_the_recording_stay(mac):
    before, [name] = mac.path.read_bytes(), mac.recordings()
    recording = mac.history.audio_dir / name
    sound, made = recording.read_bytes(), recording.stat().st_mtime_ns
    assert mac.again() == again.DONE
    assert mac.path.read_bytes().startswith(before)
    old, new = mac.recs()
    assert new["status"] == "again" and new["refined"] == "We meet tomorrow."
    assert new["raw"] == "um we meet tomorrow" and new["audio_path"] == old["audio_path"]
    assert new["ts"] and new["audio_s"] == 2.0 and new["mode"] == "clean"
    assert mac.recordings() == [name] and recording.read_bytes() == sound
    assert recording.stat().st_mtime_ns == made   # its three days are counted from then


def test_a_recording_the_microphone_cut_short_says_so_in_its_new_text_too(mac):
    did = mac.dictated("um we meat", "We meat.", interrupted="more")
    assert mac.again(did) == again.DONE
    assert mac.recs()[-1]["interrupted"] == "more"
    assert mac.again() == again.DONE   # and one that was not says nothing
    assert "interrupted" not in mac.recs()[-1]


def test_nothing_is_pasted_copied_played_or_reported(mac):
    injector, sounds = mac.parts["injector"], mac.parts["sounds"]
    assert mac.again() == again.DONE
    assert injector.texts == injector.copied == injector.kept == []
    assert sounds.events == [] and mac.records == []
    new = mac.recs()[-1]
    assert new["injected"] is False and "inject" not in new["latency_ms"]
    assert "stt" in new["latency_ms"]
    assert mac.session.state == IDLE


def test_the_last_dictation_stays_the_last_one(mac):
    """Copy and Paste Last Transcript, and `sayso last`, read it from the history file."""
    assert mac.again() == again.DONE
    assert mac.history.last_ok(with_text=True)["refined"] == "We meat tomorrow."


@pytest.mark.parametrize("code", status.REFUSED)
def test_one_that_macos_did_not_let_sayso_paste_is_read_again_and_stays_the_last_one(mac, code):
    did = mac.dictated("um call the office", "Call the office.", injected=False, code=code)
    assert mac.again(did) == again.DONE
    new = mac.recs()[-1]
    assert new["status"] == "again" and "code" not in new
    assert mac.history.last_ok(with_text=True)["refined"] == "Call the office."


def test_it_is_read_with_the_language_the_dictionary_and_the_clean_up_of_today(tmp_path):
    words = tmp_path / "vocabulary.txt"
    words.write_text("@Meera Iyer = mira ayer\n", encoding="utf-8")
    cfg = with_own_server(Config())
    cfg = dataclasses.replace(cfg, stt=dataclasses.replace(cfg.stt, language="en"))
    mac = Mac(tmp_path, cfg=cfg, names=NameCorrector.from_path(words))
    mac.clean_up.out = "Call mira ayer."
    assert mac.again() == again.DONE
    assert mac.speech.heard == [(32000, 16000, "en")]     # two seconds
    new = mac.recs()[-1]
    assert new["refined"] == "Call Meera Iyer." and new["names_corrected"] == 1
    assert new["refine_backend"] == "fake-ref"


@pytest.mark.parametrize("apps, was, now", [
    ((), "formal", "clean"),                          # that app has no style of its own any more
    ((("com.kavyalabs.mail", "formal"),), "formal", "formal"),
    ((("com.kavyalabs.mail", "formal"),), "english", "clean"),
    ((), None, "clean"),                              # an old line that says no style
])
def test_an_apps_own_style_is_kept_while_an_app_has_it_and_else_the_default_counts(
        tmp_path, apps, was, now):
    cfg = with_own_server(Config())
    mac = Mac(tmp_path, cfg=dataclasses.replace(cfg, refine=dataclasses.replace(
        cfg.refine, apps=apps, mode="clean")))
    did = mac.dictated("hello there", "Hello there.", mode=was)
    assert mac.again(did) == again.DONE
    assert mac.clean_up.modes == [now] and mac.recs()[-1]["mode"] == now


def test_a_second_reading_can_be_read_again_too(mac):
    assert mac.again() == again.DONE
    assert mac.again(line_id(mac.lines()[-1])) == again.DONE
    assert [r["status"] for r in mac.recs()] == ["ok", "again", "again"]
    assert len({r["audio_path"] for r in mac.recs()}) == 1


def test_a_server_of_the_persons_own_gets_the_recording_and_nobody_else(tmp_path, monkeypatch):
    """Over a real connection to a server on this Mac: the request is the one a dictation makes."""
    asked = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            headers = {k: v for k, v in self.headers.items() if k != "Content-Type"}
            asked.append((self.path, headers, self.rfile.read(int(self.headers["Content-Length"]))))
            answer = json.dumps({"text": "um we meet tomorrow", "language": "hi"}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(answer)))
            self.end_headers()
            self.wfile.write(answer)

        def log_message(self, *args):
            pass

    # The random line between the parts of a request, the same in both.
    monkeypatch.setattr("sayso.stt.remote.secrets.token_hex", lambda size: "b" * 2 * size)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        speech = RemoteTranscriber(f"http://127.0.0.1:{server.server_address[1]}", 5.0, "", 5)
        mac = Mac(tmp_path, transcriber=speech)
        assert mac.again() == again.DONE
        [name] = mac.recordings()
        audio, rate = cli.read_wav(mac.history.audio_dir / name)
        speech.transcribe(audio, rate, "hi", mode="clean")
    finally:
        server.shutdown()
        server.server_close()
    second, dictation = asked
    assert second == dictation and second[0] == "/v1/audio/transcriptions"
    new = mac.recs()[-1]
    assert (new["raw"], new["refined"]) == ("um we meet tomorrow", "We meet tomorrow.")
    assert new["stt_backend"] == "remote"


def test_it_is_read_at_its_own_speed_whatever_rate_is_set_for_the_microphone(tmp_path):
    cfg = with_own_server(Config())
    mac = Mac(tmp_path, cfg=dataclasses.replace(cfg, audio=dataclasses.replace(
        cfg.audio, sample_rate=48000)))
    assert mac.again() == again.DONE
    assert [heard[:2] for heard in mac.speech.heard] == [(32000, 16000)]     # two seconds
    assert mac.recs()[-1]["audio_s"] == 2.0


def test_transcribe_while_talking_has_nothing_to_do_with_it(tmp_path, monkeypatch):
    cfg = with_own_server(Config())
    mac = Mac(tmp_path, cfg=dataclasses.replace(cfg, stt=dataclasses.replace(
        cfg.stt, transcribe_while_talking=True)))
    asked = []
    monkeypatch.setattr(session_module, "make_live", lambda cfg, stt: asked.append(cfg))
    assert mac.again() == again.DONE
    assert [cfg.stt.transcribe_while_talking for cfg in asked] == [False]


# ---- a dictation goes first ----------------------------------------------------------------------

def start_dictation(mac):
    mac.session.state = RECORDING


@pytest.mark.parametrize("where", ["speech", "clean-up", "writing"])
def test_a_dictation_ends_it_wherever_it_is_and_the_history_stays_as_it_was(mac, where, capsys,
                                                                            monkeypatch):
    if where == "speech":
        mac.speech.during = lambda: start_dictation(mac)
    elif where == "clean-up":
        mac.clean_up.during = lambda: start_dictation(mac)
    else:
        real = History.append_again

        def late(self, *args):
            start_dictation(mac)
            return real(self, *args)

        monkeypatch.setattr(History, "append_again", late)
    before = mac.path.read_bytes()
    assert mac.again() == again.DICTATION
    assert mac.path.read_bytes() == before and len(mac.recordings()) == 1
    assert mac.parts["injector"].texts == [] and mac.records == []
    assert capsys.readouterr().err == ""   # nothing failed
    if where == "clean-up":
        assert mac.clean_up.said_stop is True


def test_a_dictation_that_is_over_before_the_next_look_still_ends_it(mac):
    """A tap or an Esc is over in a moment. The speech was told to stop: what it has is a piece."""
    def tap():
        mac.session.state = RECORDING
        assert mac.engine._turn.over()   # the speech asks
        mac.session.state = IDLE

    mac.speech.during = tap
    assert mac.again() == again.DICTATION and len(mac.lines()) == 1


def test_a_dictation_ends_the_real_clean_up_on_this_mac_at_its_next_word(tmp_path):
    written = []

    def write(word):
        written.append(word)
        if word == 1:
            start_dictation(mac)

    model = FakeLlama(pieces=["We ", "meet ", "to", "morrow."], on_piece=write)
    mac = Mac(tmp_path, refiner=smart(model))
    assert mac.again() == again.DICTATION and len(mac.lines()) == 1
    assert written == [0, 1] and model.closed_streams == 1


def test_a_dictation_ends_the_real_clean_up_on_a_server_at_once(tmp_path):
    alone = threading.Event()

    def work(conn):
        start_dictation(mac)
        conn.settimeout(20)
        if conn.recv(1) == b"":   # nobody listens any more
            alone.set()

    server = RawServer(work)
    mac = Mac(tmp_path, refiner=OpenAIRefiner("m", server.url, 20.0))
    try:
        begun = time.monotonic()
        assert mac.again() == again.DICTATION and time.monotonic() - begun < 5
        assert alone.wait(5) and len(mac.lines()) == 1
    finally:
        server.close()


@pytest.mark.parametrize("far, scheme", [("at work", "http"), ("in its answer", "http"),
                                         ("in its refusal", "http"), ("at work", "https")])
def test_a_server_that_takes_one_at_a_time_is_free_for_the_dictation_at_once(tmp_path, monkeypatch,
                                                                             request, far, scheme):
    """It stops when nobody listens any more, so Sayso has to hang up."""
    at_work, noticed, result = threading.Event(), [], []
    answer = json.dumps({"text": "um we meet tomorrow", "language": "hi"}).encode()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            first = not at_work.is_set()
            if first and far == "at work":
                self.work()
            self.send_response(503 if first and far == "in its refusal" else 200)
            self.send_header("Content-Length", str(len(answer)))
            self.end_headers()
            if first and far in ("in its answer", "in its refusal"):
                self.work()
            self.wfile.write(answer)

        def work(self):
            at_work.set()
            self.connection.settimeout(20)
            noticed.append(self.connection.recv(1) == b"")

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    server.handle_error = lambda *args: None      # its answer to somebody who has hung up
    if scheme == "https":
        known = request.getfixturevalue("server_nobody_vouches_for").certificate
        monkeypatch.setenv("SSL_CERT_FILE", known)
        monkeypatch.setattr(connect, "_straight", connect._straight.__wrapped__)
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(known, tmp_path / "key.pem")
        server.socket = context.wrap_socket(server.socket, server_side=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        speech = RemoteTranscriber(f"{scheme}://localhost:{server.server_address[1]}", 30.0, "", 5)
        mac = Mac(tmp_path, transcriber=speech)
        reading = threading.Thread(target=lambda: result.append(mac.again()), daemon=True)
        reading.start()
        wait_for(at_work)
        if far == "in its refusal":
            time.sleep(0.3)   # by now it waits for the reason
        start_dictation(mac)
        begun = time.monotonic()
        text = speech.transcribe(np.zeros(16000, np.float32), 16000, "hi").text
        assert text == "um we meet tomorrow" and time.monotonic() - begun < 5
        reading.join(5)
    finally:
        server.shutdown()
        server.server_close()
    assert result == [again.DICTATION] and noticed == [True] and len(mac.lines()) == 1


@pytest.mark.parametrize("state", [RECORDING, PROCESSING])
def test_none_starts_while_a_dictation_is_recorded_or_worked_on(mac, state):
    mac.session.state = state
    assert mac.again() == again.DICTATION
    assert mac.speech.heard == [] and len(mac.lines()) == 1


def test_the_history_is_not_touched_before_the_text_is_there(mac):
    """So a crash in the middle leaves it as it was."""
    before, seen = mac.path.read_bytes(), []
    mac.speech.during = lambda: seen.append(mac.path.read_bytes())
    mac.clean_up.during = lambda: seen.append(mac.path.read_bytes())
    assert mac.again() == again.DONE
    assert seen == [before, before]


# ---- what else ends it ---------------------------------------------------------------------------

def test_a_dictation_that_is_deleted_meanwhile_does_not_come_back(mac):
    mac.speech.during = lambda: History(mac.path).remove(mac.did)
    assert mac.again() == again.ENTRY_GONE
    assert mac.lines() == [] and mac.recordings() == []


def test_a_history_that_is_wiped_meanwhile_stays_wiped(mac):
    mac.speech.during = lambda: History(mac.path).wipe()
    assert mac.again() == again.ENTRY_GONE
    assert not mac.path.exists() and not mac.history.audio_dir.exists()


def test_history_turned_off_meanwhile_gets_no_new_line(mac):
    def off():
        mac.session.history.enabled = False

    mac.speech.during = off
    assert mac.again() == again.HISTORY_OFF and len(mac.lines()) == 1


def test_it_ends_with_the_session_whose_speech_it_uses(mac):
    def end():
        mac.engine.session = None   # the listener ended by itself

    mac.speech.during = end
    assert mac.again() == again.NOT_READY and len(mac.lines()) == 1


def test_the_window_can_end_the_reading_of_one_dictation(mac):
    """Delete, on the row that is being read."""
    mac.speech.during = lambda: mac.engine.stop_reading("0" * 64)
    assert mac.again() == again.DONE            # another row was deleted
    mac.speech.during = lambda: mac.engine.stop_reading(mac.did)
    assert mac.again() == again.ENTRY_GONE and len(mac.lines()) == 2
    mac.speech.during = lambda: mac.engine.stop_reading()   # Delete All History
    assert mac.again() == again.ENTRY_GONE and len(mac.lines()) == 2
    mac.engine.stop_reading()                   # none is under way


def test_the_first_reason_is_the_one_that_is_said(mac):
    """Delete, and then a press of the key: "Stopped, because you started to dictate" would be about
    a dictation that is gone."""
    def delete_and_press():
        mac.engine.stop_reading(mac.did)
        start_dictation(mac)

    mac.speech.during = delete_and_press
    assert mac.again() == again.ENTRY_GONE


def wait_for(event):
    assert event.wait(10), "it never got there"


def test_one_at_a_time(mac):
    inside, go_on, first = threading.Event(), threading.Event(), []

    def during():
        inside.set()
        wait_for(go_on)

    mac.speech.during = during
    worker = threading.Thread(target=lambda: first.append(mac.again()), daemon=True)
    worker.start()
    wait_for(inside)
    assert mac.again() == again.BUSY
    go_on.set()
    worker.join(10)
    assert first == [again.DONE] and len(mac.lines()) == 2
    mac.speech.during = lambda: None
    assert mac.again() == again.DONE            # the next one can start


def test_an_error_that_nobody_expected_keeps_no_later_click_out(mac, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(again, "read", lambda *args: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            mac.again()
    assert mac.again() == again.DONE


def test_quitting_ends_it_and_waits_until_the_model_is_let_go(mac, monkeypatch):
    armed, waits_for_it = threading.Event(), []

    def force_exit_after(*args, still_working, **kw):
        waits_for_it.append(still_working)
        armed.set()

    monkeypatch.setattr(cli, "force_exit_after", force_exit_after)
    inside, result = threading.Event(), []

    def during():
        inside.set()
        deadline = time.monotonic() + 10
        while not mac.engine._turn.over() and time.monotonic() < deadline:
            time.sleep(0.005)
        time.sleep(0.1)   # the encoder pass under way
        wait_for(armed)   # the exit that comes after three seconds, whatever else hangs
        result.append(waits_for_it[0]())

    mac.speech.during = during
    threading.Thread(target=lambda: result.append(mac.again()), daemon=True).start()
    wait_for(inside)
    begun = time.monotonic()
    mac.engine.stop()
    assert mac.engine._turn is None
    assert time.monotonic() - begun < 5      # no longer than that takes
    [still_working] = waits_for_it
    assert result.pop(0) is True and still_working() is False
    assert len(mac.lines()) == 1
    deadline = time.monotonic() + 10
    while not result and time.monotonic() < deadline:
        time.sleep(0.005)
    assert result == [again.NOT_READY]


@pytest.mark.parametrize("step", ["force_exit_after", "shutdown"])
def test_a_click_while_sayso_quits_begins_none(mac, monkeypatch, step):
    """The window stays until the app has ended, and a headset can take a moment to close."""
    clicked = []
    monkeypatch.setattr(cli, step, lambda *args, **kw: clicked.append(mac.again()))
    mac.engine.stop()
    assert clicked == [again.NOT_READY]
    assert mac.speech.heard == [] and len(mac.lines()) == 1


# ---- when there is no new text -------------------------------------------------------------------

@pytest.mark.parametrize("heard, cleaned", [("", "x"), ("  ", "x"), ("um", "")])
def test_a_recording_without_words_adds_nothing(mac, heard, cleaned):
    mac.speech.text, mac.clean_up.out = heard, cleaned
    assert mac.again() == again.NO_WORDS and len(mac.lines()) == 1


def test_an_error_adds_nothing_and_shows_on_no_status_line(mac, capsys):
    mac.speech.error = RuntimeError("Metal went away: um we meet")
    assert mac.again() == again.FAILED
    assert len(mac.lines()) == 1 and mac.records == [] and mac.parts["sounds"].events == []
    # Its kind is in the log, for a report. What an error says can have a text in it.
    assert capsys.readouterr().err == "transcribe again: RuntimeError\n"


@pytest.mark.parametrize("code, limit_s", [(401, 20.0), (413, 20.0), (500, 20.0), (503, 0.5)])
def test_a_refusal_that_never_comes_to_its_end_is_one_at_once(tmp_path, code, limit_s):
    """The button would say "Transcribing…" until the time limit. What a 503 means is in its body,
    so that one is waited for."""
    over = threading.Event()

    def refuse(conn):
        conn.sendall(f"HTTP/1.1 {code} No\r\nContent-Length: 500\r\n\r\n".encode())
        over.wait(30)

    server = RawServer(refuse)
    mac = Mac(tmp_path, transcriber=RemoteTranscriber(f"http://127.0.0.1:{server.port}", limit_s,
                                                      "", 5))
    try:
        begun = time.monotonic()
        assert mac.again() == again.NO_ANSWER and len(mac.lines()) == 1
        took = time.monotonic() - begun
        assert took < 10 and (took >= limit_s) == (code == 503)
    finally:
        over.set()
        server.close()


def test_a_server_that_does_not_answer_has_a_word_of_its_own(mac, monkeypatch):
    monkeypatch.setattr(Reader, "name", "remote")
    mac.speech.error = urllib.error.URLError("refused")
    assert mac.again() == again.NO_ANSWER and len(mac.lines()) == 1
    mac.speech.error, mac.clean_up.during = None, lambda: 1 / 0
    assert mac.again() == again.FAILED       # it did answer


def test_a_recording_that_is_gone_or_cannot_be_read(mac):
    recording = mac.history.audio_dir / mac.recordings()[0]
    sound = recording.read_bytes()
    recording.write_bytes(b"RIFF")
    assert mac.again() == again.FAILED
    with wave.open(str(recording), "wb") as w:      # not one of Sayso's: 8 bits
        w.setnchannels(1), w.setsampwidth(1), w.setframerate(16000)
        w.writeframes(b"\x80" * 16000)
    assert mac.again() == again.FAILED
    recording.unlink()
    assert mac.again() == again.NO_RECORDING
    elsewhere = mac.path.parent / "elsewhere.wav"
    elsewhere.write_bytes(sound)
    recording.symlink_to(elsewhere)                 # a link is never followed
    assert mac.again() == again.NO_RECORDING
    assert mac.speech.heard == [] and len(mac.lines()) == 1


@pytest.mark.parametrize("path", ["../secret.wav", "recordings/../secret.wav", "/etc/hosts",
                                  "other/20261223T101500-abc123.wav", "recordings/notes.wav",
                                  7, None])
def test_only_a_recording_of_ours_is_read(mac, path):
    (mac.path.parent / "secret.wav").write_bytes(b"RIFF")
    did = mac.dictated("x", "X.", audio_path=path)
    assert mac.again(did) == again.NO_RECORDING


def test_a_dictation_that_is_not_in_the_history(mac):
    assert mac.again("0" * 64) == again.ENTRY_GONE


@pytest.mark.parametrize("number, outcome", [(errno.ENOSPC, again.DISK_FULL),
                                             (errno.EACCES, again.NOT_SAVED)])
def test_a_line_that_cannot_be_written_is_said_and_costs_nothing(mac, monkeypatch, number, outcome):
    def fail(self, *args):
        raise OSError(number, os.strerror(number))

    monkeypatch.setattr(History, "append_again", fail)
    assert mac.again() == outcome and len(mac.lines()) == 1


def test_without_a_session_nothing_is_read(mac):
    mac.engine.session = None
    assert mac.again() == again.NOT_READY


# ---- where it is possible ------------------------------------------------------------------------

def test_speech_that_cannot_be_stopped_part_way_reads_nothing_again(mac):
    """faster-whisper decodes a piece to its end. A dictation would have to wait for it."""
    local = WhisperLocalTranscriber("small", "int8", "", 1, model_factory=lambda *a: 1 / 0)
    assert not again.possible(Config(), local)
    mac.session.transcriber = local
    assert mac.again() == again.NOT_READY and len(mac.lines()) == 1


@pytest.mark.parametrize("backend, possible", [("auto", True), ("whispercpp", True),
                                               ("remote", True), ("whisper", False)])
def test_before_a_session_is_there_the_settings_say_it(backend, possible):
    cfg = Config()
    cfg = dataclasses.replace(cfg, stt=dataclasses.replace(cfg.stt, backend=backend))
    assert again.possible(cfg) is possible


def test_both_kinds_of_speech_that_can_stop_say_so():
    from sayso.stt.remote import RemoteTranscriber
    from sayso.stt.whispercpp import WhisperCppTranscriber

    remote = RemoteTranscriber("https://speech.kavyalabs.example", 6.0, "", 1)
    local = WhisperCppTranscriber("small", "", 1, model_factory=lambda *a: 1 / 0)
    assert again.possible(Config(), remote) and again.possible(Config(), local)


# ---- one recording, two lines --------------------------------------------------------------------

@pytest.mark.parametrize("order", [(0, 1, 2), (2, 1, 0), (1, 0, 2), (0, 2, 1)])
def test_the_recording_goes_with_the_last_line_that_names_it(mac, order):
    assert mac.again() == again.DONE and mac.again() == again.DONE
    ids, [name] = [line_id(line) for line in mac.lines()], mac.recordings()
    for count, index in enumerate(order, start=1):
        assert History(mac.path).remove(ids[index]) is True
        assert mac.recordings() == ([name] if count < 3 else [])
    assert mac.lines() == []


def test_a_recording_that_stays_for_the_other_line_is_no_failure(mac, monkeypatch):
    """`RECORDING_STAYED` is for a recording that nobody names any more and could not be deleted."""
    assert mac.again() == again.DONE
    monkeypatch.setattr(History, "remove_recording", lambda self, rel: False)
    first, second = [line_id(line) for line in mac.lines()]
    assert History(mac.path).remove(first) is True
    assert History(mac.path).remove(second) == RECORDING_STAYED


def test_a_text_that_quotes_the_name_of_a_recording_does_not_keep_it(mac):
    name = mac.recs()[0]["audio_path"]
    mac.dictated("delete that", f"Delete {name} please.")
    assert History(mac.path).remove(mac.did) is True
    assert len(mac.recordings()) == 1 and f"recordings/{mac.recordings()[0]}" != name


def test_the_other_lines_stay_as_they_are_byte_for_byte(mac):
    with open(mac.path, "ab") as f:
        f.write(b"{cut off\n")
    assert mac.again() == again.DONE
    first, broken, second = mac.lines()
    assert History(mac.path).remove(line_id(second)) is True
    assert mac.lines() == [first, broken]


def test_three_days_stay_three_days(mac):
    recording = mac.history.audio_dir / mac.recordings()[0]
    old = time.time() - 2.9 * SECONDS_PER_DAY
    os.utime(recording, (old, old))
    assert mac.again() == again.DONE
    assert mac.history.purge_audio() == 0
    assert mac.history.purge_audio(now=time.time() + 0.2 * SECONDS_PER_DAY) == 1
    assert len(mac.lines()) == 2 and mac.again() == again.NO_RECORDING


# ---- the line it adds ----------------------------------------------------------------------------

def test_nothing_is_written_without_the_lock(mac, monkeypatch):
    """A dictation is written without it. This must not be: only under the lock is it certain that
    the dictation was not deleted."""
    monkeypatch.setattr(History, "_flock", staticmethod(
        lambda fd, deadline: (_ for _ in ()).throw(BlockingIOError())))
    assert mac.again() == again.NOT_SAVED and len(mac.lines()) == 1


def test_a_lock_that_stays_taken_does_not_hold_the_button(mac, monkeypatch):
    """By another process that hangs. The button would say "Transcribing…" for as long."""
    monkeypatch.setattr("sayso.history.APPEND_LOCK_WAIT_S", 0.1)
    held, let_go, result = threading.Event(), threading.Event(), []

    def hang():
        with History(mac.path)._locked():
            held.set()
            let_go.wait(20)

    threading.Thread(target=hang, daemon=True).start()
    wait_for(held)
    reading = threading.Thread(target=lambda: result.append(mac.again()), daemon=True)
    reading.start()
    reading.join(5)
    let_go.set()
    assert result == [again.NOT_SAVED] and len(mac.lines()) == 1


def test_it_waits_for_a_delete_that_has_the_lock_and_then_sees_that_the_line_is_gone(mac):
    held, go_on, result = threading.Event(), threading.Event(), []

    def delete():
        other = History(mac.path)
        with other._locked() as got:
            assert got
            held.set()
            wait_for(go_on)
            other._replace(b"")

    threading.Thread(target=delete, daemon=True).start()
    wait_for(held)
    worker = threading.Thread(
        target=lambda: result.append(History(mac.path).append_again(mac.did, {}, lambda: False)),
        daemon=True)
    worker.start()
    time.sleep(0.05)
    assert result == []
    go_on.set()
    worker.join(10)
    assert result == [False] and mac.lines() == []


def fill_the_disk(monkeypatch, short=20, then=lambda: None):
    """The next line goes in up to its last `short` bytes, `then` happens, and the disk is full."""
    real = os.write

    def write(fd, data):
        if len(data) == short:
            then()
            raise OSError(28, "No space left on device")
        return real(fd, bytes(data)[:len(data) - short])

    monkeypatch.setattr(os, "write", write)


@pytest.mark.parametrize("line", ["read again", "dictated"])
def test_a_disk_that_fills_up_in_a_new_line_leaves_nothing_of_it(mac, monkeypatch, line):
    """No Delete and no pruning would find a piece of a line, and it has words in it."""
    before = mac.path.read_bytes()
    with monkeypatch.context() as m:
        fill_the_disk(m)
        if line == "read again":
            assert mac.again() == again.DISK_FULL
        else:
            with pytest.raises(OSError):
                mac.history.append({"status": "ok", "refined": "Call the office."})
    assert mac.path.read_bytes() == before
    mac.dictated("um call the office", "Call the office.")
    assert {d.text for d in read_dictations(mac.path)} == {"We meat tomorrow.", "Call the office."}


@pytest.mark.parametrize("held, short", [(True, 20), (True, 1), (False, 20)])
def test_a_piece_of_a_line_stays_when_a_dictation_could_go_with_it(mac, monkeypatch, held, short):
    """One that waited too long for the lock is written without it, so it can be behind the piece,
    also behind one that only lacks the end of its line."""
    theirs = b'\n{"status": "ok", "refined": "Call the office."}\n' if held else b""

    def somebody_else():
        with open(mac.path, "ab") as f:
            f.write(theirs)

    before = mac.path.read_bytes()
    with monkeypatch.context() as m:
        if not held:
            m.setattr(History, "_locked", lambda self, **kw: contextlib.nullcontext(False))
        fill_the_disk(m, short, somebody_else)
        with pytest.raises(OSError):
            mac.history.append({"status": "ok", "refined": "um we meet"})
    after = mac.path.read_bytes()
    assert after.startswith(before + b"{") and after.endswith(theirs)
    assert len(after) > len(before + theirs)


def test_a_last_line_that_was_cut_off_does_not_swallow_the_new_one(mac):
    with open(mac.path, "ab") as f:
        f.write(b'{"status": "ok", "ref')      # a full disk, a crash
    assert mac.again() == again.DONE
    assert json.loads(mac.lines()[-1])["status"] == "again" and len(mac.lines()) == 3


def test_the_file_stays_private(mac):
    assert mac.again() == again.DONE
    assert mac.path.stat().st_mode & 0o777 == 0o600


# ---- which recordings are there ------------------------------------------------------------------

def test_recordings_are_named_as_the_lines_name_them_and_only_ours_count(mac):
    [name] = mac.recordings()
    folder = mac.history.audio_dir
    (folder / "notes.wav").write_bytes(b"x")
    (folder / "20261223T101500-abc123.wav").symlink_to(folder / name)
    (folder / "20261223T101501-abc123.wav").mkdir()
    assert mac.history.recordings() == {f"recordings/{name}"}


def test_no_recordings_folder_or_one_that_is_a_link_has_none(mac, tmp_path):
    folder = mac.history.audio_dir
    folder.rename(tmp_path / "moved")
    assert mac.history.recordings() == frozenset()
    folder.symlink_to(tmp_path / "moved")
    assert mac.history.recordings() == frozenset()
    assert mac.again() == again.NO_RECORDING and mac.speech.heard == []


# ---- the whole way with the real clean-up --------------------------------------------------------

def test_with_the_light_clean_up_and_no_stand_in_for_it(tmp_path):
    from sayso.factories import make_refiner

    cfg = Config()
    mac = Mac(tmp_path, cfg=cfg, refiner=make_refiner(cfg), injector=FakeInjector())
    assert mac.again() == again.DONE
    new = mac.recs()[-1]
    assert new["refined"] == "We meet tomorrow." and new["refine_backend"] == "basic"


@pytest.mark.parametrize("busy_first", [False, True])
@pytest.mark.parametrize("code", [413, 503])
def test_a_server_that_refused_is_let_go_at_once(tmp_path, code, busy_first):
    """Not only when Python clears the refusal away: a server that takes one request at a time and
    waits on the open line has no time for the next dictation until then."""
    let_go = threading.Event()

    def refuse(conn):
        if busy_first and server.hits == 1:
            body = b'{"error": {"type": "server_busy"}}'
            conn.sendall(b"HTTP/1.1 503 No\r\nRetry-After: 0\r\n"
                         b"Content-Length: %d\r\n\r\n" % len(body) + body)
            return
        conn.sendall(f"HTTP/1.1 {code} No\r\nContent-Length: 500\r\n\r\n".encode())
        conn.settimeout(20)
        if conn.recv(1) == b"":
            let_go.set()

    server = RawServer(refuse)
    mac = Mac(tmp_path, transcriber=RemoteTranscriber(f"http://127.0.0.1:{server.port}", 0.5, "", 5))
    gc.disable()
    try:
        assert mac.again() == again.NO_ANSWER and let_go.wait(5)
    finally:
        gc.enable()
        server.close()


@pytest.mark.parametrize("code", [404, 502])
def test_a_server_is_let_go_after_each_question_whether_it_is_ready(tmp_path, code):
    """The same for /health, which a second reading asks while the server says that it is loading.
    One that takes one request at a time would never answer the next question."""
    let_go = threading.Event()

    def answer(conn):
        if server.hits == 1:   # the recording
            body = b'{"error": {"type": "server_loading"}}'
            conn.sendall(b"HTTP/1.1 503 No\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
            return
        conn.sendall(f"HTTP/1.1 {code} No\r\nContent-Length: 500\r\n\r\n".encode())
        conn.settimeout(20)
        if conn.recv(1) == b"":
            let_go.set()

    server = RawServer(answer)
    mac = Mac(tmp_path, transcriber=RemoteTranscriber(
        f"http://127.0.0.1:{server.port}", 0.5, "", 5, ready_wait_s=0.2, ready_poll_interval_s=0.05))
    gc.disable()
    try:
        assert mac.again() == again.NO_ANSWER and let_go.wait(5)
    finally:
        gc.enable()
        server.close()
