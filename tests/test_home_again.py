"""Transcribe Again in the Sayso window: which rows have the button, what a click does and says, and
what the entry it adds changes on the History page and what not. The reading itself is in
test_transcribe_again.py, how the rows look in test_home_window.py."""
import dataclasses
import json
from datetime import timedelta

import pytest
from test_home_actions import NOW, make, paths  # noqa: F401  (fixture)

from sayso import again, status
from sayso.app.home import history_view as hv, model as m, text as t
from sayso.app.state import NEEDS_SETUP
from sayso.config import Config
from sayso.history import History, WipeLockError, line_id
from sayso.pipeline import roman_original
from sayso.session import PROCESSING, RECORDING


def recording(number):
    return f"recordings/20261223T1012{number:02d}-abc123.wav"


def save(paths, *records):
    """These records as the history, newest first and a minute apart. Each has a recording of its own,
    unless its `audio_path` is given; one that is None is in no line. Returns the ids."""
    history = paths["history"]
    (history.parent / "recordings").mkdir(exist_ok=True)
    lines = []
    for i, given in enumerate(records):
        rec = {"ts": (NOW - timedelta(minutes=i)).isoformat(), "status": "ok", "audio_s": 2.0,
               "audio_path": recording(i), **given}
        if rec["audio_path"] == recording(i):
            (history.parent / recording(i)).write_bytes(b"RIFF")
        lines.append(json.dumps({k: v for k, v in rec.items() if v is not None},
                                ensure_ascii=False).encode())
    history.write_bytes(b"\n".join(lines) + b"\n")
    return [line_id(line) for line in lines]


FAILED = {"status": "error", "error": "RuntimeError: Metal went away"}
SAID = {"refined": "Kal milte hain.", "raw": "um kal milte hain"}


def start(paths, **kw):
    """The window over an engine whose speech can be stopped, on a Mac that keeps recordings. What
    comes of a reading is `engine.outcome`; `engine.meanwhile` runs while it is under way."""
    home, app, shell, engine = make(paths, **{"keep_audio_days": 3, **kw})
    engine.session.transcriber.stoppable = lambda stop: None
    engine.outcome, engine.meanwhile, engine.asked, engine.stopped = again.DONE, None, [], []

    def read_again(did, path):
        engine.asked.append((did, path))
        if engine.meanwhile is not None:
            engine.meanwhile()
        if engine.outcome == again.DONE:
            rec = {"ts": (NOW + timedelta(seconds=len(engine.asked))).isoformat(),
                   "status": "again", "refined": "Parso milte hain.", "raw": "um parso milte hain",
                   "audio_s": 2.0}
            assert History(path).append_again(did, rec, lambda: False)
        return engine.outcome

    engine.read_again, engine.stop_reading = read_again, lambda did=None: engine.stopped.append(did)
    home.refresh()
    return home, app, shell, engine


def rows(home):
    return [row for group in home.history_page().groups for row in group.rows]


def said(home):
    home.history_page()
    return home.notices[t.TAB_HISTORY]


# ---- the page ------------------------------------------------------------------------------------

def test_a_row_has_the_button_while_its_recording_is_there(paths):
    save(paths, SAID, {**SAID, "audio_path": recording(77)}, {**SAID, "audio_path": None},
         {**SAID, "audio_path": "recordings/../history.jsonl"})
    home, *_ = start(paths)
    assert [row.again for row in rows(home)] == ["Transcribe Again", "", "", ""]


def test_a_dictation_that_failed_is_shown_with_its_recording(paths):
    save(paths, FAILED, SAID, {**FAILED, "audio_path": None},
         {"status": "low_confidence", "raw": "sab sab sab sab"},
         {"status": "empty"}, {"status": "ok", "refined": "", "raw": "um"},
         {"status": "cancelled", "audio_path": None})
    home, *_ = start(paths)
    failed, good, unsure = rows(home)
    assert good.text == "Kal milte hain." and not good.failed
    for row in (failed, unsure):
        assert row.text == "Sayso could not transcribe this dictation." and row.failed
        assert (row.words, row.original, row.note, row.again) == ("", "", "", "Transcribe Again")
    assert home.sidebar().tabs[0].count == "3"


def test_a_longer_dictation_without_words_is_shown_with_its_recording(paths):
    """Forty seconds that came out as nothing are worth another try. A key tapped by accident is
    not."""
    save(paths, {"status": "empty", "audio_s": 40.0}, {"status": "empty", "audio_s": 3.0},
         {"status": "empty", "audio_s": 2.9}, {"status": "empty"},
         {"status": "empty", "audio_s": 40.0, "audio_path": None})
    home, *_ = start(paths)
    assert [(row.text, row.failed, row.words, row.again) for row in rows(home)] == [
        ("Sayso heard no words in this dictation.", True, "", "Transcribe Again")] * 2


def test_a_longer_dictation_of_which_clean_up_left_nothing_is_shown_too(paths):
    """Ten seconds in which Sayso heard only "um". Of a second reading like that it says that it
    heard no words."""
    um = {"status": "ok", "refined": "", "raw": "um um", "inject_skipped": "nothing_to_paste"}
    save(paths, {**um, "audio_s": 10.0}, {**um, "audio_s": 2.9}, um,
         {**um, "audio_s": 10.0, "audio_path": None}, {**SAID, "audio_s": 10.0})
    home, *_ = start(paths)
    row, went_well = rows(home)
    assert (row.text, row.failed) == ("Sayso heard no words in this dictation.", True)
    assert (row.words, row.original, row.note, row.again) == ("", "", "", "Transcribe Again")
    assert (went_well.text, went_well.note) == ("Kal milte hain.", "Clean-up removed: um")
    assert [value for _, value in home.history_page().stats] == ["3", "0 min", "1"]


def test_a_dictation_that_was_transcribed_and_not_pasted_shows_its_text(paths):
    """The text is what the person wants back, so the row has it, also when the recording is gone."""
    save(paths, {**FAILED, **SAID}, {**FAILED, **SAID, "audio_path": recording(77)})
    home, *_ = start(paths)
    first, second = rows(home)
    for row in (first, second):
        assert (row.text, row.original) == ("Kal milte hain.", "um kal milte hain")
        assert row.note == "Sayso could not paste this dictation." and not row.failed
    assert (first.again, second.again) == ("Transcribe Again", "")


@pytest.mark.parametrize("code", status.ON_CLIPBOARD)
def test_a_dictation_that_is_only_on_the_clipboard_is_a_row_like_any_other(paths, code):
    """No text field had the focus, or macOS did not let Sayso paste: the dictation went well."""
    save(paths, {**SAID, "injected": code not in status.REFUSED, "code": code})
    home, *_ = start(paths)
    [row] = rows(home)
    assert (row.text, row.note, row.failed) == ("Kal milte hain.", "Clean-up removed: um", False)
    assert row.again == "Transcribe Again"
    assert [value for _, value in home.history_page().stats] == ["3", "0 min", "1"]


def test_a_failed_dictation_has_nothing_to_find_copy_or_paste(paths):
    [failed, unsure, good] = save(paths, FAILED, {"status": "low_confidence", "raw": "sab sab sab"},
                                  SAID)
    home, _, shell, engine = start(paths)
    for action in (m.A_COPY, m.A_PASTE, m.A_ORIGINAL, m.A_USE_ORIGINAL):
        assert home.act(action, failed) is False and home.act(action, unsure) is False
    assert shell.events == [] and engine.session.pasted == [] and home.hidden == []
    for words in ("sayso", "sab"):     # of the line that says it failed, of what the row hides
        home.act(m.A_SEARCH, words)
        assert rows(home) == []
    home.act(m.A_SEARCH, "kal")
    assert [row.id for row in rows(home)] == [good]


def test_a_second_reading_says_so_and_is_not_counted_at_the_top(paths):
    save(paths, {**SAID, "status": "again", "audio_path": recording(1)}, SAID, FAILED,
         {**FAILED, **SAID})
    home, *_ = start(paths)
    page = home.history_page()
    assert [value for _, value in page.stats] == ["3", "0 min", "1"]    # the one dictation
    second, first, *_ = rows(home)
    assert (second.mark, first.mark) == ("Transcribed again", "")
    assert second.again == "Transcribe Again" and second.words == "3 words"
    assert second.note == "Clean-up removed: um"
    assert home.sidebar().tabs[0].count == "4"        # every row of the list


def test_a_dictation_that_failed_is_counted_once_when_it_was_read_again(paths):
    second = {**SAID, "status": "again"}
    save(paths, {**second, "refined": "Kal hi milte hain.", "audio_path": recording(2)},
         {**second, "audio_path": recording(2)}, FAILED,            # no text at first, read twice
         {**second, "audio_path": recording(4)}, {**FAILED, **SAID})      # only the paste failed
    home, *_ = start(paths)
    assert [value for _, value in home.history_page().stats] == ["7", "0 min", "2"]


@pytest.mark.parametrize("why", ["recordings off", "faster-whisper runs", "faster-whisper is set"])
def test_where_nothing_can_be_read_again_the_page_is_as_before(paths, why):
    save(paths, FAILED, SAID, {**FAILED, **SAID}, {"status": "empty", "audio_s": 40.0})
    cfg = Config()
    if why == "faster-whisper is set":
        cfg = dataclasses.replace(cfg, stt=dataclasses.replace(cfg.stt, backend="whisper"))
    home, _, _, engine = start(paths, cfg=cfg,
                               **{"keep_audio_days": 0} if why == "recordings off" else {})
    if why == "faster-whisper is set":
        engine.session = None
    elif why == "faster-whisper runs":
        del engine.session.transcriber.stoppable
    home.refresh()
    [row] = rows(home)
    assert (row.text, row.again, row.failed) == ("Kal milte hain.", "", False)
    assert home.sidebar().tabs[0].count == "1"


def test_with_history_off_nothing_is_shown_and_nothing_read(paths, monkeypatch):
    save(paths, SAID)
    monkeypatch.setattr(History, "recordings", lambda self: 1 / 0)
    monkeypatch.setattr(hv, "read_dictations", lambda *a: 1 / 0)
    home, *_ = start(paths, enabled=False)
    assert home.history_page().empty == t.HISTORY_OFF and home.history_page().groups == ()


def test_the_button_goes_with_the_recording_though_the_history_stays(paths):
    save(paths, SAID, FAILED)
    home, *_ = start(paths)
    assert [row.again for row in rows(home)] == ["Transcribe Again"] * 2
    (paths["history"].parent / recording(0)).unlink()     # three days are over
    (paths["history"].parent / recording(1)).unlink()
    home.refresh()
    assert [(row.text, row.again) for row in rows(home)] == [("Kal milte hain.", "")]


def test_the_history_is_read_once_while_nothing_changes(paths, monkeypatch):
    save(paths, SAID)
    reads, real = [], hv.read_dictations
    monkeypatch.setattr(hv, "read_dictations", lambda *a: reads.append(1) or real(*a))
    home, *_ = start(paths)
    home.refresh()
    home.refresh()
    assert reads == [1]


# ---- a click -------------------------------------------------------------------------------------

def test_a_click_adds_the_new_text_on_top_and_says_so(paths):
    ids = save(paths, SAID, {**SAID, "refined": "Chai peete hain."})
    home, _, shell, engine = start(paths)
    before = paths["history"].read_bytes()
    assert home.act(m.A_AGAIN, ids[1])
    assert engine.asked == [(ids[1], paths["history"])]
    assert [row.text for row in rows(home)] == ["Parso milte hain.", "Kal milte hain.",
                                                "Chai peete hain."]
    assert said(home) == "Transcribed again. The new text is at the top of History."
    assert paths["history"].read_bytes().startswith(before)
    assert shell.events == [] and engine.session.pasted == []     # nothing copied, nothing pasted


def test_the_work_is_off_the_main_thread_and_its_button_says_so_meanwhile(paths):
    ids = save(paths, SAID, SAID | {"refined": "Chai peete hain."})
    home, app, _, engine = start(paths)
    drawn, jobs = [], []
    home.on_change = lambda: drawn.append([row.again for row in rows(home)])
    app._run_async = jobs.append
    assert home.act(m.A_AGAIN, ids[0])
    assert engine.asked == [] and len(jobs) == 1
    assert drawn[-1] == ["Transcribing…", "Transcribe Again"]
    home.act(m.A_COPY, ids[1])            # the window goes on
    assert drawn[-1] == ["Transcribing…", "Transcribe Again"]
    while jobs:                           # the reading, and then the history once more
        jobs.pop(0)()
    assert drawn[-1] == ["", "Transcribe Again", "Transcribe Again"]   # the stand-in names none


def test_a_second_click_while_one_is_at_work_starts_nothing(paths):
    ids = save(paths, SAID, SAID | {"refined": "Chai peete hain."})
    home, app, _, engine = start(paths)
    jobs = []
    app._run_async = jobs.append
    home.act(m.A_AGAIN, ids[0])
    home.act(m.A_AGAIN, ids[1])
    assert len(jobs) == 1
    assert said(home) == "Sayso is still transcribing another recording."
    jobs[0]()
    assert engine.asked == [(ids[0], paths["history"])]


@pytest.mark.parametrize("state", [RECORDING, PROCESSING])
def test_a_click_during_a_dictation_starts_nothing(paths, state):
    [did] = save(paths, SAID)
    home, _, _, engine = start(paths)
    engine.session_state = lambda: state
    home.act(m.A_AGAIN, did)
    assert engine.asked == []
    assert said(home) == "A dictation is in progress. Choose Transcribe Again when it is done."
    assert rows(home)[0].again == "Transcribe Again"


def test_a_click_while_sayso_is_not_ready_starts_nothing(paths):
    [did] = save(paths, SAID)
    home, app, _, engine = start(paths, ready=False)
    home.act(m.A_AGAIN, did)
    app.state.needs_setup()
    assert app.state.snapshot().phase == NEEDS_SETUP
    home.act(m.A_AGAIN, did)
    assert engine.asked == []
    assert said(home) == "Sayso is not ready, so it cannot transcribe now."


def test_a_failed_dictation_does_not_make_sayso_not_ready(paths):
    """Right after a dictation went wrong is when the button is needed most."""
    [did] = save(paths, FAILED)
    home, app, _, engine = start(paths)
    app.state.observe_record({**FAILED, "latency_ms": {}})
    assert app.state.snapshot().error is not None
    home.act(m.A_AGAIN, did)
    assert len(engine.asked) == 1 and rows(home)[0].text == "Parso milte hain."


def test_a_click_on_a_row_without_a_recording_does_nothing(paths):
    [did] = save(paths, {**SAID, "audio_path": None})
    home, _, _, engine = start(paths)
    assert home.act(m.A_AGAIN, did) is False and home.act(m.A_AGAIN, "0" * 64) is False
    assert engine.asked == []


@pytest.mark.parametrize("outcome, words", [
    (again.DICTATION,
     "Stopped, because you started to dictate. Choose Transcribe Again to start over."),
    (again.NO_WORDS, "Sayso heard no words in this recording."),
    (again.NO_RECORDING, "The recording is no longer on this Mac."),
    (again.FAILED, "Sayso could not transcribe this recording."),
    (again.NO_ANSWER, "Sayso got no text from your speech server. Try again in a moment."),
    (again.NOT_SAVED, "Sayso could not save the new text. Try again in a moment."),
    (again.DISK_FULL, ("Sayso could not save the new text, because the disk is full. "
                       "Free some space, then try again.")),
    (again.NOT_READY, "Sayso is not ready, so it cannot transcribe now."),
    (again.BUSY, "Sayso is still transcribing another recording."),
    (again.ENTRY_GONE, "This dictation is no longer in History."),
    (again.HISTORY_OFF, ""),              # the page itself says that history is off
])
def test_history_says_why_there_is_no_new_text(paths, outcome, words):
    [did] = save(paths, SAID)
    home, _, shell, engine = start(paths)
    engine.outcome, before = outcome, paths["history"].read_bytes()
    home.act(m.A_AGAIN, did)
    assert said(home) == words and shell.events == []
    assert paths["history"].read_bytes() == before
    [row] = rows(home)
    assert row.again == "Transcribe Again"            # to start over


def test_every_outcome_has_its_words():
    outcomes = {value for name, value in vars(again).items()
                if name.isupper() and isinstance(value, str)}
    assert outcomes == {*t.AGAIN_SAYS, again.DONE}


def test_a_reading_that_raises_gives_the_button_back(paths):
    [did] = save(paths, SAID)
    home, _, shell, engine = start(paths)
    engine.meanwhile = lambda: 1 / 0
    home.act(m.A_AGAIN, did)
    assert said(home) == t.AGAIN_SAYS[again.FAILED] and shell.events == []
    assert rows(home)[0].again == "Transcribe Again"


def test_a_worker_that_cannot_start_gives_the_button_back(paths):
    [did] = save(paths, SAID)
    home, app, shell, _ = start(paths)

    def none_left(work):
        raise RuntimeError("can't start new thread")

    app._run_async = none_left
    assert home.act(m.A_AGAIN, did)
    assert [event[0] for event in shell.events] == ["alert"]
    assert rows(home)[0].again == "Transcribe Again"


# ---- where and when it is said -------------------------------------------------------------------

def finish(paths, outcome, before=lambda home: None):
    """A reading that ends after `before(home)`."""
    [did] = save(paths, SAID)
    home, app, _, engine = start(paths)
    jobs, run = [], app._run_async
    app._run_async = jobs.append
    home.act(m.A_AGAIN, did)
    before(home)
    app._run_async, engine.outcome = run, outcome
    jobs[0]()
    return home


@pytest.mark.parametrize("outcome", [again.DONE, again.DICTATION])
def test_it_waits_for_the_history_page_when_another_page_is_shown(paths, outcome):
    home = finish(paths, outcome)
    home.act(m.A_SOUNDS, False)       # a click on the Settings page, and then to History
    home.clear_notices()
    words = home.history_page() and home.notices[t.TAB_HISTORY]
    assert words == (t.AGAIN_DONE if outcome == again.DONE else t.AGAIN_SAYS[outcome])
    home.act(m.A_SEARCH, "")
    assert said(home) == ""           # once


def test_a_search_that_hides_the_new_text_is_named(paths):
    home = finish(paths, again.DONE, before=lambda home: home.act(m.A_SEARCH, "kal"))
    assert [row.text for row in rows(home)] == ["Kal milte hain."]
    assert said(home) == "Transcribed again. Clear the search to see the new text."


def test_a_search_that_finds_the_new_text_is_not_in_the_way(paths):
    home = finish(paths, again.DONE, before=lambda home: home.act(m.A_SEARCH, "milte"))
    assert said(home) == t.AGAIN_DONE


def test_the_new_text_is_only_said_to_be_at_the_top_when_it_is(paths):
    home = finish(paths, again.DONE)      # while the Settings page is shown
    with open(paths["history"], "ab") as f:
        later = {**SAID, "status": "ok", "ts": (NOW + timedelta(hours=1)).isoformat()}
        f.write(json.dumps(later).encode() + b"\n")
    home.refresh()
    assert [row.mark for row in rows(home)] == ["", "Transcribed again", ""]
    assert said(home) == ('Transcribed again. The new text is in History, marked "Transcribed '
                          'again".')
    home = finish(paths, again.DONE)
    paths["history"].write_bytes(b"")     # everything deleted, on the Settings page
    home.refresh()
    assert said(home) == ""


@pytest.mark.parametrize("outcome", [again.DONE, again.NO_ANSWER])
def test_a_new_text_is_no_news_after_the_window_was_closed(paths, outcome):
    """It can be a day later. Why there is none is news then too."""
    home = finish(paths, outcome)         # while the Settings page is shown
    home.forget()
    home.refresh()
    assert said(home) == ("" if outcome == again.DONE else t.AGAIN_SAYS[outcome])


def test_after_the_window_was_closed_only_what_history_does_not_show_is_said(paths):
    """The new text is there and says what it is. A reading that ended early left nothing behind."""
    home = finish(paths, again.DONE, before=lambda home: home.forget())
    assert home._dictations is None          # a closed window reads nothing
    home.refresh()
    assert said(home) == "" and rows(home)[0].text == "Parso milte hain."
    home = finish(paths, again.DICTATION, before=lambda home: home.forget())
    home.refresh()
    assert said(home) == t.AGAIN_SAYS[again.DICTATION]


def test_the_button_still_says_that_it_works_when_the_window_opens_again(paths):
    [did] = save(paths, SAID)
    home, app, _, _ = start(paths)
    run, app._run_async = app._run_async, lambda work: None
    home.act(m.A_AGAIN, did)
    app._run_async = run
    home.forget()
    home.refresh()
    assert rows(home)[0].again == "Transcribing…"


# ---- Delete --------------------------------------------------------------------------------------

def in_memory(app, engine):
    return app.state.snapshot().last_text, engine.session.originals.last


def another_has_it(history):
    """In place of `History.wipe`: another program has the history file, so nothing is deleted."""
    raise WipeLockError("history.jsonl.lock")


def test_deleting_the_dictation_that_is_read_again_ends_that(paths):
    """At the click, and once more when the line is gone."""
    ids = save(paths, SAID, SAID | {"refined": "Chai peete hain."})
    home, _, shell, engine = start(paths)
    home.act(m.A_DELETE, ids[1])
    assert engine.stopped == [ids[1], ids[1]]
    shell.alert = lambda *a, **k: False      # Cancel
    home.act(m.A_DELETE_ALL)
    assert engine.stopped == [ids[1], ids[1]]
    shell.alert = lambda *a, **k: True
    home.act(m.A_DELETE_ALL)
    assert engine.stopped == [ids[1], ids[1], None]


@pytest.mark.parametrize("begins", ["before the line is gone", "after it"])
@pytest.mark.parametrize("action, words", [
    (m.A_DELETE, "Deleted."), (m.A_DELETE_ALL, "Your history is deleted."),
    (m.A_DELETE, "The text is deleted, but its recording may still be")])
def test_a_reading_chosen_while_delete_waits_ends_with_the_line(paths, monkeypatch, action, words,
                                                                begins):
    """With the real engine. Delete can have to wait for the history file, and the row stays on the
    page for as long."""
    from test_transcribe_again import Mac

    mac = Mac(paths["history"].parent.parent)
    home, app, shell, _ = make(paths, keep_audio_days=3)
    app.engine, shell.alert = mac.engine, lambda *a, **k: True
    home.refresh()
    if "recording" in words:
        monkeypatch.setattr(History, "remove_recording", lambda self, rel: False)
    jobs, run = [], app._run_async
    app._run_async = jobs.append
    home.act(action, mac.did if action == m.A_DELETE else None)
    home.act(m.A_AGAIN, mac.did)
    app._run_async = run
    delete, reading = jobs
    if begins == "after it":
        delete()
    else:
        mac.speech.during = delete           # it has the file while the speech is at work
    reading()
    assert mac.speech.heard == [] and mac.clean_up.modes == []   # told to stop
    assert not mac.path.exists() or mac.lines() == []
    assert rows(home) == [] and said(home).startswith(words)


@pytest.mark.parametrize("action, words, closed", [
    (m.A_DELETE, "Deleted.", False),
    (m.A_DELETE, "The text is deleted, but its recording may still be", False),
    (m.A_DELETE_ALL, "Your history is deleted.", False),
    (m.A_DELETE_ALL, "Your history is deleted.", True)])
def test_what_the_page_says_about_delete_stays_when_the_reading_ends(paths, monkeypatch, action,
                                                                    words, closed):
    """`closed`: the window was closed meanwhile and opens at Settings, where Delete All can be
    clicked before the page has read the history again."""
    [did] = save(paths, SAID)
    home, _, shell, engine = start(paths)
    shell.alert = lambda *a, **k: True
    if words.startswith("The text"):
        monkeypatch.setattr(History, "remove_recording", lambda self, rel: False)

    def meanwhile():
        if closed:
            home.forget()
        home.act(action, did if action == m.A_DELETE else None)

    engine.outcome, engine.meanwhile = again.ENTRY_GONE, meanwhile
    home.act(m.A_AGAIN, did)
    assert said(home).startswith(words) and rows(home) == []


@pytest.mark.parametrize("delete", ["", "before", "while it waits"])
def test_a_delete_all_that_could_not_start_has_no_part_in_what_the_page_says(paths, monkeypatch,
                                                                            delete):
    """Another program took the line out, and the page says that it is gone. `delete`: the reading
    ended because of a click on Delete, and then the page says nothing of the kind."""
    [did] = save(paths, SAID)
    home, app, shell, engine = start(paths)
    shell.alert = lambda *a, **k: True
    monkeypatch.setattr(History, "wipe", another_has_it)
    monkeypatch.setattr(History, "remove", lambda self, did: False)
    jobs, run = [], app._run_async

    def meanwhile():
        if delete == "before":
            home.act(m.A_DELETE, did)
        app._run_async = jobs.append
        home.act(m.A_DELETE_ALL)
        app._run_async = run
        if delete == "while it waits":
            home.act(m.A_DELETE, did)
        jobs.pop()()

    engine.outcome, engine.meanwhile = again.ENTRY_GONE, meanwhile
    home.act(m.A_AGAIN, did)
    assert said(home) == (t.DELETE_ALL_BUSY if delete else t.AGAIN_SAYS[again.ENTRY_GONE])


def test_a_delete_that_fails_has_ended_the_reading_too(paths, monkeypatch):
    """The reading ends at the click, before Sayso knows whether Delete can."""
    [did] = save(paths, SAID)
    home, _, _, engine = start(paths)
    monkeypatch.setattr(History, "remove", lambda self, did: False)
    engine.outcome = again.ENTRY_GONE
    engine.meanwhile = lambda: home.act(m.A_DELETE, did)
    home.act(m.A_AGAIN, did)
    assert engine.stopped == [did] and said(home) == t.DELETE_FAILED
    assert [row.again for row in rows(home)] == ["Transcribe Again"]


def test_deleting_the_second_reading_keeps_the_last_dictation_in_memory(paths):
    """Often both have the same text. The dictation is still in History, so Copy Last Transcript and
    Use Original go on meaning it."""
    ids = save(paths, SAID | {"status": "again"}, SAID)
    home, app, _, engine = start(paths)
    app.state.observe_record({"status": "ok", **SAID})
    engine.session.originals.last = (SAID["refined"], SAID["raw"])
    kept = in_memory(app, engine)
    home.act(m.A_DELETE, ids[0])
    assert home.notices[t.TAB_HISTORY] == "Deleted." and in_memory(app, engine) == kept
    home.act(m.A_DELETE, ids[1])             # the dictation itself: nothing of it stays
    assert in_memory(app, engine) == ("", None)


@pytest.mark.parametrize("closed", [False, True])
def test_deleting_a_second_reading_that_was_pasted_forgets_that_paste(paths, closed):
    """Its text is in no other row, though its words before clean-up are, so nothing keeps it.
    `closed`: the window is, before the line is gone."""
    ids = save(paths, SAID | {"status": "again", "refined": "Parso milte hain."}, SAID)
    home, app, _, engine = start(paths)
    app.state.observe_record({"status": "ok", **SAID})
    engine.session.originals.last = ("Parso milte hain.", SAID["raw"])
    run = app._run_async
    if closed:
        app._run_async = lambda work: (home.forget(), run(work))
    home.act(m.A_DELETE, ids[0])
    assert in_memory(app, engine) == ("Kal milte hain.", None)


@pytest.mark.parametrize("words", ["uh to kal milte hain", None])
def test_deleting_a_second_reading_forgets_words_that_only_it_had(paths, words):
    """The same text, but other words before clean-up. Use Original would still give them. None: a
    paste that was kept without any."""
    ids = save(paths, SAID | {"status": "again", "raw": "uh to kal milte hain"}, SAID)
    home, app, _, engine = start(paths)
    app.state.observe_record({"status": "ok", **SAID})
    engine.session.originals.last = (SAID["refined"], words)   # pasted from History
    home.act(m.A_DELETE, ids[0])
    assert in_memory(app, engine) == ("Kal milte hain.", None)


def test_two_deletes_right_after_each_other_forget_what_both_rows_had(paths):
    """The second click comes before the page has let go of the first row."""
    again_and_same = SAID | {"status": "again"}
    ids = save(paths, again_and_same, again_and_same)
    home, app, _, engine = start(paths)
    engine.session.originals.last = (SAID["refined"], SAID["raw"])
    jobs, run = [], app._run_async
    app._run_async = jobs.append
    for did in ids:
        home.act(m.A_DELETE, did)
    app._run_async = run
    for work in jobs:
        work()
    assert rows(home) == [] and engine.session.originals.last is None


@pytest.mark.parametrize("failed", ["Delete", "Delete, after the next click", "Delete All"])
def test_a_delete_that_failed_takes_nothing_from_use_original(paths, monkeypatch, failed):
    """The dictation is still in History, and the last paste is still its text and its words."""
    [second, first] = save(paths, SAID | {"status": "again"}, SAID)
    home, app, shell, engine = start(paths)
    kept = engine.session.originals.last = (SAID["refined"], SAID["raw"])
    remove, jobs, run = History.remove, [], app._run_async
    monkeypatch.setattr(History, "wipe", another_has_it)
    monkeypatch.setattr(History, "remove",       # the disk was full
                        lambda self, did: did != first and remove(self, did))
    shell.alert = lambda *a, **k: True
    if failed == "Delete, after the next click":
        app._run_async = jobs.append
    if failed == "Delete All":                   # while that dictation is read again
        engine.outcome, engine.meanwhile = again.NO_WORDS, lambda: home.act(m.A_DELETE_ALL)
        home.act(m.A_AGAIN, first)
        assert said(home) == t.AGAIN_SAYS[again.NO_WORDS]
    else:
        home.act(m.A_DELETE, first)
    home.act(m.A_DELETE, second)
    app._run_async = run
    for work in jobs:
        work()
    assert [row.id for row in rows(home)] == [first] and said(home) == "Deleted."
    assert engine.session.originals.last == kept
    assert None not in engine.stopped   # a Delete All that deleted nothing ends no reading


def test_words_that_were_pasted_in_roman_script_are_known_again(paths):
    """The history has them as they were heard, and memory as Use Original puts them back."""
    roman = {"refined": "Kal milte hain.", "raw": "um कल मिलते हैं",
             "romanized": 3, "roman_reason": ""}
    ids = save(paths, roman | {"status": "again"}, roman)
    home, _, _, engine = start(paths)
    kept = engine.session.originals.last = ("Kal milte hain.", roman_original(roman["raw"]))
    assert kept[1] != roman["raw"]
    home.act(m.A_DELETE, ids[0])
    assert engine.session.originals.last == kept
    home.act(m.A_DELETE, ids[1])
    assert engine.session.originals.last is None


def test_deleting_the_dictation_forgets_it_though_a_second_reading_has_its_text(paths):
    ids = save(paths, SAID | {"status": "again"}, SAID)
    home, app, _, engine = start(paths)
    app.state.observe_record({"status": "ok", **SAID})
    engine.session.originals.last = (SAID["refined"], SAID["raw"])
    home.act(m.A_DELETE, ids[1])
    assert in_memory(app, engine) == ("", None)


def test_deleting_a_dictation_that_failed_forgets_no_other_one(paths):
    ids = save(paths, FAILED, SAID)
    home, app, _, engine = start(paths)
    app.state.observe_record({"status": "ok", **SAID})
    engine.session.originals.last = (SAID["refined"], SAID["raw"])
    kept = in_memory(app, engine)
    home.act(m.A_DELETE, ids[0])
    assert home.notices[t.TAB_HISTORY] == "Deleted." and in_memory(app, engine) == kept
    assert engine.session.originals.forgot == 0
    assert not (paths["history"].parent / recording(0)).exists()
    assert (paths["history"].parent / recording(1)).exists()


# ---- the whole way -------------------------------------------------------------------------------

def test_the_page_says_that_the_new_text_is_there_only_when_it_is(paths):
    """The page was reading the file for another reason when the new line went in."""
    [did] = save(paths, SAID)
    home, app, shell, _ = start(paths)
    work, main = [], []
    app._run_async, shell.on_main = work.append, main.append
    home.act(m.A_AGAIN, did)
    with open(paths["history"], "ab") as f:
        f.write(b"\n")
    home.refresh()
    reading, looking = work
    looking()               # it has read the file, and the page does not have it yet
    reading()
    late, done = main
    main.clear()
    done()
    late()
    assert said(home) == "" and [row.mark for row in rows(home)] == [""]
    home.refresh()          # a second later
    work.pop()()
    main.pop()()
    assert said(home) == t.AGAIN_DONE
    assert [row.mark for row in rows(home)] == ["Transcribed again", ""]


def test_from_the_click_to_the_new_row_with_the_real_engine(paths):
    from sayso.app.engine import Engine
    from test_transcribe_again import Mac

    mac = Mac(paths["history"].parent.parent)
    assert mac.path == paths["history"] and isinstance(mac.engine, Engine)
    home, app, *_ = make(paths, keep_audio_days=3)
    app.engine = mac.engine
    home.refresh()
    [row] = rows(home)
    assert (row.text, row.again) == ("We meat tomorrow.", "Transcribe Again")
    home.act(m.A_AGAIN, row.id)
    new, old = rows(home)
    assert (new.text, new.mark, new.original) == ("We meet tomorrow.", "Transcribed again",
                                                  "um we meet tomorrow")
    assert (old.text, old.mark) == ("We meat tomorrow.", "") and said(home) == t.AGAIN_DONE
    home.act(m.A_DELETE, old.id)
    [row] = rows(home)
    assert row.again == "Transcribe Again" and len(mac.recordings()) == 1
    home.act(m.A_DELETE, row.id)
    assert rows(home) == [] and mac.recordings() == []


def test_no_new_text_comes_after_a_click_on_delete(paths):
    """With the real engine. Delete waits for the history file, for example, and the reading is at
    its end."""
    from test_transcribe_again import Mac

    mac = Mac(paths["history"].parent.parent)
    home, app, *_ = make(paths, keep_audio_days=3)
    app.engine = mac.engine
    home.refresh()
    jobs, run = [], app._run_async
    app._run_async = jobs.append
    mac.clean_up.during = lambda: home.act(m.A_DELETE, mac.did)
    home.act(m.A_AGAIN, mac.did)
    jobs.pop(0)()                          # the reading, and the click in the middle of it
    assert len(mac.lines()) == 1 and len(jobs) >= 1
    app._run_async = run
    while jobs:                            # now Delete has its turn
        jobs.pop(0)()
    assert mac.lines() == [] and mac.recordings() == []
    assert rows(home) == [] and said(home) == "Deleted."


@pytest.mark.parametrize("closed", ["", "and read again", "and not read yet"])
@pytest.mark.parametrize("outcome", [again.DONE, again.DICTATION, again.NO_WORDS, again.NO_ANSWER])
@pytest.mark.parametrize("action, value, words", [
    (m.A_DELETE_ALL, None, "Your history is deleted."), (m.A_HISTORY, "off", "")])
def test_what_came_of_a_reading_is_not_said_once_history_is_empty(paths, action, value, words,
                                                                  outcome, closed):
    """It ended while Settings was shown, or while the window was closed, and in Settings the person
    then deleted everything or turned History off. There is no text to look at and no button. A
    window that opens at Settings can take that click before the page has read the history."""
    [did] = save(paths, SAID)
    home, _, shell, engine = start(paths)
    shell.alert = lambda *a, **k: True
    engine.outcome, engine.meanwhile = outcome, home.forget if closed else None
    home.act(m.A_AGAIN, did)
    if closed != "and not read yet":
        home.refresh()
    home.act(action, value)
    home.refresh()
    assert rows(home) == [] and said(home) == words


def test_an_entry_that_is_gone_is_named_also_after_a_delete_that_failed(paths, monkeypatch):
    """The disk was full at the click on Delete. Then the entry was read again, and `sayso wipe` took
    it out meanwhile."""
    [did] = save(paths, SAID)
    home, _, _, engine = start(paths)
    with monkeypatch.context() as patch:
        patch.setattr(History, "remove", lambda self, did: False)
        home.act(m.A_DELETE, did)
    assert said(home) == "Sayso could not delete that dictation. Try again in a moment."
    engine.outcome, engine.meanwhile = again.ENTRY_GONE, History(paths["history"]).wipe
    home.act(m.A_AGAIN, did)
    assert rows(home) == [] and said(home) == "This dictation is no longer in History."


@pytest.mark.parametrize("outcome", [again.DICTATION, again.NO_WORDS, again.NO_ANSWER])
def test_an_entry_that_another_program_took_out_is_named_after_any_end(paths, outcome):
    [did] = save(paths, SAID)
    home, _, _, engine = start(paths)
    engine.outcome, engine.meanwhile = outcome, History(paths["history"]).wipe
    home.act(m.A_AGAIN, did)
    assert rows(home) == [] and said(home) == "This dictation is no longer in History."


def test_an_entry_that_another_program_took_out_after_the_reading_is_named(paths):
    """The reading ended while the window was closed, and `sayso wipe` ran before it was opened."""
    [did] = save(paths, SAID)
    home, _, _, engine = start(paths)
    engine.outcome, engine.meanwhile = again.NO_WORDS, home.forget
    home.act(m.A_AGAIN, did)
    History(paths["history"]).wipe()
    home.refresh()
    assert rows(home) == [] and said(home) == "This dictation is no longer in History."
