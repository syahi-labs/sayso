"""vocabulary.txt, the file behind the Dictionary. One that Sayso cannot read never stops it, is never
written over, and is named once with what to do. One from a newer Sayso is used and never written. A
new one can be read by its owner only."""
import dataclasses
import os
import stat
import threading
from pathlib import Path

import pytest

import fakes
from test_cli import FakeR, FakeT, StubSession, write_wav
from test_home_actions import make, paths  # noqa: F401  (fixture)
from test_home_engine import window
from sayso import cli, config, factories
from sayso.app import bar_model as bm, controller as ctl, engine as eng, errors, menu_model as mm
from sayso.app.home import dictionary, model as m, text as t
from sayso.app.home.home import Home
from sayso.app.state import AppState
from sayso.config import Config
from sayso.names import load_name_corrector
from sayso.vocabulary import (CANNOT_OPEN, NOT_TEXT, effective_prompt, load_vocabulary,
                              parse_vocabulary, seed_vocabulary)

WORDS = "@Meera Iyer = मीरा अय्यर\nKavya Labs\n"
NOT_AS_TEXT = {
    "UTF-16": WORDS.encode("utf-16"),
    "UTF-16 without its mark": WORDS.encode("utf-16-le"),
    "cut in the middle of a letter": "Kavya Labs\nमीरा".encode("utf-8")[:-1],
}
NOT_ALLOWED, FOLDER, LOST = "nobody may open it", "a folder", "a link to a file that is gone"
NOT_ROOT = pytest.mark.skipif(os.geteuid() == 0, reason="root may open every file")
EVERY = pytest.mark.parametrize("how", [*NOT_AS_TEXT, FOLDER, LOST,
                                        pytest.param(NOT_ALLOWED, marks=NOT_ROOT)])
EVERY_CHANGE = pytest.mark.parametrize("change", [
    (m.A_ADD, "Koramangala"), (m.A_REMOVE, "Kavya Labs"), (m.A_REMOVE_ALL, None)],
    ids=lambda change: change[0])
IN_THE_SETTINGS = "a path in the settings"
LINKS = ["a link to the file", "a link to its folder", "a link to the folder above"]
EVERY_PLACE = pytest.mark.parametrize("place", [IN_THE_SETTINGS, *LINKS])
DOCS = Path(__file__).parents[1] / "docs"
GUIDE = (DOCS / "guide.md").read_text(encoding="utf-8")
SETTINGS = (DOCS / "settings.md").read_text(encoding="utf-8")


def spoil(path, how):
    """Put a file at `path` that Sayso cannot read. Returns how it looks, to compare later."""
    path.unlink(missing_ok=True)
    if how == FOLDER:
        path.mkdir()
    elif how == LOST:   # its folder is there, so a write through the link would make a new file
        path.symlink_to(path.with_name("vocabulary-gone.txt"))
    else:
        path.write_bytes(NOT_AS_TEXT.get(how, WORDS.encode("utf-8")))
        path.chmod(0 if how == NOT_ALLOWED else 0o600)
    return look(path)


def put_right(path, how):
    if how == NOT_ALLOWED:   # the same size and the same time as before
        path.chmod(0o600)
        return
    if how == FOLDER:
        path.rmdir()
    path.write_text(WORDS, encoding="utf-8")


def take_out(path):
    path.rmdir() if path.is_dir() else path.unlink()


def look(path):
    """The file itself (a new one in its place has another number), and what is next to it."""
    st = path.lstat()
    return (st.st_ino, st.st_mode, st.st_size, st.st_mtime_ns,
            sorted(p.name for p in path.parent.glob("vocabulary*")))


def reached_by(place, own, monkeypatch):
    """The path at which Sayso looks for `own`, a file in a folder of somebody's own."""
    if place == IN_THE_SETTINGS:
        return own
    path = config.DEFAULT_VOCABULARY_PATH.with_name("home") / ".config" / "sayso" / own.name
    monkeypatch.setattr(config, "DEFAULT_VOCABULARY_PATH", path)
    link, target = list(zip((path, *path.parents), (own, *own.parents)))[LINKS.index(place)]
    link.parent.mkdir(parents=True)
    link.symlink_to(target)
    return path


def with_words_at(path):
    cfg = Config()
    return dataclasses.replace(cfg, stt=dataclasses.replace(cfg.stt, vocabulary_path=path,
                                                            backend="whisper"))


# ---- reading ---------------------------------------------------------------------------------------

@EVERY
def test_every_reader_goes_on_without_the_words(how, tmp_path):
    path = tmp_path / "vocabulary.txt"
    before, cfg = spoil(path, how), with_words_at(path)
    read = parse_vocabulary(path)
    assert read.entries == () and read.unreadable == (NOT_TEXT if how in NOT_AS_TEXT else CANNOT_OPEN)
    assert load_vocabulary(path) == [] and not load_name_corrector(path)
    assert effective_prompt(cfg) == (cfg.stt.initial_prompt, 0, 0)
    assert factories.make_transcriber(cfg).initial_prompt == cfg.stt.initial_prompt
    assert seed_vocabulary(path) is False   # the starter words go into a new file only
    assert look(path) == before


def test_a_good_file_and_no_file_at_all_are_fine(tmp_path):
    path = tmp_path / "vocabulary.txt"
    assert parse_vocabulary(path).unreadable == ""
    path.write_text(WORDS, encoding="utf-8")
    assert parse_vocabulary(path).unreadable == "" and len(parse_vocabulary(path).entries) == 2


def test_before_the_first_start_there_is_no_folder_and_nothing_is_wrong(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DEFAULT_VOCABULARY_PATH", tmp_path / "sayso" / "vocabulary.txt")
    assert parse_vocabulary(config.DEFAULT_VOCABULARY_PATH).unreadable == ""


def test_a_file_that_appears_while_the_first_one_is_made_stays(tmp_path, monkeypatch):
    """Another program can put it there after the look for one, and before the write."""
    path = tmp_path / "sayso" / "vocabulary.txt"
    make_folder = Path.mkdir

    def and_the_file(folder, **kwargs):
        make_folder(folder, **kwargs)
        path.write_text(WORDS, encoding="utf-8")

    monkeypatch.setattr(Path, "mkdir", and_the_file)
    assert seed_vocabulary(path) is False
    assert path.read_text(encoding="utf-8") == WORDS


def test_a_byte_order_mark_is_no_part_of_the_first_word(tmp_path):
    """Some editors put one at the start of a UTF-8 file."""
    path = tmp_path / "vocabulary.txt"
    path.write_text(WORDS, encoding="utf-8-sig")
    assert load_vocabulary(path) == ["Meera Iyer", "मीरा अय्यर", "Kavya Labs"]
    assert load_name_corrector(path).correct("कल मीरा अय्यर आएंगी")[0] == "कल Meera Iyer आएंगी"
    assert [w.word for w in dictionary.read_words(path)] == ["Meera Iyer", "Kavya Labs"]
    dictionary.remove_word(path, "Meera Iyer")
    assert path.read_bytes() == b"Kavya Labs\n"


def test_a_comment_after_a_byte_order_mark_stays_a_comment(tmp_path):
    path = tmp_path / "vocabulary.txt"
    path.write_text("# my words\nKavya Labs\n", encoding="utf-8-sig")
    assert load_vocabulary(path) == ["Kavya Labs"]


# ---- the start of the app --------------------------------------------------------------------------

SENTENCE, WITH_THE_NAME = "कल मीरा अय्यर आएंगी", "कल Meera Iyer आएंगी"


@pytest.fixture
def start(monkeypatch):
    """Start Sayso with the words at `path`: the real engine, controller and session, with no
    microphone and no speech model. Returns the app once it is ready."""
    stop = threading.Event()
    monkeypatch.setattr(ctl, "WORDS_LOOK_S", 0.0)   # at each tick, for once a second

    def run(path, while_loading=lambda: 0.0):
        ready = threading.Event()

        def build(cfg, on_record=None):
            transcriber, history = fakes.FakeTranscriber(SENTENCE), fakes.FakeHistory()
            transcriber.warmup = while_loading
            history.prune = history.mark = lambda: None
            transcriber.initial_prompt = factories.make_transcriber(cfg).initial_prompt
            return fakes.build(cfg=cfg, on_record=on_record, transcriber=transcriber,
                               history=history, refiner=factories.make_refiner(cfg),
                               names=load_name_corrector(cfg.stt.vocabulary_path))[0]

        def listen(chord, mode, session):
            ready.set()
            stop.wait(10)

        engine = eng.Engine(AppState("Fn"), load_cfg=lambda: with_words_at(path),
                            build_session=build, run_hotkey_loop=listen,
                            free_ram_gb=lambda: 99.0)
        _, app = window(engine, lambda: with_words_at(path))
        engine.start()
        assert ready.wait(5), f"Sayso did not start: {app.state.snapshot().last_problem}"
        return app

    yield run
    stop.set()


def dictate(app):
    """One dictation, while the app's timer goes on. Returns what Sayso pastes."""
    session = app.engine.session
    for _ in ("press", "press again"):
        session.toggle()
        app.tick()
    return session.injector.texts[-1]


def has_the_words(app):
    """Whether the next dictation has them: the hints for the speech model, and the names."""
    session = app.engine.session
    hints, names = "Kavya Labs" in session.transcriber.initial_prompt, bool(session.names)
    assert hints == names
    return hints


@EVERY
def test_sayso_starts_without_the_words_and_says_so_once(how, start, tmp_path):
    path = tmp_path / "vocabulary.txt"
    before = spoil(path, how)
    app = start(path)
    ready = app.state.snapshot()
    assert ready.phase == "ready" and ready.error.kind == errors.DICTIONARY_UNREADABLE
    assert ready.status_line == "Sayso cannot read your Dictionary"
    assert SENTENCE in dictate(app) and not has_the_words(app)
    app.tick()
    assert app.state.snapshot().error is None
    assert look(path) == before


@NOT_ROOT
@pytest.mark.parametrize("closed, mode", [("Volumes", 0o500), ("Volumes/Kavya", 0)],
                         ids=["a disk that is not connected", "a folder nobody may look into"])
def test_words_that_are_out_of_reach_are_not_an_empty_dictionary(closed, mode, start, tmp_path):
    path = tmp_path / "Volumes" / "Kavya" / "vocabulary.txt"
    (tmp_path / closed).mkdir(parents=True)
    if path.parent.exists():
        path.write_text(WORDS, encoding="utf-8")
    (tmp_path / closed).chmod(mode)
    try:
        assert start(path).state.snapshot().error.kind == errors.DICTIONARY_UNREADABLE
        with pytest.raises(dictionary.DictionaryUnreadable):
            dictionary.add_word(path, "Koramangala")
    finally:
        (tmp_path / closed).chmod(0o700)


def test_with_a_good_file_there_is_nothing_to_say(start, tmp_path):
    path = tmp_path / "vocabulary.txt"
    path.write_text(WORDS, encoding="utf-8")
    app = start(path)
    assert app.state.snapshot().error is None
    assert has_the_words(app) and WITH_THE_NAME in dictate(app)


def test_the_bar_and_the_menu_lead_to_the_page_that_says_what_to_do(paths):
    _, app, shell, _ = make(paths)
    app.state.fail(errors.make_error(errors.DICTIONARY_UNREADABLE))
    titles = [item.title for item in app.menu()]
    assert titles[:2] == ["Sayso cannot read your Dictionary", "Open Dictionary"]
    assert "Try Again" not in titles   # Sayso runs, and that would only take the message away
    bar = bm.BarModel()
    shown = bar.update(bm.read_input(app), 0.0)
    assert (shown.label, shown.action) == ("Sayso cannot read your Dictionary", "Fix…")
    app.handle(mm.ACT_FIX_PREFIX + bar.fix_action)
    assert shell.events == [("home", t.TAB_DICTIONARY)]
    assert [bar.update(bm.read_input(app), now).state for now in (9.0, 10.0)] == [bm.RESTING] * 2


# ---- the Dictionary page ---------------------------------------------------------------------------

@EVERY
def test_the_page_names_the_file_and_opens_its_folder(how, paths):
    before = spoil(paths["vocab"], how)
    home, _, shell, _ = make(paths)
    home.refresh()
    assert home.words() == [] and "vocabulary.txt" in home.words_problem()
    # One text for everything that Sayso cannot open, so its advice has to fit each of them.
    causes = ("a disk", "not allowed", "a folder", "a link")
    assert ("UTF-8" in home.words_problem()) == (how in NOT_AS_TEXT)
    assert all(cause in home.words_problem() for cause in causes) == (how not in NOT_AS_TEXT)
    home.act(m.A_DICTIONARY_FOLDER)
    assert shell.events == [("folder", paths["vocab"].parent)]
    assert look(paths["vocab"]) == before


def test_the_folder_button_works_for_a_disk_that_is_not_connected(paths, tmp_path):
    paths["vocab"] = tmp_path / "Volumes" / "Kavya" / "words" / "vocabulary.txt"
    (tmp_path / "Volumes").mkdir()
    home, _, shell, _ = make(paths)
    home.refresh()
    assert "disk" in home.words_problem()
    home.act(m.A_DICTIONARY_FOLDER)
    assert shell.events == [("folder", tmp_path / "Volumes")]


@EVERY
@EVERY_CHANGE
def test_no_change_is_written_over_a_file_that_sayso_cannot_read(change, how, paths):
    """The page read the file while it was fine, and shows its words."""
    paths["vocab"].write_text(WORDS, encoding="utf-8")
    home, _, shell, _ = make(paths)
    shell.alert_answer = True
    home.refresh()
    before = spoil(paths["vocab"], how)
    assert home.act(*change)
    assert home.notices[t.TAB_DICTIONARY] == t.DICTIONARY_NOT_CHANGED
    assert not home.word_added   # the field keeps the word
    assert home.words_problem()
    assert look(paths["vocab"]) == before


@pytest.mark.parametrize("change", [
    lambda path: dictionary.add_word(path, "Koramangala"),
    lambda path: dictionary.remove_word(path, "Kavya Labs"), dictionary.remove_all],
    ids=["add", "remove", "remove all"])
@pytest.mark.parametrize("now", [NOT_AS_TEXT["UTF-16"], b"# sayso: format 2\nKavya Labs\n"],
                         ids=["cannot be read", "from a newer Sayso"])
def test_a_file_that_changes_while_it_is_being_changed_is_looked_at_again(now, change, tmp_path,
                                                                          monkeypatch):
    """Between the look at its words and the write."""
    path = tmp_path / "vocabulary.txt"
    path.write_text(WORDS, encoding="utf-8")

    def read_words(path, _real=dictionary.read_words):
        words = _real(path)
        path.write_bytes(now)
        return words

    monkeypatch.setattr(dictionary, "read_words", read_words)
    with pytest.raises(dictionary.DictionaryError):
        change(path)
    assert path.read_bytes() == now


def test_a_file_that_breaks_while_sayso_runs_takes_no_words_from_it(paths):
    home, _, _, engine = make(paths)
    home.act(m.A_ADD, "Koramangala")
    before = engine.session.transcriber.initial_prompt
    spoil(paths["vocab"], "UTF-16")
    home.refresh()
    home.act(m.A_ADD, "Kavya Labs")
    assert "Koramangala" in before and engine.session.transcriber.initial_prompt == before
    assert "without your words" not in home.words_problem()


def test_the_dictionary_page_promises_only_what_it_does():
    assert "fix" not in t.DICTIONARY_SUBTITLE
    assert t.REMOVE_ALL == "Remove All Words…" and t.REMOVE_ALL_TITLE == "Remove All Words?"
    assert t.REMOVE_ALL in GUIDE


# ---- the words come back ---------------------------------------------------------------------------

OPEN, TIMER, LATER = "the open page", "the timer, with no page yet", "a page that is opened later"


@EVERY
@pytest.mark.parametrize("steps", ["in one step", "some seconds after the bad one was taken out"])
@pytest.mark.parametrize("first", [OPEN, TIMER, LATER])
def test_a_file_that_is_put_right_counts_from_the_next_dictation(first, steps, how, start, tmp_path):
    """Whoever is the first to look at the file after that."""
    path = tmp_path / "vocabulary.txt"
    spoil(path, how)
    app = start(path)
    home = Home(app) if first == OPEN else None
    look = {OPEN: lambda: home.refresh(), TIMER: app.tick, LATER: lambda: None}[first]
    look()
    if steps != "in one step":
        take_out(path)
        look()
        assert not has_the_words(app)
        assert first == LATER or app.state.snapshot().error is None
        path.write_text(WORDS, encoding="utf-8")
    else:
        put_right(path, how)
    look()
    if first == LATER:
        home = Home(app)
        home.refresh()
    assert has_the_words(app) and app.state.snapshot().error is None
    assert not app.engine.waits_for_words   # so that the timer stops looking
    assert WITH_THE_NAME in dictate(app)
    home = home or Home(app)
    # Only a page that showed the problem says that it is over.
    assert home.notices[t.TAB_DICTIONARY] == (t.DICTIONARY_BACK if first == OPEN else "")
    home.refresh()
    assert [w.word for w in home.words()] == ["Meera Iyer", "Kavya Labs"]
    assert home.words_problem() == ""
    home.act(m.A_REMOVE, "Kavya Labs")
    assert home.notices[t.TAB_DICTIONARY] == t.WORD_REMOVED.format(word="Kavya Labs")


@NOT_ROOT
@EVERY_PLACE
def test_words_on_a_disk_that_is_connected_after_the_start_count(place, start, tmp_path,
                                                                 monkeypatch):
    disks = tmp_path / "Volumes"
    own = disks / "Kavya" / "sayso" / "vocabulary.txt"
    path = reached_by(place, own, monkeypatch)
    disks.mkdir(mode=0o500)   # only macOS puts something there
    try:
        app = start(path)
        assert app.state.snapshot().error.kind == errors.DICTIONARY_UNREADABLE
        assert SENTENCE in dictate(app)
    finally:
        disks.chmod(0o700)
    own.parent.mkdir(parents=True)
    own.write_text(WORDS, encoding="utf-8")
    app.tick()
    assert has_the_words(app) and WITH_THE_NAME in dictate(app)


@pytest.mark.parametrize("change, back", [(put_right, True), (lambda path, how: take_out(path), False)],
                         ids=["put right", "taken out"])
def test_a_change_while_the_models_load_counts(change, back, start, tmp_path):
    path = tmp_path / "vocabulary.txt"
    spoil(path, "UTF-16")
    app = start(path, while_loading=lambda: change(path, "UTF-16") or 0.0)
    assert app.state.snapshot().error is None   # there is no file that Sayso cannot read
    assert has_the_words(app) == back


def test_the_app_looks_for_the_words_only_after_the_message(start, tmp_path, monkeypatch):
    """It looks as soon as Sayso is ready. A file that is put right at that very moment would else
    leave the message behind."""
    path, looks = tmp_path / "vocabulary.txt", []
    spoil(path, "UTF-16")

    def look_for_words(engine, _real=eng.Engine.look_for_words):
        can_read = _real(engine)
        if not can_read and not looks:
            put_right(path, "UTF-16")
            looks.append(threading.Thread(target=_real, args=(engine,), daemon=True))
            looks[0].start()
            looks[0].join(0.2)
        return can_read

    monkeypatch.setattr(eng.Engine, "look_for_words", look_for_words)
    app = start(path)
    looks[0].join(5)
    assert app.state.snapshot().error is None and has_the_words(app)


def test_the_page_works_while_sayso_does_not_run(start, tmp_path):
    path = tmp_path / "vocabulary.txt"
    spoil(path, "UTF-16")
    app = start(path)
    app.engine.session = None   # as when it has ended
    app.state.stopped()
    pages = [Home(app), window(eng.Engine(AppState("Fn")), lambda: with_words_at(path))[0]]
    for page in pages:
        page.refresh()
        assert page.words_problem()
    put_right(path, "UTF-16")
    for page in pages:
        page.refresh()
        assert [w.word for w in page.words()] == ["Meera Iyer", "Kavya Labs"]
    assert app.state.snapshot().error is None


def test_a_file_that_the_page_saw_going_bad_counts_when_it_is_right_again(start, tmp_path):
    """Also with the window closed by then. Until then the session keeps the words that it has."""
    path = tmp_path / "vocabulary.txt"
    path.write_text("Koramangala\n", encoding="utf-8")
    app = start(path)
    home = Home(app)
    for change in (lambda: spoil(path, "UTF-16"), lambda: take_out(path)):
        change()
        home.refresh()
        app.tick()
        assert "Koramangala" in app.engine.session.transcriber.initial_prompt
    path.write_text(WORDS, encoding="utf-8")
    app.tick()
    assert has_the_words(app) and WITH_THE_NAME in dictate(app)


def test_a_file_that_is_moved_away_makes_room_for_a_new_dictionary(start, tmp_path):
    path = tmp_path / "vocabulary.txt"
    spoil(path, "UTF-16")
    app = start(path)
    home = Home(app)
    app.state.fail(errors.make_error(errors.MIC_MISSING))
    home.refresh()
    path.rename(path.with_name("old.txt"))
    home.refresh()
    assert home.words() == [] and home.words_problem() == ""
    assert home.notices[t.TAB_DICTIONARY] == ""   # the page says "No words yet."
    assert app.state.snapshot().error.kind == errors.MIC_MISSING   # that one is still true
    home.act(m.A_ADD, "Koramangala")
    assert [w.word for w in home.words()] == ["Koramangala"]
    assert home.notices[t.TAB_DICTIONARY] == t.WORD_ADDED.format(word="Koramangala")
    assert "Koramangala" in app.engine.session.transcriber.initial_prompt
    assert not app.engine.waits_for_words


# ---- a file from a newer Sayso ---------------------------------------------------------------------

NEWER = f"# sayso: format 2\n{WORDS}"


def write_private(path, text):
    path.write_text(text, encoding="utf-8")
    path.chmod(0o600)
    return look(path)


@EVERY_CHANGE
@pytest.mark.parametrize("line", [
    "# sayso: format 2", "  #  sayso:  format  12 ", "# sayso: format two", "# sayso: format 1.5",
    "# sayso: format 0", "# sayso: format", "# sayso: format 1 or 2",
    "# sayso: format 1\n# sayso: format 2", "# sayso: format 2\n# sayso: format 1"])
def test_a_file_from_a_newer_sayso_is_used_and_never_written(line, change, start, paths):
    """The same for a number that Sayso cannot read, and wherever in the file the line is."""
    path = paths["vocab"]
    before = write_private(path, f"{WORDS}{line}\n")
    app = start(path)
    assert app.state.snapshot().error is None and has_the_words(app)
    home, _, shell, _ = make(paths)
    shell.alert_answer = True
    home.refresh()
    assert home.act(*change)
    assert home.notices[t.TAB_DICTIONARY] == t.DICTIONARY_NEWER_NOT_CHANGED
    assert not home.word_added
    assert [w.word for w in home.words()] == ["Meera Iyer", "Kavya Labs"]
    assert "newer" in home.words_note() and home.words_problem() == ""
    assert look(path) == before


@pytest.mark.parametrize("line", [
    "# sayso: format 1", "#  sayso:  format  1  ", "# Format: one name per line",
    "# Format: Name = alias, alias", "# format: 2", "# Sayso format: see the README",
    "# sayso: formatted by hand"])
def test_the_format_that_sayso_knows_and_a_comment_of_your_own_lock_nothing(line, tmp_path):
    path = tmp_path / "vocabulary.txt"
    path.write_text(f"{line}\n{WORDS}", encoding="utf-8")
    dictionary.add_word(path, "Koramangala")
    assert dictionary.remove_all(path) == 3
    assert path.read_text(encoding="utf-8") == f"{line}\n"


def test_a_new_file_names_its_format(tmp_path):
    path = tmp_path / "vocabulary.txt"
    dictionary.add_word(path, "Koramangala")
    assert "# sayso: format 1" in path.read_text(encoding="utf-8").splitlines()
    assert "`# sayso: format 1`" in SETTINGS


def test_the_page_follows_a_file_whose_format_changes(paths):
    paths["vocab"].write_text(WORDS, encoding="utf-8")
    home, *_ = make(paths)
    home.refresh()
    assert home.words_note() == ""
    paths["vocab"].write_text(NEWER, encoding="utf-8")
    home.refresh()
    assert "vocabulary.txt" in home.words_note() and len(home.words()) == 2
    paths["vocab"].write_text(WORDS, encoding="utf-8")
    home.refresh()
    home.act(m.A_ADD, "Koramangala")
    assert home.words_note() == "" and len(home.words()) == 3


# ---- the commands ----------------------------------------------------------------------------------

EVERY_COMMAND = pytest.mark.parametrize("command", [
    ["run"], ["once", "--print", "--file"], ["bench", "--fixtures"], ["vocab"], ["vocab", "--check"]],
    ids=" ".join)


@pytest.fixture
def run_command(tmp_path, monkeypatch, capsys):
    """Run a command with the words at `path`: its exit status, what it prints and what it says."""
    def run(command, path):
        wav = tmp_path / "a.wav"
        write_wav(wav)
        if command == ["run"]:
            monkeypatch.setattr(cli, "build_session", lambda cfg, **kw: StubSession())
        args = {"once": [str(wav)], "bench": [str(tmp_path / "none")]}.get(command[0], [])
        code = cli.main([*command, *args, "--config", str(tmp_path / "none.toml"),
                         "--set", f"stt.vocabulary_path={path}", "--set", "stt.backend=whisper",
                         "--set", f"history.path={tmp_path / 'history.jsonl'}"])
        return (code, *capsys.readouterr())

    monkeypatch.setattr(cli, "free_ram_gb", lambda: 8.0)
    monkeypatch.setattr(cli, "run_hotkey_loop", lambda chord, mode, session: None)
    monkeypatch.setattr(cli, "make_transcriber",
                        lambda cfg: factories.make_transcriber(cfg) and FakeT())
    monkeypatch.setattr(cli, "make_refiner", lambda cfg: FakeR())
    return run


@EVERY
@EVERY_COMMAND
def test_a_command_says_it_in_one_line(command, how, tmp_path, run_command):
    """And goes on, unless showing the words is all it does."""
    path = tmp_path / "vocabulary.txt"
    before = spoil(path, how)
    code, out, err = run_command(command, path)
    (line,) = err.splitlines()
    assert line.startswith(f"vocabulary: {path} ") and ("UTF-8" in line) == (how in NOT_AS_TEXT)
    if command[0] == "vocab":
        assert code == 1 and out == ""
    else:
        assert code == 0 and out
    assert look(path) == before


@EVERY_COMMAND
def test_a_command_uses_a_file_from_a_newer_sayso_and_says_so(command, tmp_path, run_command):
    path = tmp_path / "vocabulary.txt"
    before = write_private(path, NEWER)
    code, out, err = run_command(command, path)
    (line,) = err.splitlines()
    assert line.startswith(f"vocabulary: {path} ") and "newer" in line
    assert code == 0 and out and ("Kavya Labs" in out) == (command[0] == "vocab")
    assert look(path) == before


# ---- who can read the file -------------------------------------------------------------------------

@pytest.fixture
def usual_umask():
    """What macOS gives every account: a new file can be read by everyone."""
    before = os.umask(0o022)
    yield
    os.umask(before)


def mode(path):
    return stat.S_IMODE(path.stat().st_mode)


def deleted_while_a_word_is_added(path):
    seed_vocabulary(path)
    path.unlink()
    dictionary._write(path, ["Meera"])


@pytest.mark.parametrize("make_one", [
    seed_vocabulary, lambda path: dictionary.add_word(path, "Meera"), deleted_while_a_word_is_added],
    ids=["at a start", "with a word", "deleted while a word is added"])
def test_a_new_file_can_be_read_by_its_owner_only(make_one, tmp_path, usual_umask):
    path = tmp_path / "new" / "vocabulary.txt"
    make_one(path)
    assert mode(path) == 0o600


@pytest.mark.parametrize("text", [WORDS, NEWER], ids=["format 1", "from a newer Sayso"])
def test_the_file_that_an_earlier_version_made_becomes_private_at_the_next_start(text, start,
                                                                                usual_umask):
    path = config.DEFAULT_VOCABULARY_PATH
    path.write_text(text, encoding="utf-8")
    before = path.stat()
    assert mode(path) == 0o644
    start(path)
    assert mode(path) == 0o600
    assert path.read_text(encoding="utf-8") == text and path.stat().st_mtime_ns == before.st_mtime_ns


@pytest.mark.parametrize("chosen", [0o640, 0o604, 0o664, 0o400])
def test_a_mode_that_somebody_chose_stays(chosen, start):
    path = config.DEFAULT_VOCABULARY_PATH
    path.write_text(WORDS, encoding="utf-8")
    path.chmod(chosen)
    start(path)
    dictionary.add_word(path, "Koramangala")
    assert mode(path) == chosen


@pytest.mark.parametrize("place", LINKS[1:])
def test_a_linked_folder_with_no_file_yet_gets_one(place, start, tmp_path, monkeypatch):
    own = tmp_path / "Kavya" / "sayso" / "vocabulary.txt"
    own.parent.mkdir(parents=True)
    path = reached_by(place, own, monkeypatch)
    assert parse_vocabulary(path).unreadable == "", "the link leads somewhere: no file yet"
    app = start(path)
    assert app.state.snapshot().error is None
    assert mode(own) == 0o600 and "payment" in load_vocabulary(own)


@EVERY_PLACE
def test_a_file_in_a_folder_of_your_own_keeps_its_mode(place, start, tmp_path, monkeypatch,
                                                       usual_umask):
    own = tmp_path / "Kavya" / "sayso" / "vocabulary.txt"
    own.parent.mkdir(parents=True)
    own.write_text(WORDS, encoding="utf-8")
    path = reached_by(place, own, monkeypatch)
    start(path)
    dictionary.add_word(path, "Koramangala")
    assert mode(own) == 0o644 and "Koramangala" in own.read_text(encoding="utf-8")


def test_a_home_folder_that_is_reached_by_a_link_is_a_home_folder(start, tmp_path, monkeypatch,
                                                                  usual_umask):
    """On another disk, say. Nobody chose a folder for this file with that."""
    folder = tmp_path / "Volumes" / "Kavya" / ".config" / "sayso"
    folder.mkdir(parents=True)
    (tmp_path / "home").symlink_to(tmp_path / "Volumes" / "Kavya")
    path = tmp_path / "home" / ".config" / "sayso" / "vocabulary.txt"
    monkeypatch.setattr(config, "DEFAULT_VOCABULARY_PATH", path)
    path.write_text(WORDS, encoding="utf-8")
    assert mode(path) == 0o644
    start(path)
    assert mode(path) == 0o600
