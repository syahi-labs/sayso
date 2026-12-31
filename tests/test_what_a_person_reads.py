"""What a person can read, where and for how long, when macOS does not let go of the microphone after
a dictation: every end of the last dictation, times all that can happen beside it (evening.py).

Two rules. Nobody knows less than without the message about the microphone: each line of the menu,
of the recording bar and of VoiceOver is still there, and for as long. And a click on Restart Sayso
takes no words and no reason away before a person could read them.

Left out, for they can't happen: a press that waits or is refused while the last dictation is still
being transcribed (it is dropped), Esc after a click on Restart Sayso (a press is refused at once
then), and Restart Sayso while Sayso isn't ready (there is no such button)."""
import pytest

from evening import LOOK_S, OK, Evening
from sayso.app import bar_model as bm
from sayso.recorder import ENDED
from sayso.status import INTERRUPTED_TEXT

STUCK, NO_SOUND = "macOS did not let go of the microphone", "No sound from the microphone"
RECORDS = {
    "pasted": OK,
    "pasted, limited access": OK,
    "copied, no text field": {**OK, "code": "copied_no_field"},
    "copied, limited access": {**OK, "injected": False, "code": "copied_limited"},
    "copied, no access": {**OK, "injected": False, "code": "copied_not_allowed"},
    "no speech": {"status": "empty"},
    "filler words": {"status": "ok", "refined": "", "injected": False, "raw": "um"},
    "too unsure": {"status": "low_confidence", "injected": False, "raw": "kal"},
    "too unsure, limited access": {"status": "low_confidence", "injected": False, "raw": "kal"},
    "failed, limited access": {"status": "error", "error": "boom"},
    "failed": {"status": "error", "error": "MemoryError: out of memory"},
    "failed otherwise": {"status": "error", "error": "boom"},
    "cancelled": {"status": "cancelled", "audio_s": 1.2},
    "cancelled without sound": {"status": "cancelled", "audio_s": 0.0},
    "pasted, interrupted": {**OK, "interrupted": ENDED},
    "copied, interrupted": {**OK, "code": "copied_no_field", "interrupted": ENDED},
    "copied, limited access, interrupted": {**OK, "injected": False, "code": "copied_limited",
                                            "interrupted": ENDED},
    "no speech, interrupted": {"status": "empty", "interrupted": ENDED},
    "filler words, interrupted": {"status": "ok", "refined": "", "injected": False, "raw": "um",
                                  "interrupted": ENDED},
    "too unsure, interrupted": {"status": "low_confidence", "injected": False, "raw": "kal",
                                "interrupted": ENDED},
    "none so far": {},
    "never ends": None,
}
ACCESS = {"pasted, limited access": "limited", "copied, limited access": "limited",
          "copied, limited access, interrupted": "limited",
          "copied, no access": "missing", "too unsure, limited access": "limited",
          "failed, limited access": "limited"}

# What happens: (until the result, until macOS lets go or None, [(when, what)]).
BESIDE = {
    "nothing": (0.6, None, ()),
    "it is still being transcribed": (6, None, ()),
    "macOS lets go": (0.6, 5, ()),
    "macOS lets go before the result": (6, 5, ()),
    "macOS lets go after a slow result": (6, 9, ()),
    "a press is refused at once": (0.6, None, ((11, "press"),)),
    "a press is refused at once, macOS lets go soon": (0.6, 14.4, ((11, "press"),)),
    "a press is refused at once, macOS lets go late": (0.6, 21, ((11, "press"),)),
    "a press is refused right after the result": (10.4, 21, ((11, "press"),)),
    "a press waits in vain": (0.6, None, ((1, "press"),)),
    "a press waits in vain, macOS lets go right after": (0.6, 4.2, ((1, "press"),)),
    "a press waits in vain, macOS lets go soon": (0.6, 9, ((1, "press"),)),
    "a press waits in vain, macOS lets go late": (0.6, 16, ((1, "press"),)),
    "two presses wait in vain": (0.6, 12, ((1, "press"), (5, "press"))),
    "a press waits and records": (0.6, 3.4, ((1, "press"),)),
    "a press records after macOS let go": (0.6, 4, ((5, "press"),)),
    "a press let go at once": (0.6, None, ((3.4, "press"), (3.8, "release"))),
    "a press is dropped": (6, None, ((4, "press"),)),
    "Esc on a waiting press": (0.6, None, ((1, "press"), (2, "esc"))),
    "Esc on a waiting press, later": (0.6, None, ((5, "press"), (6, "esc"))),
    "Esc on a waiting press, macOS lets go soon": (0.6, 9, ((5, "press"), (6, "esc"))),
    "Use Original copies": (0.6, None, ((7, "original"),)),
    "Use Original after Esc on a waiting press": (
        0.6, None, ((1, "press"), (2, "esc"), (7, "original"))),
    "Use Original after a press that waited in vain": (0.6, None, ((1, "press"), (7, "original"))),
    "Use Original right before macOS lets go": (0.6, 21, ((11, "press"), (19.6, "original"))),
    "Use Original while it is being transcribed": (6, None, ((4, "original"),)),
    "Use Original while a press waits": (0.6, None, ((3.4, "press"), (4.4, "original"))),
    "Use Original with nothing to use": (0.6, None, ((7, "no_original"),)),
    "Use Original with nothing to use, after Esc on a waiting press": (
        0.6, None, ((1, "press"), (2, "esc"), (7, "no_original"))),
    "Sayso ended and was started again": (0.6, None, ((8, "again"),)),
    "Esc on a waiting press, and a new start": (
        0.6, None, ((1, "press"), (2, "esc"), (8, "again"))),
}
NO_NEWS = ("Ready. Hold", "Listening…", "Try Again", "Finish Setup…")
CANNOT_PASTE = "Sayso cannot paste: it needs full access"
BUSY = "Still working on the last dictation. Try again in a moment."


def evening(monkeypatch, ended, beside, **kw):
    takes, hangs, does = beside
    this = Evening(monkeypatch, paste=ACCESS.get(ended, "full"), **kw)
    this.dictation(RECORDS[ended], takes, hangs)
    for when, what in does:
        this.at(when, getattr(this, what))
    return this


def news(lines: tuple[str, ...]) -> set[str]:
    """What there is to learn from these lines. Three things can be said in two ways."""
    if not lines:
        return set()
    if lines[0] == NO_SOUND:
        return {"the press heard nothing"}
    out = {line for line in lines if not line.startswith(NO_NEWS)}
    if lines[0] == STUCK:
        out.add("the press heard nothing")
    if BUSY in out or "still being transcribed" in str(lines):
        out = out - {BUSY} | {"Transcribing…"}
    if any(line.startswith("Copied, not pasted: Sayso has") for line in lines):
        out.add(CANNOT_PASTE)
    return out


def seconds(looks, show: str, *lines: str) -> float:
    """How long the recording bar says one of these."""
    return LOOK_S * sum(look.bars[show].label in lines for look in looks)


@pytest.mark.parametrize("history", [True, False], ids=["history", "no history"])
@pytest.mark.parametrize("beside", BESIDE)
@pytest.mark.parametrize("ended", RECORDS)
def test_nobody_knows_less_because_of_the_message(ended, beside, history, monkeypatch):
    """The same evening twice: with a Sayso that knows nothing of a stuck microphone, and with this
    one. Whatever stood there then stands there now, at the same moment."""
    with monkeypatch.context() as before:
        old = evening(before, ended, BESIDE[beside], knows=False, history=history).until(26)
    new = evening(monkeypatch, ended, BESIDE[beside], history=history).until(26)
    assert STUCK not in str(old.looks) and STUCK in str(new.looks)
    assert [look.time for look in old.looks] == [look.time for look in new.looks]
    for was, now in zip(old.looks, new.looks):
        gone = news(was.menu) - news(now.menu)
        assert not gone, f"{gone} is not in the menu at {now.time}: {now.menu}"
        if "Listening…" not in was.menu:        # the old one goes on asking for a microphone
            assert now.rest == was.rest
        for show, view in was.bars.items():     # a problem may come a little earlier or later
            if view.label and view.state != bm.ATTENTION:
                assert now.bars[show].label == view.label, (now.time, show)
    # The bar has just said why this text was not pasted, and the new line needs its time. The menu
    # says it again.
    known = {CANNOT_PASTE} if ended == "copied, limited access, interrupted" else set()
    for show in new.bars:
        for line in {look.bars[show].label for look in old.looks} - {""} - known:
            same = (NO_SOUND, STUCK) if line == NO_SOUND else (line,)
            assert seconds(new.looks, show, *same) > seconds(old.looks, show, line) - 1.5 * LOOK_S
    for line in {look.said for look in old.looks} - {"", NO_SOUND} - known:
        assert line in {look.said for look in new.looks}


@pytest.mark.parametrize("opens", [(5,), (13,), (8.6, 22)], ids=str)
@pytest.mark.parametrize("beside", BESIDE)
@pytest.mark.parametrize("ended", ACCESS)
def test_nobody_knows_less_when_the_menu_is_opened_now_and_then(ended, beside, opens, monkeypatch):
    """Only the open menu asks macOS about the access, so the problem waits behind the message."""
    with monkeypatch.context() as before:
        old = evening(before, ended, BESIDE[beside], knows=False, opens=opens).until(26)
    new = evening(monkeypatch, ended, BESIDE[beside], opens=opens).until(26)
    assert sum(bool(look.menu) for look in new.looks) == len(opens)
    for was, now in zip(old.looks, new.looks):
        assert not news(was.menu) - news(now.menu), (now.time, was.menu, now.menu)
        for show, view in was.bars.items():
            if view.label and view.state != bm.ATTENTION:
                assert now.bars[show].label == view.label, (now.time, show)


@pytest.mark.parametrize("ended", RECORDS)
def test_nothing_old_stands_beside_the_message(ended, monkeypatch):
    """The end that hangs belongs to a later recording. What came of the dictation before that is
    old by then: the menu says no more of it than it would without the message."""
    beside = (0.6, 0.8, ((9, "combination"),))
    with monkeypatch.context() as before:
        old = evening(before, ended, beside, knows=False).until(26)
    new = evening(monkeypatch, ended, beside).until(26)
    assert STUCK in new.looks[-1].menu
    for was, now in zip(old.looks, new.looks):
        if STUCK in now.menu:
            assert set(now.menu[3:]) <= set(was.menu), now.time


SAFE = [ended for ended in RECORDS if ended.startswith(("pasted", "copied"))]


@pytest.mark.parametrize("beside", [
    "nothing", "a press waits in vain", "a press is refused at once", "Esc on a waiting press"])
@pytest.mark.parametrize("ended", RECORDS)
def test_menu_and_terminal_say_of_the_last_dictation_what_is_true(ended, beside, monkeypatch):
    this = evening(monkeypatch, ended, BESIDE[beside]).until(15)
    last = ("Your last dictation is safe." if ended in SAFE else
            "Your last dictation is still being transcribed." if ended == "never ends" else "")
    for said in (this.looks[-1].menu[1], this.terminal()):
        assert last in said and ("dictation" in said) == bool(last)


@pytest.mark.parametrize("phase", ["starting", "needs_setup", "stopped"])
@pytest.mark.parametrize("ended", RECORDS)
def test_while_sayso_is_not_ready_nothing_is_different(ended, phase, monkeypatch):
    """The settings were changed, say, and Sayso starts again while it still writes."""
    def looks(m, knows):
        this = evening(m, ended, BESIDE["it is still being transcribed"], knows=knows)
        this.perms.im = phase != "needs_setup"      # with all that it needs, it would start
        getattr(this.state, phase)()
        return this.until(12).looks
    with monkeypatch.context() as before:
        old = looks(before, False)
    assert looks(monkeypatch, True) == old


CLICKS = {
    "before the result": (6, None, ((4, "click"),)),
    "before it, a press meanwhile": (6, None, ((4, "click"), (5, "press"))),
    "before it, a press right after it": (6, None, ((4, "click"), (6.1, "press"))),
    "before it, a press a second after it": (6, None, ((4, "click"), (7, "press"))),
    "before it, macOS lets go meanwhile": (6, 5, ((4, "click"),)),
    "before it, macOS lets go after it": (6, 7, ((4, "click"),)),
    "right after the result": (6, None, ((6.2, "click"),)),
    "a second and a half after it": (6, None, ((7.5, "click"),)),
    "three seconds after it": (6, None, ((9, "click"),)),
    "long after it": (0.6, None, ((20, "click"),)),
    "after it and a refused press": (10.4, None, ((11, "press"), (11.6, "click"))),
    "after it and Esc on a waiting press": (
        3.2, None, ((3.4, "press"), (4, "esc"), (4.2, "click"))),
    "long after it, right after a refused press": (0.6, None, ((11, "press"), (11.6, "click"))),
    "while a press waits, right after it": (3.2, None, ((3.4, "press"), (3.6, "click"))),
    "while a press waits, a moment later": (3.2, None, ((3.4, "press"), (4.8, "click"))),
}
COPIED = ("Copied. Press Command-V to paste.", "Copied. Press Command-V to paste", bm.COPIED_HOLD_S)
CLICKS |= {f"{when}, on the bar": (takes, hangs, tuple(
    (at, "click_the_bar" if what == "click" else what) for at, what in does))
    for when, (takes, hangs, does) in CLICKS.items()}
TO_READ = {     # during a restart: the menu, the bar, for how long
    "copied, no text field": COPIED, "copied, limited access": COPIED, "copied, no access": COPIED,
    "no speech": ("No speech detected. Nothing was pasted.", "No speech detected",
                  bm.NO_SPEECH_HOLD_S),
    "filler words": ("Restarting…", "Nothing pasted", bm.NO_SPEECH_HOLD_S)}
UNSURE = "Sayso was not sure what you said. Nothing was pasted."
WHY = {"too unsure": UNSURE, "too unsure, limited access": UNSURE,
       "failed": "Your Mac is low on memory", "failed otherwise": "Something went wrong",
       "failed, limited access": "Something went wrong"}


@pytest.mark.parametrize("clicked", CLICKS)
@pytest.mark.parametrize("ended", [ended for ended in RECORDS
                                   if ended != "never ends" and "interrupted" not in ended])
def test_a_restart_takes_no_words_and_no_reason_away_unread(ended, clicked, monkeypatch):
    result, _, does = CLICKS[clicked]
    click = next(when for when, what in does if "click" in what)
    this = evening(monkeypatch, ended, CLICKS[clicked]).until(40)
    if ended == "none so far":
        assert this.ended == click
        return
    since = [look for look in this.looks if look.time >= max(click, result)]
    if ended in WHY and click < result + 2:         # nobody can know yet that it came to nothing
        assert this.ended is None and "Restarting…" not in since[-1].menu
        # Once macOS let go, the menu is as without the message: there, missing access comes first.
        why = CANNOT_PASTE if ended == "too unsure, limited access" and "lets go" in clicked \
            else WHY[ended]
        assert all(why in look.menu for look in since)
        assert ("Restart Sayso" in since[-1].menu) == ("lets go" not in clicked)
        return
    menu, label, reads = TO_READ.get(ended, ("Restarting…", None, 0))
    assert this.ended == pytest.approx(max(click, result + reads), abs=0.3)
    for look in since[1:]:      # it asks ten times a second whether the result is there
        assert look.menu == (menu,)
        if label:
            assert {show: view.label for show, view in look.bars.items()} == {
                bm.SHOW_ALWAYS: label, bm.SHOW_WHILE_DICTATING: label, bm.SHOW_OFF: ""}
    if label and len(since) > 1:
        assert label in " ".join(look.said for look in this.looks)


@pytest.mark.parametrize("clicked", CLICKS)
@pytest.mark.parametrize("ended", [ended for ended in RECORDS if "interrupted" in ended])
def test_a_restart_waits_until_a_person_could_read_that_the_microphone_was_interrupted(
        ended, clicked, monkeypatch):
    result, _, does = CLICKS[clicked]
    click = next(when for when, what in does if "click" in what)
    this = evening(monkeypatch, ended, CLICKS[clicked]).until(40)
    since = [look for look in this.looks if look.time >= max(click, result)]
    if ended == "too unsure, interrupted" and click < result + 2:       # it stays open and says why
        assert this.ended is None
        assert all(UNSURE in look.menu and INTERRUPTED_TEXT in look.menu for look in since)
        return
    # What to press, or that there is no text, comes first.
    before, held = {"copied, interrupted": ([COPIED[1]], bm.COPIED_HOLD_S),
                    "copied, limited access, interrupted": (    # why not, until the click
                        [COPIED[1]], min(max(click - result, bm.COPIED_HOLD_S), bm.ATTENTION_HOLD_S)),
                    "filler words, interrupted": ([bm.LABEL_NOTHING_PASTED], bm.NO_SPEECH_HOLD_S),
                    "no speech, interrupted": ([bm.LABEL_NO_SPEECH], bm.NO_SPEECH_HOLD_S),
                    "too unsure, interrupted": ([bm.LABEL_NOTHING_PASTED], bm.NO_SPEECH_HOLD_S),
                    }.get(ended, ([], 0.0))
    line = {"copied, interrupted": COPIED[0], "no speech, interrupted": TO_READ["no speech"][0],
            "copied, limited access, interrupted": COPIED[0],
            "filler words, interrupted": "Only filler words. Nothing was pasted.",
            "too unsure, interrupted": UNSURE}.get(ended, "Restarting…")
    assert this.ended == pytest.approx(max(click, result + held + bm.INTERRUPTED_HOLD_S), abs=0.4)
    since = since[1:]           # it asks ten times a second whether the result is there
    assert {look.menu for look in since} <= {(line, INTERRUPTED_TEXT)}
    if this.ended > click + 1:
        assert INTERRUPTED_TEXT in " ".join(look.said for look in this.looks)
    for show in (bm.SHOW_ALWAYS, bm.SHOW_WHILE_DICTATING):
        says = [label for i, look in enumerate(since) if (label := look.bars[show].label)
                != (since[i - 1].bars[show].label if i else None)]
        assert this.ended < click + 1.5 or says in (
            [bm.LABEL_INTERRUPTED], [*before, bm.LABEL_INTERRUPTED])
        left = this.ended - max(click, result + held)       # it has all of that to be read
        assert seconds(since, show, bm.LABEL_INTERRUPTED) >= left - 0.6


@pytest.mark.parametrize("does", [(), ((7, "no_original"),)], ids=["nothing else", "a line on top"])
@pytest.mark.parametrize("access", ["full", "limited", "missing"])
@pytest.mark.parametrize("ended, line", [
    ("no speech, interrupted", "No speech detected. Nothing was pasted."),
    ("filler words, interrupted", "Only filler words. Nothing was pasted."),
    ("too unsure, interrupted", UNSURE)])
def test_the_menu_says_that_there_is_no_text_whatever_else_it_says(
        ended, line, access, does, monkeypatch):
    this = Evening(monkeypatch, paste=access).dictation(RECORDS[ended], 0.6, 0.1)
    for when, what in does:
        this.at(when, getattr(this, what))
    since = [look for look in this.until(12).looks if look.time > 0.6]
    for look in since:
        assert (CANNOT_PASTE in look.menu) == (access != "full")
        assert look.menu.count(line) == look.menu.count(INTERRUPTED_TEXT) == 1
        assert look.menu.index(line) == look.menu.index(INTERRUPTED_TEXT) - 1


@pytest.mark.parametrize("beside", BESIDE)
@pytest.mark.parametrize("ended", ["copied, interrupted", "copied, limited access, interrupted"])
def test_the_menu_says_where_the_text_is_whatever_else_it_says(ended, beside, monkeypatch):
    """Review round 4: with limited access a press beside a stuck microphone can take the place of
    the dictation's own problem in the menu. Wherever the menu says that the microphone was
    interrupted, it has said before that where the text is."""
    where = (COPIED[0], "Copied, not pasted: Sayso has limited access")
    for look in evening(monkeypatch, ended, BESIDE[beside]).until(26).looks:
        if INTERRUPTED_TEXT in look.menu:
            before = look.menu[:look.menu.index(INTERRUPTED_TEXT)]
            assert any(line in before for line in where), (look.time, look.menu)


def test_a_dictation_that_never_ends_takes_two_clicks_and_the_menu_says_so(monkeypatch):
    this = evening(monkeypatch, "never ends", (0, None, ((4, "click"), (600, "click")))).until(700)
    menus = [menu for menu, *_ in this.runs(lambda look: look.menu)]
    assert menus == [("Transcribing…",), (
        STUCK, "Sayso can't hear you. Your last dictation is still being transcribed.",
        "Restart Sayso"), ("Restarting…",), (
        STUCK, "Sayso can't hear you. Your last dictation is still being transcribed.",
        "Click Restart Sayso again to restart without it.", "Restart Sayso")]
    assert this.ended == 600
