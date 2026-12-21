"""The local fix-rate counters: counting, persistence, a damaged file, reset, the menu line, the
stats command, and that no text ever reaches the file."""
import dataclasses
import json
import os
import stat
from datetime import date

import pytest

from app_fakes import FakeLogin, FakePermissions, FakeShell, FakeSource, run_now
from fakes import FakeRefiner, FakeTranscriber, build, with_ollama_refiner
from sayso import cli, fixcounts
from sayso.app import controller as ctl, menu_model as mm
from sayso.app.state import AppState
from sayso.config import Config
from sayso.styles import StyleResolver

DAY = date(2026, 12, 21)   # a Monday, ISO week 2026-W52


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


def pasted(audio_s=2.0, total_ms=500, refine="basic", stt="whispercpp", **extra):
    rec = {"status": "ok", "injected": True, "audio_s": audio_s,
           "latency_ms": {"total": total_ms}, "refine_backend": refine, "stt_backend": stt}
    rec.update(extra)
    return rec


def counter(tmp_path, clock=None, day=DAY, enabled=True):
    return fixcounts.FixCounts(tmp_path / "fix-counts.json", enabled=enabled,
                               clock=clock or Clock(), today=lambda: day)


def cfg_at(tmp_path, **history):
    cfg = Config()
    return dataclasses.replace(cfg, history=dataclasses.replace(
        cfg.history, path=tmp_path / "history.jsonl", **history))


# ---- counting ---------------------------------------------------------------------------------

def test_a_dictation_started_within_30_s_of_a_paste_marks_that_paste_fixed(tmp_path):
    clock = Clock()
    c = counter(tmp_path, clock)
    c.observe(pasted())
    clock.t += 20   # the next recording ends 20 s later: it started 20 - 2.5 = 17.5 s after
    c.observe(pasted())
    assert c.this_week() == {"pasted": 2, "fixed": 1}


def test_a_dictation_started_after_the_window_is_not_a_fix(tmp_path):
    clock = Clock()
    c = counter(tmp_path, clock)
    c.observe(pasted())
    clock.t += 60
    c.observe(pasted())
    assert c.this_week() == {"pasted": 2, "fixed": 0}


def test_the_window_runs_from_when_the_next_recording_started_not_when_it_ended(tmp_path):
    clock = Clock()
    c = counter(tmp_path, clock)
    c.observe(pasted())
    # Ends 38 s after the paste, but 6 s of audio and 3 s of work mean it began 29 s after.
    clock.t += 38
    c.observe(pasted(audio_s=6.0, total_ms=3000))
    assert c.this_week()["fixed"] == 1


def test_each_paste_counts_as_fixed_at_most_once(tmp_path):
    clock = Clock()
    c = counter(tmp_path, clock)
    for _ in range(3):
        c.observe(pasted())
        clock.t += 10
    # three pastes in a row: the first two were each said again, the last one was kept
    assert c.this_week() == {"pasted": 3, "fixed": 2}


def test_only_pasted_dictations_count(tmp_path):
    clock = Clock()
    c = counter(tmp_path, clock)
    c.observe(pasted())
    clock.t += 5
    for rec in ({"status": "empty"}, {"status": "error", "error": "boom"},
                {"status": "low_confidence", "injected": False},
                pasted(injected=False, inject_skipped="shutdown"),
                {"status": "ok", "injected": False, "inject_skipped": "nothing_to_paste"}):
        c.observe(rec)
    assert c.this_week() == {"pasted": 1, "fixed": 0}
    # a failed retry does not break the chain: the next paste still fixes the first
    clock.t += 5
    c.observe(pasted())
    assert c.this_week() == {"pasted": 2, "fixed": 1}


def test_counts_break_down_by_tier_and_backend_with_the_fix_on_the_fixed_paste(tmp_path):
    clock = Clock()
    c = counter(tmp_path, clock)
    c.observe(pasted(refine="smart", stt="whispercpp"))
    clock.t += 10
    c.observe(pasted(refine="openai", stt="remote"))
    clock.t += 100
    c.observe(pasted(refine="server:hinglish-7b", stt="whisper(fallback)"))
    clock.t += 100
    c.observe(pasted(refine="something-new", stt="other-engine"))
    week = c.load()["weeks"]["2026-W52"]
    assert week["tiers"] == {"smart": {"pasted": 1, "fixed": 1}, "power": {"pasted": 1, "fixed": 0},
                             "server": {"pasted": 1, "fixed": 0}, "other": {"pasted": 1, "fixed": 0}}
    assert week["backends"] == {"whispercpp": {"pasted": 1, "fixed": 1},
                                "remote": {"pasted": 1, "fixed": 0},
                                "fallback": {"pasted": 1, "fixed": 0},
                                "other": {"pasted": 1, "fixed": 0}}
    # a server's model name never reaches the file, only the word "server"
    assert "hinglish-7b" not in c.path.read_text(encoding="utf-8")


def test_weeks_are_kept_apart_and_the_total_spans_them(tmp_path):
    clock = Clock()
    c = counter(tmp_path, clock)
    c.observe(pasted())
    later = fixcounts.FixCounts(c.path, clock=clock, today=lambda: date(2027, 1, 4))
    later.observe(pasted())
    data = later.load()
    assert set(data["weeks"]) == {"2026-W52", "2027-W01"}
    assert data["total"] == {"pasted": 2, "fixed": 0}
    assert later.this_week() == {"pasted": 1, "fixed": 0}


def test_old_weeks_drop_out_of_the_file(tmp_path):
    c = counter(tmp_path)
    data = fixcounts.empty()
    for n in range(1, 41):
        data["weeks"][f"2026-W{n:02d}"] = {"pasted": 1, "fixed": 0, "tiers": {}, "backends": {}}
    c.path.write_text(json.dumps(data), encoding="utf-8")
    c.observe(pasted())
    weeks = sorted(c.load()["weeks"])
    assert len(weeks) == fixcounts.KEEP_WEEKS
    assert weeks[-1] == "2026-W52" and "2026-W01" not in weeks


# ---- persistence ------------------------------------------------------------------------------

def test_counts_survive_a_restart_and_the_file_is_private(tmp_path):
    clock = Clock()
    c = counter(tmp_path, clock)
    c.observe(pasted())
    clock.t += 10
    c.observe(pasted())
    again = counter(tmp_path, Clock(5000.0))
    assert again.this_week() == {"pasted": 2, "fixed": 1}
    assert stat.S_IMODE(os.stat(c.path).st_mode) == 0o600
    # no temp file left; the lock file stays, as history.jsonl.lock does
    assert sorted(p.name for p in tmp_path.iterdir()) == ["fix-counts.json", "fix-counts.json.lock"]
    lock = os.stat(tmp_path / "fix-counts.json.lock")
    assert stat.S_IMODE(lock.st_mode) == 0o600 and lock.st_size == 0


def test_a_restart_starts_a_fresh_window(tmp_path):
    clock = Clock()
    counter(tmp_path, clock).observe(pasted())
    clock.t += 5
    counter(tmp_path, clock).observe(pasted())   # a new process: the last paste is not known
    assert counter(tmp_path).this_week() == {"pasted": 2, "fixed": 0}


def test_with_history_off_nothing_is_written(tmp_path):
    c = counter(tmp_path, enabled=False)
    c.observe(pasted())
    assert not c.path.exists()


def test_a_disk_problem_never_reaches_dictation(tmp_path):
    (tmp_path / "fix-counts.json").mkdir()   # the file's name is taken by a folder
    c = counter(tmp_path)
    c.observe(pasted())   # must not raise
    assert c.this_week() == {"pasted": 0, "fixed": 0}


# ---- a damaged file ---------------------------------------------------------------------------

def test_a_damaged_file_reads_as_empty_and_is_replaced_on_the_next_paste(tmp_path):
    path = tmp_path / "fix-counts.json"
    for junk in (b"\x00\xff not json", b"[1, 2, 3]", b'{"version": 99, "total": {"pasted": 5}}',
                 b'{"version": 1, "total": "lots", "weeks": []}', b"",
                 b'{"version": true, "total": {"pasted": 5}}',
                 b'{"version": 1.0, "total": {"pasted": 5}}',
                 b"[" * 100_000 + b"]" * 100_000,     # RecursionError in json.loads
                 b'{"version": 1, "weeks": ' + b"[" * 100_000 + b"}"):
        path.write_bytes(junk)
        c = counter(tmp_path)
        assert c.load() == fixcounts.empty()
        c.observe(pasted())
        assert c.load()["total"] == {"pasted": 1, "fixed": 0}


def test_odd_values_and_unknown_keys_are_dropped_on_load(tmp_path):
    c = counter(tmp_path)
    c.path.write_text(json.dumps({
        "version": 1, "note": "anything written here by hand", "total": {"pasted": 4, "fixed": 9},
        "weeks": {
            "2026-W52": {"pasted": 3, "fixed": -1, "extra": "x",
                         "tiers": {"basic": {"pasted": True, "fixed": 1}, "Kavya Labs": {"pasted": 1}},
                         "backends": {"whispercpp": {"pasted": "2"}}},
            "not a week": {"pasted": 1},
            "2026-W51": "nope",
        }}), encoding="utf-8")
    data = c.load()
    assert data == {"version": 1, "total": {"pasted": 4, "fixed": 4},
                    "weeks": {"2026-W52": {"pasted": 3, "fixed": 0,
                                           "tiers": {"basic": {"pasted": 0, "fixed": 0}},
                                           "backends": {"whispercpp": {"pasted": 0, "fixed": 0}}}}}
    c.observe(pasted())
    assert "Kavya" not in c.path.read_text(encoding="utf-8")
    assert "anything written" not in c.path.read_text(encoding="utf-8")


# ---- reset ------------------------------------------------------------------------------------

def test_reset_zeroes_the_counts_and_forgets_the_last_paste(tmp_path):
    clock = Clock()
    c = counter(tmp_path, clock)
    c.observe(pasted())
    c.reset()
    assert c.load() == fixcounts.empty()
    clock.t += 5
    c.observe(pasted())   # within the window, but the paste before the reset is forgotten
    assert c.this_week() == {"pasted": 1, "fixed": 0}


def test_a_reset_from_another_process_drops_a_fix_of_a_paste_from_before_it(tmp_path):
    clock = Clock()
    running = counter(tmp_path, clock)
    running.observe(pasted())
    counter(tmp_path).reset()   # `sayso stats --reset` while the app runs
    clock.t += 5
    running.observe(pasted())
    assert running.this_week() == {"pasted": 1, "fixed": 0}
    assert running.load()["total"] == {"pasted": 1, "fixed": 0}


# ---- privacy ----------------------------------------------------------------------------------

def test_no_text_app_name_or_audio_path_reaches_the_file(tmp_path):
    """A real Session, end to end: the transcript, the pasted text, the front app's bundle id and
    the recording path all exist on the record, and none of them reach the counts file."""
    secret_raw = "Meera Iyer ka order 4521 Kavya Labs ko bhejo"
    secret_out = "Meera Iyer ka order 4521 Kavya Labs ko bhejo."
    bundle = "com.kavyalabs.secretchat"
    cfg = with_ollama_refiner(cfg_at(tmp_path))
    clock = Clock()
    counts = fixcounts.FixCounts(fixcounts.path_for(cfg), clock=clock, today=lambda: DAY)
    seen = []
    styles = StyleResolver(((bundle, "clean"),), cfg.refine.mode, provider=lambda: bundle)
    s, parts = build(cfg=cfg, transcriber=FakeTranscriber(text=secret_raw),
                     refiner=FakeRefiner(out=secret_out), styles=styles,
                     on_record=counts.chain(seen.append))
    for _ in range(2):
        s.toggle()
        s.toggle()
        clock.t += 5
    assert len(parts["injector"].texts) == 2
    assert all("Meera Iyer ka order 4521" in t for t in parts["injector"].texts)
    assert [r["raw"] for r in seen] == [secret_raw, secret_raw]
    assert all(r.get("audio_path") for r in seen)

    text = counts.path.read_text(encoding="utf-8")
    for leak in (secret_raw, secret_out, "Meera", "Iyer", "4521", "Kavya", "kavyalabs", bundle,
                 "recordings", ".wav", "fake-stt", "fake-ref"):
        assert leak not in text
    data = json.loads(text)
    assert data["weeks"]["2026-W52"]["fixed"] == 1

    def walk(node):
        """Every key is a fixed word or a week, every leaf a non-negative int."""
        if isinstance(node, dict):
            for k, v in node.items():
                assert k in {"version", "total", "weeks", "pasted", "fixed", "tiers", "backends",
                             *fixcounts.TIER_LABELS, *fixcounts.BACKEND_LABELS} \
                    or fixcounts._valid_week(k), k
                walk(v)
        else:
            assert isinstance(node, int) and not isinstance(node, bool) and node >= 0
    walk(data)


def test_the_counter_reads_no_text_fields_from_the_record(tmp_path):
    class Spy(dict):
        def __getitem__(self, key):
            raise AssertionError(f"read {key}")

        def get(self, key, default=None):
            assert key not in {"raw", "refined", "audio_path", "error", "trace"}, key
            return super().get(key, default)

    c = counter(tmp_path)
    c.observe(Spy(pasted(raw="secret words", refined="secret words.", audio_path="x.wav")))
    assert c.this_week()["pasted"] == 1


# ---- where it shows ---------------------------------------------------------------------------

def test_the_menu_shows_the_week_line_and_a_reset(tmp_path):
    state = AppState("Fn")
    state.ready()
    items = mm.build_menu(state.snapshot(), Config(), smart_present=False, login_status=mm.LOGIN_OFF,
                          setup_complete=True, fix_line="Said again within 30 s: 3 of 41 this week")
    line = next(i for i in items if i.title == "Said again within 30 s: 3 of 41 this week")
    assert line.kind == mm.KIND_HEADER and not line.action
    assert any(i.action == mm.ACT_RESET_FIX_COUNTS for i in items)
    plain = mm.build_menu(state.snapshot(), Config(), smart_present=False,
                          login_status=mm.LOGIN_OFF, setup_complete=True)
    assert not any(i.action == mm.ACT_RESET_FIX_COUNTS for i in plain)


def controller(cfg):
    from test_app_controller import FakeEngine, granted

    state = AppState()
    return ctl.AppController(FakeShell(), state=state, engine=FakeEngine(state),
                             permissions=granted(), login=FakeLogin(), load_cfg=lambda: cfg,
                             run_async=run_now, guide_seen=lambda: True,
                             mark_guide_seen=lambda: None,
                             model_source=lambda c: FakeSource(present=True))


def test_the_controller_menu_reads_the_counts_and_reset_clears_them(tmp_path):
    cfg = cfg_at(tmp_path)
    counts = fixcounts.for_config(cfg)
    counts.observe(pasted())
    c = controller(cfg)
    assert "Said again within 30 s: 0 of 1 this week" in [i.title for i in c.menu()]
    c.handle(mm.ACT_RESET_FIX_COUNTS)
    assert "Said again within 30 s: 0 of 0 this week" in [i.title for i in c.menu()]
    assert counts.load() == fixcounts.empty()


def test_with_history_off_the_menu_has_no_fix_line(tmp_path):
    c = controller(cfg_at(tmp_path, enabled=False))
    titles = [i.title for i in c.menu()]
    assert not any(t.startswith("Said again") for t in titles)
    assert "Reset these counts" not in titles


def test_the_engine_counts_what_its_session_pastes(tmp_path):
    from test_app_engine import FakeSession

    from sayso.app import engine as eng

    cfg = cfg_at(tmp_path)

    def loop(chord, mode, session):
        session.on_record(pasted())

    engine = eng.Engine(AppState(), load_cfg=lambda: cfg,
                        build_session=lambda c, on_record=None: FakeSession(c, on_record),
                        run_hotkey_loop=loop, free_ram_gb=lambda: 8.0, run_async=run_now)
    engine.start()
    assert fixcounts.for_config(cfg).this_week()["pasted"] == 1


def test_sayso_stats_prints_the_counts_and_resets_them(tmp_path, capsys):
    history = tmp_path / "history.jsonl"
    cfg = cfg_at(tmp_path)
    counts = fixcounts.for_config(cfg)
    counts.observe(pasted(refine="smart"))
    args = ["--set", f"history.path={history}"]
    assert cli.main(["stats", *args]) == 0
    out = capsys.readouterr().out
    assert "said again within 30 s" in out
    assert "0 of 1" in out and "smart" in out and "fix-counts.json" in out
    assert cli.main(["stats", "--reset", *args]) == 0
    assert counts.load() == fixcounts.empty()
    assert cli.main(["stats", *args]) == 0
    assert "this week" in (out := capsys.readouterr().out) and ": 0 of 0" in out


def test_sayso_run_wires_the_counter_in_front_of_the_terminal_line(tmp_path, monkeypatch):
    seen = {}

    def fake_build(cfg, injector=None, sounds=None, on_record=None):
        seen["on_record"] = on_record
        raise RuntimeError("stop here")

    monkeypatch.setattr(cli, "build_session", fake_build)
    monkeypatch.setattr(cli, "free_ram_gb", lambda: 64.0)
    history = tmp_path / "history.jsonl"
    cli.main(["run", "--config", str(tmp_path / "config.toml"), "--set", f"history.path={history}",
              "--set", f"stt.vocabulary_path={tmp_path / 'vocabulary.txt'}"])
    seen["on_record"](pasted())
    assert fixcounts.for_config(cfg_at(tmp_path)).this_week()["pasted"] == 1


def test_the_week_line_reads_well():
    assert fixcounts.week_line({"pasted": 41, "fixed": 3}) == "Said again within 30 s: 3 of 41 this week"
    assert fixcounts.week_key(DAY) == "2026-W52"
    assert fixcounts.REDICTATE_WINDOW_S == 30.0


# ---- review round 1 ---------------------------------------------------------------------------

def test_the_default_clock_keeps_counting_while_the_mac_sleeps(tmp_path, monkeypatch):
    """time.monotonic() on macOS stops during sleep; CLOCK_MONOTONIC does not."""
    c = fixcounts.FixCounts(tmp_path / "fix-counts.json")
    assert c._clock is fixcounts.sleep_counting_clock
    asked = []

    def fake_clock_gettime(clock_id):
        asked.append(clock_id)
        return 42.0

    monkeypatch.setattr(fixcounts.time, "clock_gettime", fake_clock_gettime)
    assert fixcounts.sleep_counting_clock() == 42.0
    assert asked == [fixcounts.time.CLOCK_MONOTONIC]


def test_a_paste_before_sleep_and_a_dictation_after_wake_is_not_said_again(tmp_path):
    clock = Clock()
    c = counter(tmp_path, clock)
    c.observe(pasted())
    clock.t += 8 * 3600   # the lid was shut overnight; this clock kept running
    c.observe(pasted())
    assert c.this_week() == {"pasted": 2, "fixed": 0}


def test_exactly_30_s_counts_and_just_over_does_not(tmp_path):
    clock = Clock()
    c = counter(tmp_path, clock)
    c.observe(pasted(audio_s=0, total_ms=0))
    clock.t += 30.0
    c.observe(pasted(audio_s=0, total_ms=0))
    assert c.this_week()["fixed"] == 1
    clock.t += 30.01
    c.observe(pasted(audio_s=0, total_ms=0))
    assert c.this_week() == {"pasted": 3, "fixed": 1}


def test_a_fix_across_a_week_boundary_goes_to_the_week_of_the_fixed_paste(tmp_path):
    clock = Clock()
    day = {"d": date(2026, 12, 27)}   # Sunday, 2026-W52
    c = fixcounts.FixCounts(tmp_path / "fix-counts.json", clock=clock, today=lambda: day["d"])
    c.observe(pasted(refine="smart"))
    clock.t += 10
    day["d"] = date(2026, 12, 28)     # Monday, 2026-W53
    c.observe(pasted(refine="basic"))
    weeks = c.load()["weeks"]
    assert weeks["2026-W52"]["fixed"] == 1 and weeks["2026-W52"]["pasted"] == 1
    assert weeks["2026-W52"]["tiers"]["smart"] == {"pasted": 1, "fixed": 1}
    assert weeks["2026-W53"] == {"pasted": 1, "fixed": 0, "tiers": {"basic": {"pasted": 1, "fixed": 0}},
                                 "backends": {"whispercpp": {"pasted": 1, "fixed": 0}}}
    assert c.load()["total"] == {"pasted": 2, "fixed": 1}


def test_week_keys_are_ascii_and_in_range():
    good = ("2026-W01", "2026-W09", "2026-W10", "2026-W49", "2026-W53")
    bad = ("2026-W00", "2026-W54", "2026-W99", "0000-W10", "２０２６-W10", "2026-W١٠",
           "2026-W1", "2026-w10", "2026-W10 ", 202610, None)
    assert all(fixcounts._valid_week(k) for k in good)
    assert not any(fixcounts._valid_week(k) for k in bad)


def test_a_week_dated_far_in_the_future_is_dropped_on_the_next_write(tmp_path):
    c = counter(tmp_path)
    data = fixcounts.empty()
    for key in ("2031-W10", "2027-W02"):   # two weeks or more ahead of 2026-W52
        data["weeks"][key] = {"pasted": 9, "fixed": 0, "tiers": {}, "backends": {}}
    c.path.write_text(json.dumps(data), encoding="utf-8")
    c.observe(pasted())
    assert set(c.load()["weeks"]) == {"2026-W52"}


def test_a_clock_set_back_a_few_days_keeps_the_real_current_week(tmp_path):
    """The clock reads 2026-W51 but the file already has 2026-W52: one week ahead is kept."""
    c = counter(tmp_path, day=date(2026, 12, 18))   # Friday, 2026-W51
    data = fixcounts.empty()
    data["weeks"]["2026-W52"] = {"pasted": 5, "fixed": 1, "tiers": {}, "backends": {}}
    c.path.write_text(json.dumps(data), encoding="utf-8")
    c.observe(pasted())
    weeks = c.load()["weeks"]
    assert set(weeks) == {"2026-W51", "2026-W52"}
    assert weeks["2026-W52"]["pasted"] == 5


def test_processes_writing_at_once_lose_no_counts(tmp_path):
    """Four processes, 50 pastes each, all far apart in time: every one is counted."""
    import subprocess
    import sys
    import textwrap

    script = textwrap.dedent(f"""
        import itertools, sys
        from datetime import date
        from sayso import fixcounts
        ticks = itertools.count(0, 1000)
        c = fixcounts.FixCounts(sys.argv[1], clock=lambda: float(next(ticks)),
                                today=lambda: date(2026, 12, 21))
        for _ in range(50):
            c.observe({{"status": "ok", "injected": True, "audio_s": 1.0,
                       "latency_ms": {{"total": 100}}, "refine_backend": "basic",
                       "stt_backend": "whispercpp"}})
    """)
    path = tmp_path / "fix-counts.json"
    procs = [subprocess.Popen([sys.executable, "-c", script, str(path)]) for _ in range(4)]
    assert [p.wait(timeout=50) for p in procs] == [0, 0, 0, 0]
    assert counter(tmp_path).load()["total"] == {"pasted": 200, "fixed": 0}


def test_a_reset_waits_for_the_lock_and_says_so_when_it_cannot_have_it(tmp_path, monkeypatch):
    import fcntl

    c = counter(tmp_path)
    c.observe(pasted())
    monkeypatch.setattr(fixcounts, "RESET_LOCK_WAIT_S", 0.2)
    fd = os.open(tmp_path / "fix-counts.json.lock", os.O_RDWR)
    fcntl.flock(fd, fcntl.LOCK_EX)   # another process holds it
    try:
        other = counter(tmp_path)
        with pytest.raises(TimeoutError):
            other.reset()
        assert other.this_week()["pasted"] == 1   # nothing was zeroed
        monkeypatch.setattr(fixcounts, "OBSERVE_LOCK_WAIT_S", 0.2)
        other.observe(pasted())   # skipped, not hung, not raised
        assert other.this_week()["pasted"] == 1
    finally:
        os.close(fd)
    c.reset()
    assert c.load() == fixcounts.empty()


def test_the_menu_still_opens_when_the_counts_cannot_be_read(tmp_path):
    def broken(cfg):
        raise RecursionError("deep")

    from test_app_controller import FakeEngine, granted

    state = AppState()
    c = ctl.AppController(FakeShell(), state=state, engine=FakeEngine(state),
                          permissions=granted(), login=FakeLogin(), load_cfg=lambda: cfg_at(tmp_path),
                          run_async=run_now, guide_seen=lambda: True, mark_guide_seen=lambda: None,
                          model_source=lambda c: FakeSource(present=True), fix_counts=broken)
    titles = [i.title for i in c.menu()]
    assert "Quit Sayso" in titles and not any(t.startswith("Said again") for t in titles)


def test_history_on_then_off_writes_nothing_more(tmp_path):
    counts = fixcounts.for_config(cfg_at(tmp_path))
    counts.chain(None, enabled=True)(pasted())
    counts.chain(None, enabled=False)(pasted())
    assert counts.this_week()["pasted"] == 1


def test_history_off_then_on_counts_again(tmp_path):
    counts = fixcounts.for_config(cfg_at(tmp_path))
    seen = []
    counts.chain(seen.append, enabled=False)(pasted())
    assert not counts.path.exists() and len(seen) == 1   # the record is still handed on
    counts.chain(seen.append, enabled=True)(pasted())
    assert counts.this_week()["pasted"] == 1 and len(seen) == 2


def run_engine(cfg):
    """One start of a real Engine whose session pastes one dictation."""
    from test_app_engine import FakeSession

    from sayso.app import engine as eng

    def loop(chord, mode, session):
        session.on_record(pasted())

    engine = eng.Engine(AppState(), load_cfg=lambda: cfg,
                        build_session=lambda c, on_record=None: FakeSession(c, on_record),
                        run_hotkey_loop=loop, free_ram_gb=lambda: 8.0, run_async=run_now)
    engine.start()


def test_an_engine_restarted_with_history_off_stops_counting_and_on_again_resumes(tmp_path):
    counts = fixcounts.for_config(cfg_at(tmp_path))
    run_engine(cfg_at(tmp_path))
    assert counts.this_week()["pasted"] == 1
    run_engine(cfg_at(tmp_path, enabled=False))   # Try again after turning history off
    assert counts.this_week()["pasted"] == 1
    run_engine(cfg_at(tmp_path))
    assert counts.this_week()["pasted"] == 2


def test_opening_the_menu_does_not_change_whether_the_engine_counts(tmp_path):
    controller(cfg_at(tmp_path, enabled=False)).menu()   # a menu read with history off
    run_engine(cfg_at(tmp_path))
    assert fixcounts.for_config(cfg_at(tmp_path)).this_week()["pasted"] == 1
    controller(cfg_at(tmp_path)).menu()                  # and one with history on
    run_engine(cfg_at(tmp_path, enabled=False))
    assert fixcounts.for_config(cfg_at(tmp_path)).this_week()["pasted"] == 1


def test_a_busy_reset_runs_off_the_main_thread_and_says_what_happened(tmp_path, monkeypatch):
    import fcntl

    from test_app_controller import FakeEngine, granted

    cfg = cfg_at(tmp_path)
    counts = fixcounts.for_config(cfg)
    counts.observe(pasted())
    monkeypatch.setattr(fixcounts, "RESET_LOCK_WAIT_S", 0.1)
    queued = []
    shell, state = FakeShell(), AppState()
    c = ctl.AppController(shell, state=state, engine=FakeEngine(state), permissions=granted(),
                          login=FakeLogin(), load_cfg=lambda: cfg, run_async=queued.append,
                          guide_seen=lambda: True, mark_guide_seen=lambda: None,
                          model_source=lambda c: FakeSource(present=True))
    fd = os.open(tmp_path / "fix-counts.json.lock", os.O_RDWR)
    fcntl.flock(fd, fcntl.LOCK_EX)   # another Sayso process is writing
    try:
        c.handle(mm.ACT_RESET_FIX_COUNTS)
        assert len(queued) == 1 and counts.this_week()["pasted"] == 1   # handed to a worker
        queued.pop()()
    finally:
        os.close(fd)
    alerts = [e for e in shell.events if e[0] == "alert"]
    assert alerts == [("alert", "Sayso", ctl.RESET_BUSY)]
    assert counts.this_week()["pasted"] == 1   # nothing was zeroed
    # with the lock free, the same click resets and says nothing
    c.handle(mm.ACT_RESET_FIX_COUNTS)
    queued.pop()()
    assert counts.load() == fixcounts.empty()
    assert [e for e in shell.events if e[0] == "alert"] == alerts


def test_a_disk_error_on_reset_is_not_called_a_busy_lock(tmp_path):
    from test_app_controller import FakeEngine, granted

    cfg = cfg_at(tmp_path)
    fixcounts.for_config(cfg).observe(pasted())
    shell, state = FakeShell(), AppState()
    c = ctl.AppController(shell, state=state, engine=FakeEngine(state), permissions=granted(),
                          login=FakeLogin(), load_cfg=lambda: cfg, run_async=run_now,
                          guide_seen=lambda: True, mark_guide_seen=lambda: None,
                          model_source=lambda c: FakeSource(present=True))
    os.chmod(tmp_path, 0o500)   # the temp file for the new counts cannot be made
    try:
        c.handle(mm.ACT_RESET_FIX_COUNTS)
    finally:
        os.chmod(tmp_path, 0o700)
    alerts = [e for e in shell.events if e[0] == "alert"]
    assert len(alerts) == 1 and alerts[0][2] != ctl.RESET_BUSY
    assert alerts[0][2].startswith("Could not reset the counts: ")
