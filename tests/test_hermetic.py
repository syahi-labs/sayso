"""The suite must never reach the real home. conftest.py moves HOME for every test and, at the end
of the session, fails the run if anything the real user keeps under ~/.config/sayso or
~/.local/share/sayso was removed or truncated."""
from pathlib import Path

from conftest import REAL_HOME, damage_between

from sayso import config
from sayso.config import load_config
from sayso.history import History


def test_home_and_the_default_paths_are_inside_the_test_temp_dir(tmp_path, tmp_path_factory):
    base = tmp_path_factory.getbasetemp()
    assert Path.home() != REAL_HOME
    assert base in Path.home().parents
    cfg = load_config(None)
    assert Path.home() in cfg.history.path.parents
    assert tmp_path in config.DEFAULT_CONFIG_PATH.parents
    assert tmp_path in cfg.stt.vocabulary_path.parents


def test_a_default_history_resolves_to_the_temp_home_not_the_real_one():
    h = History(load_config(None).history.path)
    h.append({"status": "ok"})
    assert h.path.exists() and Path.home() in h.path.parents
    assert not str(h.path).startswith(str(REAL_HOME / ".local"))


def test_the_guard_reports_a_vanished_or_shrunk_file_and_ignores_growth():
    before = {"/real/history.jsonl": 100, "/real/recordings/a.wav": 5}
    assert damage_between(before, dict(before)) == []
    assert damage_between(before, {"/real/history.jsonl": 250, "/real/recordings/a.wav": 5,
                                   "/real/recordings/new.wav": 9}) == []
    lost = damage_between(before, {"/real/history.jsonl": 40})
    assert any("missing: /real/recordings/a.wav" in item for item in lost)
    assert any("shrank: /real/history.jsonl" in item for item in lost)
