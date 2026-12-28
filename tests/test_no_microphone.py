"""No test opens the microphone: conftest.py puts a refusal in the places of Sayso that do.

MISTAKES and AFTER_THE_LAST_TEST are what a person could write without a stand-in. Each runs in a
pytest of its own, with a made-up sounddevice: the real microphone stays shut, even when the guard
is broken."""
import os
import subprocess
import sys
import xml.etree.ElementTree as ElementTree
from pathlib import Path

import pytest
from conftest import NO_MICROPHONE

TESTS = Path(__file__).resolve().parent

SOUNDDEVICE = '''
from pathlib import Path


class InputStream:
    def __init__(self, **settings):
        Path(__file__).with_name("opened").touch()
        raise OSError("opened")
'''

MISTAKES = '''
import importlib
import sys

import pytest

from sayso import doctor
from sayso import recorder as module
from sayso.recorder import Recorder, _default_stream_factory


class Stream:
    def start(self): pass
    def stop(self): pass
    def close(self): pass


def test_a_recording():
    Recorder(16000, 1.0).start()


def test_a_recording_with_a_time_limit():
    Recorder(16000, 1.0, open_timeout=5.0).start()


def test_code_that_catches_everything():
    try:
        Recorder(16000, 1.0).start()
    except BaseException:
        pass


def test_the_self_check():
    doctor._mic_rms()


@pytest.fixture(scope="module")
def of_the_whole_file():
    try:
        Recorder(16000, 1.0).start()
    except OSError:
        pass


def test_a_fixture_of_the_whole_file(of_the_whole_file):
    pass


def test_after_the_stand_ins_are_taken_back(monkeypatch):
    monkeypatch.undo()
    try:
        Recorder(16000, 1.0).start()
    except OSError:
        pass


def test_the_function_by_its_name():
    try:
        _default_stream_factory(16000, None)
    except OSError:
        pass


def test_the_class_by_its_name():
    try:
        module._Microphone(16000, None)
    except OSError:
        pass


def reaches_for_it():
    from sayso.recorder import Recorder
    try:
        Recorder(16000, 1.0).start()
    except OSError:
        pass


def test_that_loads_the_module_again():
    importlib.reload(module)


def test_after_the_module_was_loaded_again():
    reaches_for_it()


def test_that_leaves_a_stand_in_behind():
    module._default_stream_factory = module._Microphone = lambda *args: Stream()


def test_after_a_stand_in_was_left_behind():
    reaches_for_it()


def test_that_throws_the_module_out():
    del sys.modules["sayso.recorder"]
    importlib.import_module("sayso.recorder")


def test_after_the_module_was_thrown_out():
    reaches_for_it()


def test_a_stand_in():
    recorder = Recorder(16000, 1.0, stream_factory=lambda rate, callback: Stream())
    recorder.start()
    recorder.close()
'''


AFTER_THE_LAST_TEST = '''
import pytest

from sayso.recorder import Recorder


@pytest.fixture(scope="module")
def cleans_up():
    yield
    try:
        Recorder(16000, 1.0).start()
    except OSError:
        pass


def test_the_only_one(cleans_up):
    pass
'''


def run_pytest(folder, tests):
    """`tests` in a pytest of its own, with a sounddevice that leaves the file "opened" behind."""
    (folder / "sounddevice.py").write_text(SOUNDDEVICE, encoding="utf-8")
    (folder / "test_mistakes.py").write_text(tests, encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(
        [str(folder), str(TESTS), os.environ.get("PYTHONPATH", "")])}
    env.pop("PYTEST_ADDOPTS", None)
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "conftest", "-p", "no:cacheprovider",
         "--rootdir", str(folder), "--junitxml", "report.xml", "test_mistakes.py"],
        cwd=folder, env=env, capture_output=True, text=True, timeout=55)
    assert not (folder / "opened").exists()
    return done


@pytest.fixture(scope="module")
def mistakes(tmp_path_factory):
    """{test: what its failure says}, "" for one that passed."""
    folder = tmp_path_factory.mktemp("mistakes")
    done = run_pytest(folder, MISTAKES)
    assert done.returncode == 1, done.stdout + done.stderr   # 1: the tests ran, and some failed
    said = {}
    for case in ElementTree.parse(folder / "report.xml").iter("testcase"):
        parts = [part.get("message") for part in case if part.tag in ("failure", "error")]
        said[case.get("name")] = said.get(case.get("name"), "") + "\n".join(parts)
    return said


@pytest.mark.parametrize("name", ["a_recording", "a_recording_with_a_time_limit", "the_self_check"])
def test_a_test_that_reaches_for_the_microphone_ends_there_and_says_what_to_do(mistakes, name):
    assert mistakes[f"test_{name}"].startswith(f"OSError: {NO_MICROPHONE}")


@pytest.mark.parametrize("name", [
    "code_that_catches_everything", "a_fixture_of_the_whole_file",
    "after_the_stand_ins_are_taken_back", "the_function_by_its_name", "the_class_by_its_name",
    "after_the_module_was_loaded_again", "after_a_stand_in_was_left_behind",
    "after_the_module_was_thrown_out"])
def test_a_try_that_would_go_unnoticed_fails_the_test_too_and_says_where_it_was(mistakes, name):
    said = mistakes[f"test_{name}"]
    where = {"a_fixture_of_the_whole_file": "of_the_whole_file"}.get(name, f"test_{name}")
    assert NO_MICROPHONE in said and f"in {where}\n" in said


@pytest.mark.parametrize("name", [
    "a_stand_in", "that_loads_the_module_again", "that_leaves_a_stand_in_behind",
    "that_throws_the_module_out"])
def test_a_test_that_does_not_reach_for_the_microphone_is_no_mistake(mistakes, name):
    assert mistakes[f"test_{name}"] == ""


def test_a_try_after_the_last_test_fails_the_run(tmp_path):
    done = run_pytest(tmp_path, AFTER_THE_LAST_TEST)
    assert "1 passed" in done.stdout and NO_MICROPHONE in done.stdout and done.returncode == 1
    assert "in cleans_up\n" in done.stdout
