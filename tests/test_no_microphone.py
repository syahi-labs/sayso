"""No test opens the microphone: conftest.py puts a refusal in the only place of Sayso that does.

MISTAKES is what a person could write without a stand-in. It runs in a pytest of its own, with a
made-up sounddevice: the real microphone stays shut, even when the guard is broken."""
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
from sayso import doctor
from sayso.recorder import Recorder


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


def test_a_stand_in():
    recorder = Recorder(16000, 1.0, stream_factory=lambda rate, callback: Stream())
    recorder.start()
    recorder.close()
'''


@pytest.fixture(scope="module")
def mistakes(tmp_path_factory):
    """{test: what its failure says}, "" for one that passed. "opened" is there when a stream was."""
    folder = tmp_path_factory.mktemp("mistakes")
    (folder / "sounddevice.py").write_text(SOUNDDEVICE, encoding="utf-8")
    (folder / "test_mistakes.py").write_text(MISTAKES, encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(
        [str(folder), str(TESTS), os.environ.get("PYTHONPATH", "")])}
    env.pop("PYTEST_ADDOPTS", None)
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "conftest", "-p", "no:cacheprovider",
         "--rootdir", str(folder), "--junitxml", "report.xml", "test_mistakes.py"],
        cwd=folder, env=env, capture_output=True, text=True, timeout=55)
    assert done.returncode == 1, done.stdout + done.stderr   # 1: the tests ran, and some failed
    said = {}
    for case in ElementTree.parse(folder / "report.xml").iter("testcase"):
        parts = [part.get("message") for part in case if part.tag in ("failure", "error")]
        said[case.get("name")] = said.get(case.get("name"), "") + "\n".join(parts)
    return said, (folder / "opened").exists()


@pytest.mark.parametrize("name", ["a_recording", "a_recording_with_a_time_limit", "the_self_check"])
def test_a_test_that_reaches_for_the_microphone_ends_there_and_says_what_to_do(mistakes, name):
    said, opened = mistakes
    assert said[f"test_{name}"].startswith(f"OSError: {NO_MICROPHONE}") and not opened


def test_a_try_that_would_go_unnoticed_fails_the_test_too(mistakes):
    assert NO_MICROPHONE in mistakes[0]["test_code_that_catches_everything"]


def test_a_stand_in_for_the_stream_is_no_mistake(mistakes):
    assert mistakes[0]["test_a_stand_in"] == ""
