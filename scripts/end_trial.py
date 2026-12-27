"""One end of the real `sayso run`: its own shortcut loop is replaced by one press and Ctrl+C, as a
real signal. Recorder, session, microphone and PortAudio are the real ones. There is no model, no
shortcut and no paste.

usage: end_trial.py HOW FIRST_MS SECOND_MS
  HOW ctrlc: Ctrl+C FIRST_MS after the press, again SECOND_MS later (0: only once)
  HOW esc:   Esc FIRST_MS after the press, Ctrl+C SECOND_MS later"""
import os
import signal
import sys
import threading
import time
from types import SimpleNamespace

from sayso import cli
from sayso.dispatch import SessionDispatcher
from sayso.recorder import Recorder
from sayso.session import Session

how, first, second = sys.argv[1], float(sys.argv[2]) / 1000, float(sys.argv[3]) / 1000


def nothing(*args, **more):
    return None


def build_session(cfg, **more):
    stand_in = SimpleNamespace(name="none", warmup=lambda: 0.0)
    return Session(cfg, Recorder(16000, 30, open_timeout=2.5), stand_in, stand_in,
                   SimpleNamespace(inject=lambda *a: True),
                   SimpleNamespace(prune=nothing, append=nothing, write=nothing, enabled=False,
                                   path=None),
                   SimpleNamespace(start=nothing, stop=nothing, error=nothing, warn=nothing,
                                   done=nothing),
                   on_record=nothing, mic_status=lambda: "granted")


def press_and_end(chord, mode, session):
    def ctrl_c():
        time.sleep(first)
        if how == "ctrlc":
            os.kill(os.getpid(), signal.SIGINT)
        if second:
            time.sleep(second)
            os.kill(os.getpid(), signal.SIGINT)

    keys, pressed = SessionDispatcher(session), time.monotonic()
    try:
        if how == "esc":
            keys.start_recording(abort_if=lambda: time.monotonic() - pressed > first)
            keys.cancel()
        else:
            keys.start_recording()
        threading.Thread(target=ctrl_c, daemon=True).start()
        while True:
            time.sleep(1)
    finally:
        keys.close()


cli.build_session, cli.run_hotkey_loop = build_session, press_and_end
cli.warm_voice_detection, cli.free_ram_gb = (lambda t: 0.0), (lambda: 99.0)
sys.exit(cli.main(["run", "--set", "history.enabled=false"]))
