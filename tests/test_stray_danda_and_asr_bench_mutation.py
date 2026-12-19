"""Small follow-ups: refiner reasons, stray danda, benchmark test checks.

It must stay free of the em dash (U+2014) and of literal Devanagari: every Devanagari string below is
an explicit \\u escape, per the repo's nukta warning (see CONTRIBUTING.md).

Contents:
  3. stray danda after a Latin word followed by "?" or "!"
  5. the two asr-bench test nits, checked by MUTATION: the repo's own
     tests/test_asr_bench.py is run against a deliberately broken copy of report.py and
     must fail, so a missing or toothless test cannot slip through.
"""
from __future__ import annotations

import io
import os
import re
import shutil
import subprocess
import sys
import tomllib
import wave
from pathlib import Path

import numpy as np
import pytest
from fakes import FakeRefiner, FakeTranscriber, YieldingRefiner

from sayso import __version__
from sayso.config import RefineCfg, load_config
from sayso.doctor import run_checks
from sayso.keylayout import KeycodeResolution
from sayso.pipeline import finalize
from sayso.refine.none import NoneRefiner
from sayso.textnorm import normalize

ROOT = Path(__file__).resolve().parents[1]
DANDA = "\u0964"
LONG_TEXT = "a perfectly ordinary long dictation with plenty of words in it"


# ---- helpers: the same in-memory app the repo's own server tests use ------------------------

def _wav(seconds=2.0, sr=16000):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(np.zeros(int(seconds * sr), dtype="<i2").tobytes())
    return buf.getvalue()


def _fake_decode(data: bytes) -> np.ndarray:
    with wave.open(io.BytesIO(data), "rb") as w:
        return np.zeros(w.getnframes(), dtype=np.float32)


# ===========================================================================================
# 2. "cold" means the refiner could not be reached or run, not that a guardrail said no
# ===========================================================================================


def _doctor_remote_stt(tmp_path, health):
    cfg = load_config(tmp_path / "none.toml", overrides={"stt.backend": "remote", "stt.remote_url": "https://api.example.com"})
    probes = dict(free_ram_gb=lambda: 8.0, ollama_models=lambda host: ["qwen2.5-coder:7b"],
                  whisper_cached=lambda size: True, input_devices=lambda: ["Mic"],
                  mic_rms=lambda: 0.02, accessibility_trusted=lambda: True,
                  paste_keycode=lambda: KeycodeResolution("ABC - India", 9, False),
                  input_monitoring=lambda: True, secure_input_pid=lambda: None,
                  remote_health=lambda url, t: health)
    return {c.name: c for c in run_checks(cfg, probes)}["remote_stt"]


# ===========================================================================================
# 3. a stray danda after a Latin word, including the "?" and "!" forms
# ===========================================================================================

@pytest.mark.parametrize("raw, want", [
    # The bare case already worked before this task; kept as a regression guard.
    ("I am fine" + DANDA, "I am fine."),
    ("We ship on Monday" + DANDA, "We ship on Monday."),
    # The gap: a danda stacked behind ? or ! is dropped, never turned into a period.
    ("Is it ok?" + DANDA, "Is it ok?"),
    ("Wow!" + DANDA, "Wow!"),
    ("what?!" + DANDA, "what?!"),
    ("Is it ok ?" + DANDA, "Is it ok?"),
    # Mixed text: only the last word's script counts.
    ("\u092e\u0948\u0902 meeting" + DANDA, "\u092e\u0948\u0902 meeting."),
    ("\u092e\u0948\u0902 \u0920\u0940\u0915 \u0939\u0942\u0901? Are you ok?" + DANDA,
     "\u092e\u0948\u0902 \u0920\u0940\u0915 \u0939\u0942\u0901? Are you ok?"),
    ("meeting \u092e\u0947\u0902?" + DANDA, "meeting \u092e\u0947\u0902?" + DANDA),
    # Not at the very end: a sentence that ends in Latin + ?/! loses the danda too.
    ("Is it ok?" + DANDA + " \u092e\u0948\u0902 \u0920\u0940\u0915 \u0939\u0942\u0901" + DANDA,
     "Is it ok? \u092e\u0948\u0902 \u0920\u0940\u0915 \u0939\u0942\u0901" + DANDA),
])
def test_latin_ending_never_keeps_a_danda(raw, want):
    assert normalize(raw) == want


@pytest.mark.parametrize("text", [
    "\u0915\u0932 \u092e\u093f\u0932\u0924\u0947 \u0939\u0948\u0902" + DANDA,
    "\u092e\u0948\u0902 \u0920\u0940\u0915 \u0939\u0942\u0901?" + DANDA,
    "\u0935\u093e\u0939!" + DANDA,
    "\u0915\u0932 \u0915\u0940 meeting \u092e\u0947\u0902 client \u0928\u0947 budget approve "
    "\u0915\u0930 \u0926\u093f\u092f\u093e" + DANDA,
    "\u0939\u093e\u0901, \u0924\u094b \u092e\u0948\u0902 \u0906\u091c email "
    "\u092d\u0947\u091c \u0926\u0942\u0901\u0917\u0940" + DANDA,
])
def test_a_danda_after_a_devanagari_word_is_never_touched(text):
    assert normalize(text) == text


def test_the_danda_fix_is_idempotent():
    for raw in ("Is it ok?" + DANDA, "Wow!" + DANDA, "I am fine" + DANDA):
        once = normalize(raw)
        assert normalize(once) == once


# A run of dandas behind Latin text goes in one pass, and a second pass changes nothing.
@pytest.mark.parametrize("raw, want", [
    ("ok?" + DANDA * 2, "ok?"),
    ("ok?!" + DANDA * 3, "ok?!"),
    ("done" + DANDA * 2, "done."),
    ("done" + DANDA * 3, "done."),
    ("Is it ok?" + DANDA * 2 + " Yes" + DANDA * 2, "Is it ok? Yes."),
    # The look-ahead steps over a closing quote or bracket.
    ('He said "ok?"' + DANDA, 'He said "ok?"'),
    ("He said \u201cok?\u201d" + DANDA, "He said \u201cok?\u201d"),
    ("(ok?)" + DANDA, "(ok?)"),
    ('("ok?")' + DANDA * 2, '("ok?")'),
    ("[Wow!]" + DANDA, "[Wow!]"),
    # Devanagari controls: never touched, and already stable.
    ("\u092e\u0948\u0902 \u0920\u0940\u0915 \u0939\u0942\u0901" + DANDA * 2,
     "\u092e\u0948\u0902 \u0920\u0940\u0915 \u0939\u0942\u0901" + DANDA * 2),
    ("\u0939\u093e\u0901" + "\u0965", "\u0939\u093e\u0901" + "\u0965"),
    ('"\u0920\u0940\u0915 \u0939\u0948?"' + DANDA, '"\u0920\u0940\u0915 \u0939\u0948?"' + DANDA),
    ("(\u0920\u0940\u0915 \u0939\u0948?)" + DANDA, "(\u0920\u0940\u0915 \u0939\u0948?)" + DANDA),
])
def test_a_danda_run_is_resolved_in_one_pass_and_is_idempotent(raw, want):
    once = normalize(raw)
    assert once == want
    assert normalize(once) == once


_CFG = RefineCfg(backend="ollama", fallback="raw")
_LATIN_Q = "is this the right build to ship today?" + DANDA
_HINDI = "\u0915\u0932 \u092e\u093f\u0932\u0924\u0947 \u0939\u0948\u0902" + DANDA


def test_the_shared_finalize_path_fixes_a_refined_answer():
    fin = finalize("um is this the right build to ship today", _CFG,
                   FakeRefiner(out="Is this the right build to ship today?" + DANDA))
    assert fin.text == "Is this the right build to ship today?"


_LONG_Q = "um is this the right build to ship today, and does everyone agree with it?" + DANDA
_LONG_Q_FIXED = "um is this the right build to ship today, and does everyone agree with it?"


def test_the_shared_finalize_path_fixes_a_fallback_answer():
    fin = finalize(_LONG_Q, _CFG, FakeRefiner(fallback=True, reason="word_drift"))
    assert fin.used_fallback is True
    assert fin.text == _LONG_Q_FIXED


def test_the_shared_finalize_path_fixes_the_short_clean_skip():
    fin = finalize(_LATIN_Q, RefineCfg(backend="ollama", skip_short_words=20), FakeRefiner(out="UNUSED"))
    assert fin.skipped == "short_clean"
    assert fin.text == "is this the right build to ship today?"


def test_the_shared_finalize_path_fixes_the_none_backend():
    fin = finalize(_LATIN_Q, RefineCfg(backend="none"), NoneRefiner())
    assert fin.text == "is this the right build to ship today?"


def test_the_shared_finalize_path_fixes_a_yielded_raw_paste():
    fin = finalize(_LONG_Q, _CFG, YieldingRefiner())
    assert fin.skipped == "yield:gpu_busy"
    assert fin.text == _LONG_Q_FIXED


def test_the_shared_finalize_path_leaves_devanagari_endings_alone():
    fin = finalize(_HINDI, RefineCfg(backend="ollama", skip_short_words=20), FakeRefiner(out="UNUSED"))
    assert fin.text == _HINDI
    fin = finalize("um \u0915\u0932 \u092e\u093f\u0932\u0924\u0947 \u0939\u0948\u0902 "
                   "\u0920\u0940\u0915", _CFG, FakeRefiner(out=_HINDI))
    assert fin.text == _HINDI


# ===========================================================================================
# 4. the not-ready wording
# ===========================================================================================

NOT_READY = "the server is not ready yet (loading, or waiting for GPU memory)"


# ===========================================================================================
# 5. asr-bench test nits, checked by mutation
# ===========================================================================================

def _run_asr_bench_suite(tmp_path: Path, mutate) -> subprocess.CompletedProcess:
    """Run the repo's own tests/test_asr_bench.py against a scratch copy of scripts/asr_bench,
    optionally with report.py deliberately broken. The scratch tree has no conftest, so
    nothing here touches pynput, and nothing writes into the real working tree."""
    scripts_dst = tmp_path / "scripts"
    shutil.copytree(ROOT / "scripts" / "asr_bench", scripts_dst / "asr_bench",
                    ignore=shutil.ignore_patterns("__pycache__"))
    (tmp_path / "tests").mkdir()
    shutil.copy(ROOT / "tests" / "test_asr_bench.py", tmp_path / "tests" / "test_asr_bench.py")
    report = scripts_dst / "asr_bench" / "report.py"
    original = report.read_text(encoding="utf-8")
    if mutate is not None:
        broken = mutate(original)
        assert broken != original, "the mutation matched nothing; scripts/asr_bench/report.py changed shape"
        report.write_text(broken, encoding="utf-8")
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    env.pop("PYTEST_ADDOPTS", None)
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
         "--rootdir", str(tmp_path), "tests/test_asr_bench.py"],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=600)


def _break_category_failures_column(src: str) -> str:
    """The by-category table's Failures cell prints Passages instead."""
    head, sep, tail = src.partition("## Results by category")
    return head + sep + tail.replace('f"{acc.failures()} | "', 'f"{acc.passages()} | "')


def _break_candidate_escaping(src: str) -> str:
    """Candidate names go into the tables raw."""
    return src.replace("_escape_cell(candidate)", "candidate")


def test_asr_bench_suite_passes_unmodified(tmp_path):
    proc = _run_asr_bench_suite(tmp_path, None)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]


def test_asr_bench_suite_catches_a_wrong_per_category_failures_value(tmp_path):
    """Nit 1: the per-category Failures cell must be asserted exactly, with a candidate that
    fails SOME items (so the value differs from Passages), not just a header check."""
    proc = _run_asr_bench_suite(tmp_path, _break_category_failures_column)
    assert proc.returncode != 0, (
        "tests/test_asr_bench.py did not notice the by-category Failures column printing "
        "Passages; add a test with a partly failing candidate that asserts the exact "
        "per-category failure count")


def test_asr_bench_suite_catches_unescaped_candidate_names(tmp_path):
    """Nit 2: a candidate named with a pipe and a newline must still render as one row with
    the right number of columns."""
    proc = _run_asr_bench_suite(tmp_path, _break_candidate_escaping)
    assert proc.returncode != 0, (
        "tests/test_asr_bench.py did not notice candidate names being written into the tables "
        "unescaped; add a test that renders the candidate 'a|b' + newline + 'c' and asserts "
        "one row with the right column count")
