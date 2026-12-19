"""The name corrector wired into finalize, the session and the terminal line.

A separate file from test_pipeline / test_session on purpose: those files are
kept small and focused. The unit tests for
the corrector itself are in test_names.py."""
import io
import wave

import numpy as np
import pytest
from fakes import FakeRefiner, FakeTranscriber, YieldingRefiner, build

from sayso import cli
from sayso.config import RefineCfg, load_config
from sayso.names import NameCorrector
from sayso.pipeline import SKIP_SHORT_CLEAN, SKIP_YIELD_GPU_BUSY, finalize
from sayso.refine.none import NoneRefiner
from sayso.stt.base import Transcript
from sayso.stt.remote import RemoteTranscriber

VOCAB = "@Rinki = रिंकी\n@Madhvi = माधवी\nGyan = ज्ञान\n"
SAMPLE_RAW = "हाँ, बताइये, रिंकी जी।"
SAMPLE_OUT = "हाँ, बताइये, Rinki ji."


@pytest.fixture
def names(tmp_path):
    p = tmp_path / "vocabulary.txt"
    p.write_text(VOCAB, encoding="utf-8")
    return NameCorrector.from_path(p)


# ---- finalize: every path ---------------------------------------------------------------------

def test_the_sample_goes_through_the_short_clean_skip_corrected(names):
    ref = FakeRefiner(out="SHOULD NOT BE USED")
    fin = finalize(SAMPLE_RAW, RefineCfg(backend="ollama", skip_short_words=8), ref, names=names)
    assert fin.skipped == SKIP_SHORT_CLEAN and ref.modes == []
    assert fin.text == SAMPLE_OUT          # and the danda followed the new last word: Latin gets "."
    assert fin.names_corrected == 1
    assert fin.raw == SAMPLE_RAW           # the audit trail stays what whisper said


def test_the_refiners_reply_is_corrected(names):
    ref = FakeRefiner(out="हाँ, बताइये, रिंकी जी।")
    fin = finalize("um हाँ बताइये रिंकी जी", RefineCfg(backend="ollama", skip_short_words=0), ref, names=names)
    assert fin.skipped == "" and fin.used_fallback is False
    assert fin.text == SAMPLE_OUT and fin.names_corrected == 1


def test_a_refiner_fallback_to_raw_text_is_corrected_too(names):
    ref = FakeRefiner(fallback=True)
    fin = finalize("माधवी ने कहा कि कल की meeting में client ने budget approve कर दिया",
                   RefineCfg(backend="ollama", skip_short_words=0), ref, names=names)
    assert fin.used_fallback is True
    assert fin.text.startswith("Madhvi ने कहा") and fin.names_corrected == 1


def test_a_yielding_refiner_path_is_corrected(names):
    fin = finalize("रिंकी जी आइये", RefineCfg(backend="ollama", fallback="raw", skip_short_words=0), YieldingRefiner(), names=names)
    assert fin.skipped == SKIP_YIELD_GPU_BUSY
    assert fin.text == "Rinki ji आइये" and fin.names_corrected == 1


def test_backend_none_is_corrected(names):
    fin = finalize("रिंकी जी", RefineCfg(backend="none"), NoneRefiner(), names=names)
    assert fin.text == "Rinki ji" and fin.names_corrected == 1


class SeeingRefiner(FakeRefiner):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.seen = []

    def refine(self, text, mode):
        self.seen.append(text)
        return super().refine(text, mode)


def test_the_refiner_is_asked_about_the_uncorrected_text(names):
    ref = SeeingRefiner(out="कुछ और")
    finalize("um रिंकी जी आइये आज की meeting के बारे में बात करनी है", RefineCfg(backend="ollama", skip_short_words=0),
             ref, names=names)
    assert ref.seen == ["um रिंकी जी आइये आज की meeting के बारे में बात करनी है"]


def test_no_corrector_changes_nothing_and_counts_zero():
    fin = finalize(SAMPLE_RAW, RefineCfg(backend="ollama", skip_short_words=8), FakeRefiner())
    assert fin.text == "हाँ, बताइये, रिंकी जी।" and fin.names_corrected == 0


def test_an_ordinary_word_in_a_sentence_survives_the_whole_pipeline(names):
    fin = finalize("यह ज्ञान बहुत अच्छी है।", RefineCfg(backend="ollama", skip_short_words=8), FakeRefiner(), names=names)
    assert fin.text == "यह ज्ञान बहुत अच्छी है।" and fin.names_corrected == 0


# ---- the session ------------------------------------------------------------------------------

def test_the_session_pastes_the_corrected_text_and_records_the_count(names):
    s, p = build(transcriber=FakeTranscriber(text=SAMPLE_RAW), refiner=FakeRefiner(), names=names)
    s.toggle()
    s.toggle()
    assert p["injector"].texts == [SAMPLE_OUT]
    rec = p["history"].records[0]
    assert rec["names_corrected"] == 1
    assert rec["refined"] == SAMPLE_OUT and rec["raw"] == SAMPLE_RAW


def test_every_ok_record_carries_the_count_even_with_no_corrector():
    s, p = build()
    s.toggle()
    s.toggle()
    assert p["history"].records[0]["names_corrected"] == 0


class RemoteFinal:
    """A server that already finalized the text, with whatever it did or did not correct."""
    name = "remote"
    last_reason = ""

    def __init__(self, final, server_count):
        self.final, self.server_count = final, server_count

    def transcribe(self, audio, sr, language):
        return Transcript("रिंकी जी", "hi", 2.0, "remote", final_text=self.final,
                          refine_backend="ollama", names_corrected=self.server_count)

    def warmup(self):
        return 0.0


def test_a_server_final_that_missed_a_name_is_corrected_with_the_macs_own_file(names):
    """the server's vocabulary file lacks the entry, so the server's text still says रिंकी: the Mac
    file is authoritative for Mac dictations. The danda follows the new last word."""
    s, p = build(transcriber=RemoteFinal("हाँ, बताइये, रिंकी जी।", 0), names=names)
    s.toggle()
    s.toggle()
    assert p["injector"].texts == [SAMPLE_OUT]
    rec = p["history"].records[0]
    assert rec["names_corrected"] == 1
    assert rec["refined"] == SAMPLE_OUT


def test_an_already_corrected_server_final_is_unchanged_and_counted_once(names):
    s, p = build(transcriber=RemoteFinal(SAMPLE_OUT, 1), names=names)
    s.toggle()
    s.toggle()
    assert p["injector"].texts == [SAMPLE_OUT]
    assert p["history"].records[0]["names_corrected"] == 1   # the server's count, no local one


def test_server_and_local_counts_add_when_each_corrected_a_different_name(names):
    s, p = build(transcriber=RemoteFinal("Madhvi ने रिंकी को बुलाया", 1), names=names)
    s.toggle()
    s.toggle()
    assert p["injector"].texts == ["Madhvi ने Rinki को बुलाया"]
    assert p["history"].records[0]["names_corrected"] == 2


def test_a_server_final_with_no_local_corrector_is_pasted_as_the_server_sent_it():
    s, p = build(transcriber=RemoteFinal("रिंकी जी।", 0))
    s.toggle()
    s.toggle()
    assert p["injector"].texts == ["रिंकी जी।"]
    assert p["history"].records[0]["names_corrected"] == 0


def test_the_remote_transcriber_reads_names_corrected_from_the_servers_extras():
    reply = {"text": "Rinki ji", "language": "hi", "duration": 1.0, "model": "syahi-hinglish",
             "syahi": {"raw": "रिंकी जी", "refined": True, "skipped": "", "used_fallback": False,
                       "reason": "", "names_corrected": 1}}
    t = RemoteTranscriber("https://x", 6.0, "prompt", 5, post=lambda *a: reply)
    out = t.transcribe(np.zeros(16000, dtype=np.float32), 16000, "hi")
    assert out.final_text == "Rinki ji" and out.names_corrected == 1


def test_the_terminal_line_tags_corrections_and_stays_quiet_otherwise():
    base = {"status": "ok", "refined": "Rinki ji.", "latency_ms": {"total": 1300}}
    assert cli.format_record({**base, "names_corrected": 2}) == "[ok 1.3s names:2] Rinki ji."
    assert cli.format_record({**base, "names_corrected": 0}) == "[ok 1.3s] Rinki ji."
    assert cli.format_record(base) == "[ok 1.3s] Rinki ji."   # a record from before this field


def test_build_session_loads_the_corrector_from_the_vocabulary_path(tmp_path):
    p = tmp_path / "vocabulary.txt"
    p.write_text(VOCAB, encoding="utf-8")
    cfg = load_config(tmp_path / "none.toml", {"stt.vocabulary_path": str(p)})
    session = cli.build_session(cfg, injector=object(), sounds=object())
    assert session.names.correct("रिंकी जी") == ("Rinki ji", 1)


# ---- the server -------------------------------------------------------------------------------


# ---- `dictate vocab`, start-up lines ----------------------------------------------------------

def _vocab_cmd(tmp_path, body, *extra):
    p = tmp_path / "vocabulary.txt"
    p.write_text(body, encoding="utf-8")
    return cli.main(["vocab", *extra, "--config", str(tmp_path / "none.toml"),
                     "--set", f"stt.vocabulary_path={p}"])


def test_vocab_prints_the_alias_counts_only_when_there_are_aliases(tmp_path, capsys):
    assert _vocab_cmd(tmp_path, "payment\ninvoice\n") == 0
    out = capsys.readouterr().out
    assert "aliases" not in out and "prompt terms: 2" in out
    assert _vocab_cmd(tmp_path, "@Rinki = रिंकी, रिन्की\nGyan = ज्ञान\n") == 0
    out = capsys.readouterr().out
    assert "prompt terms: 5" in out                  # prompt terms: Rinki, 2 aliases, Gyan, 1 alias
    assert "aliases: 3 (names: 1, ordinary words: 1)" in out
    assert "Rinki, रिंकी, रिन्की, Gyan, ज्ञान." in out


def test_vocab_check_reports_problems_and_stays_quiet_on_a_clean_file(tmp_path, capsys):
    assert _vocab_cmd(tmp_path, "@Rinki = रिंकी\n", "--check") == 0
    assert capsys.readouterr().err == ""
    assert _vocab_cmd(tmp_path, "@Rinki = रिंकी\n@Tarana = रिंकी\nKamal = कमल !fuzzy\n= x\n", "--check") == 0
    err = capsys.readouterr().err
    assert "line 4:" in err and "twice" in err and "fuzzy" in err


# ---- alongside the conditional whole-utterance collapse -------------------------------

DOUBLED = "रिंकी जी आइये रिंकी जी आइये"   # 6 words in 1.0 s: an implausible rate, said twice


def test_the_rate_conditional_collapse_runs_first_then_the_names_then_normalize(names):
    fin = finalize(DOUBLED + "।", RefineCfg(backend="ollama", skip_short_words=8), FakeRefiner(), audio_s=1.0, names=names)
    assert fin.collapsed_implausible_rate is True
    assert fin.text == "Rinki ji आइये।"     # collapsed once, then one name corrected (not two)
    assert fin.names_corrected == 1
    assert fin.raw == DOUBLED + "।"


def test_without_a_clip_length_nothing_collapses_but_the_names_are_still_corrected(names):
    fin = finalize(DOUBLED + "।", RefineCfg(backend="ollama", skip_short_words=8), FakeRefiner(), names=names)
    assert fin.collapsed_implausible_rate is False
    assert fin.text == "Rinki ji आइये Rinki ji आइये।" and fin.names_corrected == 2


def test_a_server_final_collapsed_by_the_server_is_still_corrected_by_the_mac(names):
    class Remote(RemoteFinal):
        def transcribe(self, audio, sr, language):
            t = super().transcribe(audio, sr, language)
            return Transcript(t.text, t.language, t.duration_s, t.backend, final_text=t.final_text,
                              refine_backend="ollama", names_corrected=0,
                              collapsed_implausible_rate=True)

    s, p = build(transcriber=Remote("रिंकी जी आइये।", 0), names=names)
    s.toggle()
    s.toggle()
    rec = p["history"].records[0]
    assert p["injector"].texts == ["Rinki ji आइये।"]
    assert rec["names_corrected"] == 1 and rec["collapsed_implausible_rate"] is True


def test_vocab_shows_the_prompt_length_and_the_corrector_only_alias_count(tmp_path, capsys):
    body = "@Kestrel = केस्ट्रल, Kestrol, Kestral\n@Orbit = Orbitt\nplain\n"
    assert _vocab_cmd(tmp_path, body) == 0
    out = capsys.readouterr().out
    assert "dropped: 0" in out
    assert "corrector-only aliases: 3 (Latin spellings, not in the prompt)" in out
    assert "Kestrel, केस्ट्रल, Orbit, plain." in out
    assert "Kestrol" not in out and "Orbitt" not in out          # not in the printed prompt
    (line,) = [ln for ln in out.splitlines() if ln.startswith("prompt length:")]
    assert line.endswith(" of 700 characters")
    prompt = next(ln for ln in out.splitlines() if ln.startswith("prompt: "))[len("prompt: "):]
    assert line == f"prompt length: {len(prompt)} of 700 characters"


def test_vocab_prints_no_corrector_only_line_when_every_alias_is_devanagari(tmp_path, capsys):
    assert _vocab_cmd(tmp_path, "@Rinki = रिंकी, रिन्की\n") == 0
    assert "corrector-only" not in capsys.readouterr().out
