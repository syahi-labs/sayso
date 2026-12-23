"""scripts/parity_whisper.py: the reference reader, the word error rate, the comparison and the
report. Fake transcribers and fake audio only: no model, no audio file decoded, no network."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import parity_whisper as pw


def refs_file(tmp_path, *lines):
    path = tmp_path / "refs.jsonl"
    path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in lines) + "\n", encoding="utf-8")
    return path


# ---- reading the references ---------------------------------------------------------------

def test_rows_accept_the_alternative_key_names_and_a_bare_id(tmp_path):
    (tmp_path / "a.wav").write_bytes(b"x")
    (tmp_path / "b.flac").write_bytes(b"x")
    refs = refs_file(tmp_path, {"file": "a.wav", "text": "one two"},
                     {"id": "b", "reference": "three", "language": "en"})
    refs.write_text(refs.read_text() + "\n", encoding="utf-8")     # a blank line is skipped
    rows = pw.load_rows(tmp_path, refs, "hi")
    assert [(r.name, r.reference, r.language) for r in rows] == [("a", "one two", "hi"),
                                                                 ("b", "three", "en")]
    assert rows[1].path == tmp_path / "b.flac"


def test_a_line_without_text_is_named_with_its_number(tmp_path):
    (tmp_path / "a.wav").write_bytes(b"x")
    with pytest.raises(ValueError, match="line 1"):
        pw.load_rows(tmp_path, refs_file(tmp_path, {"file": "a.wav"}), "hi")


def test_a_missing_audio_file_is_named(tmp_path):
    with pytest.raises(FileNotFoundError, match="nope"):
        pw.load_rows(tmp_path, refs_file(tmp_path, {"file": "nope", "text": "x"}), "hi")


# ---- word error rate ----------------------------------------------------------------------

def test_wer_counts_substitutions_deletions_and_insertions():
    assert pw.wer_counts("a b c d", "a b c d") == (0, 4)
    assert pw.wer_counts("a b c d", "a x c d") == (1, 4)
    assert pw.wer_counts("a b c d", "a c d") == (1, 4)
    assert pw.wer_counts("a b c d", "a b q c d") == (1, 4)


def test_wer_ignores_case_and_edge_punctuation():
    assert pw.wer_counts("Send it now.", "send IT now") == (0, 3)


def test_wer_on_devanagari_keeps_the_nukta_and_the_danda_is_not_a_word():
    ref = "मैं आज meeting में हूँ।"
    assert pw.wer_counts(ref, "मैं आज Meeting में हूँ") == (0, 5)
    assert pw.wer_counts("ज़रूर आऊँगा", "जरूर आऊँगा") == (1, 2)      # ज़ is not ज
    # the same word typed with a precomposed and a decomposed nukta is one word after NFC
    assert pw.wer_counts("ज़रूर", "ज़रूर") == (0, 1)


def test_wer_of_an_empty_reference_is_zero_words():
    assert pw.wer_counts("", "extra words") == (2, 0)


# ---- comparing -----------------------------------------------------------------------------

def rows3():
    return [pw.Row("c1", Path("c1.wav"), "send the notes now", "en"),
            pw.Row("c2", Path("c2.wav"), "मैं आज meeting में हूँ", "hi"),
            pw.Row("c3", Path("c3.wav"), "okay done", "en")]


def res(text, lp=-0.3, flags=(), secs=1.0, dur=4.0, error=""):
    return pw.Result(text, secs, dur, lp, list(flags), error)


def test_compare_scores_each_backend_and_lists_only_the_disagreements():
    results = {
        "whisper": {"c1": res("send the notes now"), "c2": res("मैं आज meeting में हूँ"),
                    "c3": res("okay done")},
        "whispercpp": {"c1": res("send the notes now"), "c2": res("मैं आज मीटिंग में हूँ", -0.5),
                       "c3": res("okay", flags=["repeat_collapsed"])}}
    s = pw.compare(rows3(), results)
    assert s["backends"]["whisper"]["wer"] == 0
    assert s["backends"]["whispercpp"]["word_errors"] == 2          # one substitution, one deletion
    assert s["backends"]["whispercpp"]["reference_words"] == 11
    assert s["backends"]["whispercpp"]["guard_flags"] == 1
    assert s["backends"]["whispercpp"]["mean_avg_logprob"] == pytest.approx((-0.3 - 0.5 - 0.3) / 3)
    assert s["identical_clips"] == 1
    assert [d["clip"] for d in s["disagreements"]] == ["c3", "c2"]       # the larger gap first
    assert s["disagreements"][0]["delta"] == pytest.approx(0.5)
    assert s["disagreements"][1]["text"]["whispercpp"] == "मैं आज मीटिंग में हूँ"


def test_a_clip_that_failed_on_one_side_is_listed_and_not_scored():
    results = {"whisper": {c.name: res(c.reference) for c in rows3()},
               "whispercpp": {"c1": res("", error="RuntimeError: boom"),
                              "c2": res("मैं आज meeting में हूँ"), "c3": res("okay done")}}
    s = pw.compare(rows3(), results)
    assert s["backends"]["whispercpp"]["failed_clips"] == 1
    assert s["backends"]["whispercpp"]["reference_words"] == 7
    assert s["disagreements"][0]["clip"] == "c1" and "error" in s["disagreements"][0]


def test_render_names_the_rules_each_side_ran_and_the_gap():
    results = {"whisper": {c.name: res(c.reference) for c in rows3()},
               "whispercpp": {c.name: res("wrong " + c.reference) for c in rows3()}}
    s = pw.compare(rows3(), results)
    text = pw.render(s, {"whisper": {"chunking_and_english_retry": True},
                         "whispercpp": {"chunking_and_english_retry": False}})
    assert "whisper yes, whispercpp no" in text
    assert "| whisper | 0.0% |" in text and "| whispercpp |" in text
    assert "positive = whisper.cpp worse" in text and "delta +" in text
    assert chr(0x2014) not in text


def test_render_truncates_a_long_list_and_says_so():
    rows = [pw.Row(f"c{i}", Path("x"), "a b", "en") for i in range(5)]
    results = {"whisper": {r.name: res("a b") for r in rows},
               "whispercpp": {r.name: res("a q") for r in rows}}
    text = pw.render(pw.compare(rows, results), {"whisper": {"chunking_and_english_retry": False},
                                                 "whispercpp": {"chunking_and_english_retry": False}},
                     limit=2)
    assert "... 3 more in the JSON report" in text


# ---- the whole run -------------------------------------------------------------------------

class FakeStt:
    last_reason = ""

    def __init__(self, name, texts, rules=False):
        self.name, self.texts, self.rules = name, texts, rules
        self.n = 0

    def warmup(self):
        return 0.0

    def transcribe(self, audio, sr, language):
        text = self.texts[self.n]
        self.n += 1
        return SimpleNamespace(text=text, duration_s=len(audio) / sr, avg_logprob=-0.2,
                               repeat_collapsed=False, lang_retry=False, edge_phrases_dropped=0,
                               foreign_dropped=0)

    def _rule_device(self):
        return "cuda" if self.rules else "cpu"


def test_main_runs_both_backends_on_the_same_clips_and_writes_the_report(tmp_path, monkeypatch, capsys):
    (tmp_path / "c1.wav").write_bytes(b"x")
    (tmp_path / "c2.wav").write_bytes(b"x")
    refs = refs_file(tmp_path, {"file": "c1.wav", "text": "send the notes"},
                     {"file": "c2.wav", "text": "okay done"})
    seen = []
    monkeypatch.setattr(pw, "decode_audio", lambda path: seen.append(path.name) or np.zeros(32000, np.float32))
    stt = {"whisper": FakeStt("whisper", ["send the notes", "okay done"], rules=True),
           "whispercpp": FakeStt("whispercpp", ["send the note", "okay done"])}
    monkeypatch.setattr(pw, "build_transcribers",
                        lambda args, prompt: {k: (lambda k=k: stt[k]) for k in stt})
    out = tmp_path / "report.json"
    code = pw.main([str(tmp_path), str(refs), "--language", "en", "--out", str(out)])
    assert code == 0
    assert seen == ["c1.wav", "c2.wav"]                    # each clip decoded once, shared
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["backends"]["whispercpp"]["word_errors"] == 1
    assert report["rules"] == {"whisper": {"chunking_and_english_retry": True},
                               "whispercpp": {"chunking_and_english_retry": False}}
    assert "Disagreements (1" in capsys.readouterr().out


def test_main_with_no_clips_is_an_error(tmp_path, capsys):
    refs = tmp_path / "r.jsonl"
    refs.write_text("\n", encoding="utf-8")
    assert pw.main([str(tmp_path), str(refs)]) == 1


def test_limit_takes_the_first_clips(tmp_path, monkeypatch):
    for n in ("c1", "c2"):
        (tmp_path / f"{n}.wav").write_bytes(b"x")
    refs = refs_file(tmp_path, {"file": "c1.wav", "text": "a"}, {"file": "c2.wav", "text": "b"})
    monkeypatch.setattr(pw, "decode_audio", lambda path: np.zeros(16000, np.float32))
    stt = {"whisper": FakeStt("whisper", ["a"]), "whispercpp": FakeStt("whispercpp", ["a"])}
    monkeypatch.setattr(pw, "build_transcribers",
                        lambda args, prompt: {k: (lambda k=k: stt[k]) for k in stt})
    assert pw.main([str(tmp_path), str(refs), "--limit", "1"]) == 0
    assert stt["whisper"].n == 1


def test_a_clip_that_raises_is_recorded_and_the_run_goes_on(monkeypatch):
    class Boom(FakeStt):
        def transcribe(self, audio, sr, language):
            self.n += 1
            if self.n == 1:
                raise RuntimeError("bad clip")
            return super().transcribe(audio, sr, language)

    rows = rows3()[:2]
    audio = {r.name: np.zeros(16000, np.float32) for r in rows}
    out = pw.run_backend(Boom("whisper", ["x", "y", "z"]), rows, audio)
    assert out["c1"].error.startswith("RuntimeError") and out["c2"].text == "z"


def test_the_report_prints_the_avg_logprob_delta():
    results = {"whisper": {c.name: res(c.reference, lp=-0.40) for c in rows3()},
               "whispercpp": {c.name: res(c.reference, lp=-0.15) for c in rows3()}}
    s = pw.compare(rows3(), results)
    assert s["avg_logprob_delta"] == pytest.approx(0.25)
    text = pw.render(s, {"whisper": {"chunking_and_english_retry": False},
                         "whispercpp": {"chunking_and_english_retry": False}})
    assert "whisper.cpp minus faster-whisper: +0.250" in text
    assert "different quantities" in text and chr(0x2014) not in text


def test_the_delta_is_n_a_when_one_side_has_no_score():
    results = {"whisper": {c.name: res(c.reference, lp=None) for c in rows3()},
               "whispercpp": {c.name: res(c.reference) for c in rows3()}}
    s = pw.compare(rows3(), results)
    assert s["avg_logprob_delta"] is None
    assert "faster-whisper: n/a" in pw.render(s, {"whisper": {"chunking_and_english_retry": False},
                                                  "whispercpp": {"chunking_and_english_retry": False}})


def test_threads_reach_both_backends(monkeypatch):
    seen = {}

    class Local:
        def __init__(self, *a, **kw):
            seen["local"] = kw

    class Cpp:
        def __init__(self, *a, **kw):
            seen["cpp"] = kw

    import sayso.stt.whisper_local as wl
    import sayso.stt.whispercpp as wc
    monkeypatch.setattr(wl, "WhisperLocalTranscriber", Local)
    monkeypatch.setattr(wc, "WhisperCppTranscriber", Cpp)
    args = SimpleNamespace(faster_model="m", faster_compute="int8", beam=5, faster_device="cpu",
                           cpp_model="x", cpp_cpu=False, models_dir="", threads=6)
    makers = pw.build_transcribers(args, "p")
    makers["whisper"](), makers["whispercpp"]()
    assert seen["cpp"]["n_threads"] == 6 and callable(seen["local"]["model_factory"])
    args.threads = 0
    pw.build_transcribers(args, "p")["whisper"]()
    assert seen["local"]["model_factory"] is None


@pytest.mark.parametrize("cached", [True, False])
def test_the_threads_factory_loads_a_cached_model_without_a_request(monkeypatch, cached):
    """With --threads the script builds its own faster-whisper factory: like Sayso's, it asks for
    local files only when the model is on disk, so a cached model sends no request, and it sends
    no saved Hugging Face token."""
    import faster_whisper

    import sayso.stt.whisper_local as wl

    seen = {}

    def whisper_model(size, **kw):
        seen.update(kw, size=size)
        return "model"

    monkeypatch.setattr(faster_whisper, "WhisperModel", whisper_model)
    monkeypatch.setattr(wl, "whisper_cache_present", lambda size: cached)
    assert pw.faster_factory(6)("large-v3-turbo", "int8") == "model"
    assert seen == {"size": "large-v3-turbo", "device": "cpu", "compute_type": "int8",
                    "cpu_threads": 6, "local_files_only": cached, "use_auth_token": False}


def test_the_threads_flag_exists_and_defaults_to_the_librarys_own():
    src = Path(pw.__file__).read_text(encoding="utf-8")
    assert '"--threads"' in src and "default=0" in src


def test_the_setup_note_names_the_pyav_and_build_caveats():
    doc = pw.__doc__
    assert "locked environment" in doc and "av<16" in doc and "builds from source" in doc
