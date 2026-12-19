"""The Smart clean-up tier with a fake llama.cpp. No model file, no llama library, no network."""
import pytest

from sayso.config import RefineCfg
from sayso.pipeline import finalize
from sayso.refine import smart as smart_mod
from sayso.refine.smart import SmartRefiner, build_prompt


class FakeLlama:
    """Stands in for llama_cpp.Llama: replies with `reply`, a piece at a time."""

    def __init__(self, reply="", finish="stop", n_prompt=20, pieces=None, on_piece=None):
        self.reply, self.finish, self.n_prompt = reply, finish, n_prompt
        self.pieces = pieces or [reply]
        self.on_piece = on_piece
        self.prompts, self.tokenize_calls, self.completions, self.closed_streams = [], [], [], 0
        self.closed = False

    def tokenize(self, data, add_bos=True, special=False):
        self.tokenize_calls.append((data.decode("utf-8"), add_bos, special))
        return list(range(self.n_prompt))

    def create_completion(self, prompt, **kw):
        self.prompts.append(prompt)
        self.completions.append(kw)
        return self._stream()

    def _stream(self):
        try:
            for i, piece in enumerate(self.pieces):
                if self.on_piece:
                    self.on_piece(i)
                last = i == len(self.pieces) - 1
                yield {"choices": [{"text": piece, "finish_reason": self.finish if last else None}]}
        finally:
            self.closed_streams += 1

    def close(self):
        self.closed = True


def refiner(llm=None, path="/x/model.gguf", **kw):
    loads = []

    def loader(p, n_ctx, n_threads, use_gpu):
        loads.append((p, n_ctx, use_gpu))
        return llm

    r = SmartRefiner(lambda: path, loader=loader, **kw)
    r.loads = loads
    return r


def test_the_prompt_is_the_training_format_character_for_character():
    assert build_prompt("um मैं कल जा रहा हूँ") == (
        "<|im_start|>system\nClean this dictation. Keep every word.<|im_end|>\n"
        "<|im_start|>user\num मैं कल जा रहा हूँ<|im_end|>\n"
        "<|im_start|>assistant\n")


def test_it_decodes_greedily_stops_at_im_end_and_parses_special_tokens():
    llm = FakeLlama("मैं कल जा रहा हूँ।")
    r = refiner(llm)
    res = r.refine("um मैं कल जा रहा हूँ", "clean")
    assert res.text == "मैं कल जा रहा हूँ।" and not res.used_fallback and res.backend == "smart"
    kw = llm.completions[0]
    assert kw["temperature"] == 0.0 and kw["stop"] == ["<|im_end|>"] and kw["stream"] is True
    assert llm.prompts[0] == build_prompt("um मैं कल जा रहा हूँ")
    assert llm.tokenize_calls[0][1:] == (False, True)     # no BOS, special tokens parsed


def test_the_model_loads_once_and_close_gives_it_back():
    llm = FakeLlama("Hello there.")
    r = refiner(llm)
    r.refine("um hello there", "clean")
    r.refine("um hello there", "clean")
    assert len(r.loads) == 1
    r.close()
    r.close()
    assert llm.closed


def test_a_question_gets_its_mark_before_the_guards_look_at_it():
    llm = FakeLlama("तुम कहाँ जा रहे हो।")
    res = refiner(llm).refine("तुम कहाँ जा रहे हो", "clean")
    assert res.text == "तुम कहाँ जा रहे हो?" and not res.used_fallback


@pytest.mark.parametrize("raw,reply,reason", [
    ("कल की meeting में client ने budget approve कर दिया",
     "कल की meeting में client ने approve कर दिया।", "word_drift"),
    ("मैं कल दफ्तर जा रहा हूँ आज घर पर हूँ", "I am going to the office tomorrow and home today.",
     "word_drift"),
    ("the meeting is on monday", "the meeting is on monday " + "x " * 40, "word_drift"),
])
def test_a_reply_that_fails_a_guard_falls_back_to_the_transcript(raw, reply, reason):
    res = refiner(FakeLlama(reply)).refine(raw, "clean")
    assert res.used_fallback and res.reason == reason and res.text == raw


def test_a_script_flip_is_refused():
    raw = "मैं कल दफ्तर जा रहा हूँ"
    res = refiner(FakeLlama("main kal daftar ja raha hoon")).refine(raw, "clean")
    assert res.used_fallback and res.reason in ("word_drift", "script_flip")
    assert res.text == raw


def test_the_length_guard_runs_when_the_words_are_kept():
    raw = "ok sure"
    res = refiner(FakeLlama("ok sure" + "." * 40)).refine(raw, "clean")
    assert res.used_fallback and res.reason == "length_ratio"


def test_a_repetition_loop_in_the_reply_is_trimmed_not_pasted():
    raw = "send the file to the client today"
    reply = "Send the file to the client today. " + "today " * 12
    res = refiner(FakeLlama(reply)).refine(raw, "clean")
    assert res.loop_trimmed or res.used_fallback
    assert "today today today today" not in res.text


def test_no_model_file_is_a_fallback_not_a_crash():
    r = SmartRefiner(lambda: None, loader=lambda *a: pytest.fail("must not load"))
    res = r.refine("um hello there", "clean")
    assert res.used_fallback and res.reason == "no_model" and res.text == "um hello there"
    assert r.warmup() >= 0 and r.last_warmup_error == "no_model"


def test_a_missing_runtime_is_named():
    def loader(*a):
        raise ImportError("no llama")

    res = SmartRefiner(lambda: "/x", loader=loader).refine("um hello there", "clean")
    assert res.used_fallback and res.reason == "no_runtime"


def test_a_load_error_is_a_fallback_with_the_error_class():
    def loader(*a):
        raise ValueError("bad file")

    r = SmartRefiner(lambda: "/x", loader=loader)
    assert r.refine("um hello there", "clean").reason == "ValueError"
    assert r.warmup() >= 0 and r.last_warmup_error == "ValueError"


def test_warmup_loads_the_model_and_a_good_one_reports_no_error():
    r = refiner(FakeLlama("x"))
    r.warmup()
    assert r.last_warmup_error == "" and len(r.loads) == 1


@pytest.mark.parametrize("mode", ["hindi", "english", "formal"])
def test_other_modes_step_aside(mode):
    llm = FakeLlama("whatever")
    res = refiner(llm).refine("um hello there", mode)
    assert res.used_fallback and res.reason == "mode_unsupported" and not llm.prompts


def test_a_bad_mode_raises_like_the_other_refiners():
    with pytest.raises(ValueError):
        refiner(FakeLlama()).refine("hello", "shout")


def test_a_reply_cut_off_by_the_token_budget_is_never_pasted():
    res = refiner(FakeLlama("half a sent", finish="length")).refine("half a sentence here", "clean")
    assert res.used_fallback and res.reason == "truncated"


def test_a_very_long_input_is_left_alone():
    llm = FakeLlama("x", n_prompt=smart_mod.MAX_PROMPT_TOKENS + 1)
    res = refiner(llm).refine("word " * 5, "clean")
    assert res.used_fallback and res.reason == "too_long" and not llm.completions


def test_a_slow_generation_times_out_and_is_stopped():
    t = [0.0]

    def clock():
        return t[0]

    llm = FakeLlama(pieces=["a ", "b ", "c "], on_piece=lambda i: t.__setitem__(0, t[0] + 6.0))
    r = refiner(llm, timeout_s=10.0, clock=clock)
    res = r.refine("a b c", "clean")
    assert res.used_fallback and res.reason == "timeout"
    assert llm.closed_streams == 1          # the generator was closed, not left half-run


def test_an_empty_reply_is_a_fallback():
    res = refiner(FakeLlama("   ")).refine("um hello there", "clean")
    assert res.used_fallback and res.reason == "empty"


def test_an_error_while_generating_is_a_fallback():
    class Broken(FakeLlama):
        def create_completion(self, prompt, **kw):
            raise RuntimeError("metal went away")

    res = refiner(Broken()).refine("um hello there", "clean")
    assert res.used_fallback and res.reason == "RuntimeError"


def test_an_empty_transcript_is_returned_as_it_is():
    res = refiner(FakeLlama("x")).refine("   ", "clean")
    assert not res.used_fallback and res.text == "   "


# ---- through the pipeline: the same fallbacks the Power tier gets ----------------------------

LONG = "um कल की meeting में client ने uh budget approve कर दिया और हम सब खुश हैं"


def test_a_rejected_reply_pastes_the_basic_cleanup_through_the_pipeline():
    r = refiner(FakeLlama("कल की meeting में client ने approve कर दिया।"))   # drops "budget"
    fin = finalize(LONG, RefineCfg(backend="smart", fallback="basic"), r)
    assert fin.used_fallback and fin.reason == "word_drift" and fin.fallback_basic
    assert "budget" in fin.text and " um " not in f" {fin.text} "


def test_a_rejected_reply_pastes_the_raw_text_when_fallback_is_raw():
    r = refiner(FakeLlama("something else entirely"))
    fin = finalize(LONG, RefineCfg(backend="smart", fallback="raw"), r)
    assert fin.used_fallback and fin.text.startswith("um कल की meeting")


def test_a_good_reply_is_pasted_through_the_pipeline():
    r = refiner(FakeLlama("कल की meeting में client ने budget approve कर दिया और हम सब खुश हैं।"))
    fin = finalize(LONG, RefineCfg(backend="smart"), r)
    assert not fin.used_fallback and fin.refine_backend == "smart"
    assert fin.text.startswith("कल की meeting")
