import pytest

from sayso.refine.base import MODES, RefineResult, system_prompt
from sayso.refine.none import NoneRefiner
from sayso.refine.ollama_refiner import OllamaRefiner

HOST = "http://127.0.0.1:11434"


def _tok(n: int) -> str:
    """A string of exactly `n` characters that tokenises to a single word, "ok". The word_drift
    guardrail now runs in clean/formal mode alongside the length checks below, so these fixtures
    can no longer be arbitrary runs of "a" (a lone 50-char token) against a differently-sized
    lone token of "a" -- that would always look like every word was dropped and a new one added.
    Padding with periods keeps the exact character count these tests assert on without adding a
    second token: periods are delimiters, so they disappear from the token stream entirely."""
    assert n >= 2
    return "ok" + "." * (n - 2)


TEXT50 = _tok(50)  # allowance = max(15, 0.4 * 50) = 20


def test_modes_and_prompts_have_no_em_dash_and_end_with_output_only():
    assert MODES == ("clean", "hindi", "english", "formal")
    for m in MODES:
        p = system_prompt(m)
        assert "\u2014" not in p
        assert p.rstrip().endswith("No preamble, no quotes, no explanation.")
    assert "Devanagari" in system_prompt("hindi")
    assert "English" in system_prompt("english")


def test_rule_6_and_its_examples_appear_exactly_once_in_clean_prompt():
    p = system_prompt("clean")
    assert p.count("The output must contain every non-filler word of the input.") == 1
    assert p.count("um कैसा चल रहा है how is it going uh") == 1
    assert p.count("कैसा चल रहा है? How is it going?") == 1
    assert p.count("मैं ठीक हूँ I am fine thanks") == 1
    assert p.count("मैं ठीक हूँ। I am fine, thanks.") == 1


def test_none_refiner_passthrough_and_warmup():
    r = NoneRefiner().refine("um so hello", "clean")
    assert r == RefineResult(text="um so hello", used_fallback=False, reason="", backend="none")
    assert NoneRefiner().warmup() == 0.0
    assert NoneRefiner().last_warmup_error == ""  # there is no backend to be unreachable


class FakeClient:
    """Streams `chunks` (or `reply` as one chunk) the way ollama.Client.chat(stream=True) does."""

    def __init__(self, reply=None, exc=None, chunks=None):
        self.reply, self.exc, self.chunks, self.calls = reply, exc, chunks, []

    def chat(self, **kw):
        self.calls.append(kw)
        if self.exc:
            raise self.exc
        pieces = self.chunks if self.chunks is not None else [self.reply]
        return iter({"message": {"content": p}} for p in pieces)


def make(client, clock=None, **extra):
    kw = {"client_factory": lambda host, timeout: client, **extra}
    if clock is not None:
        kw["clock"] = clock
    return OllamaRefiner("qwen2.5:1.5b", HOST, 8.0, "30m", **kw)


def test_ollama_returns_cleaned_text_and_passes_params():
    c = FakeClient(chunks=["  मैं आज ", "meeting में हूँ।  "])
    r = make(c).refine("um मैं आज uh meeting में हूँ", "clean")
    assert r.text == "मैं आज meeting में हूँ।"
    assert r.used_fallback is False
    assert r.backend == "ollama"
    kw = c.calls[0]
    assert kw["model"] == "qwen2.5:1.5b"
    assert kw["keep_alive"] == "30m"
    assert kw["stream"] is True
    assert kw["think"] is False
    assert kw["messages"][0]["role"] == "system"
    assert kw["messages"][1] == {"role": "user", "content": "um मैं आज uh meeting में हूँ"}
    assert kw["options"]["temperature"] == 0.0  # deterministic: four runs at 0.2 gave four outputs
    # The server default is 32768 tokens and the KV cache for it is allocated up front, which
    # is how a 4.7 GB model ends up resident at 6.4 GB on a 16 GB Mac. 4096 and not less: a
    # 120 s Devanagari dictation plus the system prompt plus num_predict=1024 overflows 2048,
    # and an overflow costs the system prompt.
    assert kw["options"]["num_ctx"] == 4096


def test_num_ctx_defaults_to_4096_everywhere_it_is_used():
    """Not configured: refine, warm-up and the yield gate all keep today's 4096."""
    c = FakeClient(reply="ok ok ok")
    r = make(c)
    assert r.num_ctx == 4096
    assert r._yield_gate.num_ctx == 4096
    r.warmup()
    assert c.calls[0]["options"]["num_ctx"] == 4096


def test_a_configured_num_ctx_is_what_a_refine_sends():
    c = FakeClient(chunks=["  मैं आज ", "meeting में हूँ।  "])
    make(c, num_ctx=24576).refine("um मैं आज uh meeting में हूँ", "clean")
    assert c.calls[0]["options"]["num_ctx"] == 24576
    assert c.calls[0]["options"]["num_predict"] == 1024  # the other options ride beside it
    assert c.calls[0]["options"]["temperature"] == 0.0


def test_a_configured_num_ctx_is_what_the_warmup_sends_cached_client_and_one_off():
    cached = FakeClient(reply="ok")
    make(cached, num_ctx=24576).warmup()
    assert cached.calls[0]["options"]["num_ctx"] == 24576
    one_off = FakeClient(reply="ok")
    make(one_off, num_ctx=24576).warmup(timeout_s=30.0)
    assert one_off.calls[0]["options"]["num_ctx"] == 24576


def test_the_yield_gate_compares_against_the_configured_num_ctx():
    """At 24576 the resident entry the gate looks for is the one at 24576. The runner at the
    old 4096 is the same model at a context that is not ours, so it is not resident."""
    at_24576 = {"models": [{"name": "qwen2.5:1.5b", "context_length": 24576, "size_vram": 1}]}
    at_4096 = {"models": [{"name": "qwen2.5:1.5b", "context_length": 4096, "size_vram": 1}]}
    no_room = lambda: 1 * 1024 ** 3
    unused = lambda: (_ for _ in ()).throw(AssertionError("unused"))
    configured = make(FakeClient(reply="ok"), num_ctx=24576, ps_fetcher=lambda: at_24576,
                      free_mem_fetcher=unused)
    assert configured.should_yield() == (False, [])
    stale = make(FakeClient(reply="ok"), num_ctx=24576, ps_fetcher=lambda: at_4096,
                 free_mem_fetcher=no_room)
    assert stale.should_yield() == (True, ["qwen2.5:1.5b (ctx 4096)"])
    default = make(FakeClient(reply="ok"), ps_fetcher=lambda: at_24576, free_mem_fetcher=no_room)
    assert default.should_yield() == (True, ["qwen2.5:1.5b (ctx 24576)"])


def test_a_looping_raw_input_sends_the_trimmed_text_to_the_model_not_the_raw_loop():
    """bench.py (and anything else that calls refine() directly, bypassing
    pipeline.finalize()'s own top-level trim) must still send the model a cleaned-up prompt:
    the loop the model sees in its own input should already be gone by the time it starts
    generating, not just cleaned up afterward on the way out."""
    text = ("start " + "loop " * 6 + "end").strip()
    c = FakeClient(reply="start loop end")
    make(c).refine(text, "clean")
    assert c.calls[0]["messages"][1] == {"role": "user", "content": "start loop end"}


def test_ollama_null_content_chunk_is_ignored_not_stringified():
    # A chunk with an explicit content: null (legal on a done frame, or a model
    # misbehaving under think=False) must not splice the literal text "None" into
    # the accumulated output and must not silently skip the fallback contract.
    c = FakeClient(chunks=[_tok(15), None, "." * 15])
    r = make(c).refine(TEXT50, "clean")  # combined _tok(30), delta -20, within allowance 20
    assert r.used_fallback is False
    assert "None" not in r.text
    assert r.text == _tok(30)


def test_ollama_exception_falls_back_to_raw():
    r = make(FakeClient(exc=ConnectionError("down"))).refine("raw text here", "clean")
    assert r.text == "raw text here"
    assert r.used_fallback is True
    assert r.reason == "ConnectionError"


@pytest.mark.parametrize("reply", [_tok(29), _tok(71)])  # delta -21 and +21, allowance 20
def test_ollama_length_guardrail_rejects_big_changes(reply):
    r = make(FakeClient(reply=reply)).refine(TEXT50, "clean")
    assert r.used_fallback is True
    assert r.reason == "length_ratio"
    assert r.text == TEXT50


@pytest.mark.parametrize("reply", [_tok(30), _tok(70)])  # delta -20 and +20, on the boundary
def test_ollama_length_guardrail_accepts_within_allowance(reply):
    r = make(FakeClient(reply=reply)).refine(TEXT50, "clean")
    assert r.used_fallback is False and r.text == reply


def test_short_input_gets_a_15_char_allowance():
    text = "hi"  # 0.4 * 2 < 15, so allowance is 15
    assert make(FakeClient(reply="hi" + "." * 15)).refine(text, "clean").used_fallback is False
    r = make(FakeClient(reply="hi" + "." * 16)).refine(text, "clean")
    assert r.used_fallback is True and r.reason == "length_ratio"


def test_formal_mode_may_shorten_freely_but_not_grow():
    assert make(FakeClient(reply=_tok(10))).refine(TEXT50, "formal").used_fallback is False
    r = make(FakeClient(reply=_tok(71))).refine(TEXT50, "formal")
    assert r.used_fallback is True and r.reason == "length_ratio"


def test_english_mode_skips_length_guardrail():
    r = make(FakeClient(reply="a" * 200)).refine(TEXT50, "english")
    assert r.used_fallback is False and r.text == "a" * 200


def test_ollama_empty_reply_falls_back():
    r = make(FakeClient(reply="")).refine("something said", "clean")
    assert r.used_fallback and r.reason == "empty"


def test_ollama_timeout_stops_consuming_and_falls_back():
    ticks = iter([0.0, 3.0, 9.0, 9.5, 10.0])  # t0, after chunk 1, after chunk 2 (past 8 s)
    consumed = []

    def stream():
        for piece in ["one ", "two ", "three ", "four "]:
            consumed.append(piece)
            yield {"message": {"content": piece}}

    class SlowClient:
        def chat(self, **kw):
            return stream()

    r = make(SlowClient(), clock=lambda: next(ticks)).refine("some text of a sensible length", "clean")
    assert r.used_fallback is True and r.reason == "timeout"
    assert r.text == "some text of a sensible length"
    assert consumed == ["one ", "two "]


def test_warmup_sends_tiny_chat_and_ignores_errors():
    c = FakeClient(reply="ok")
    r = make(c)
    took = r.warmup()
    assert c.calls[0]["messages"][-1] == {"role": "user", "content": "ok"}
    assert c.calls[0]["options"]["num_predict"] == 1
    assert c.calls[0]["options"]["num_ctx"] == 4096  # warm-up sizes the KV cache, so it matters here
    assert c.calls[0]["think"] is False
    assert isinstance(took, float)
    assert r.last_warmup_error == ""
    make(FakeClient(exc=ConnectionError("down"))).warmup()  # must not raise


def test_warmup_with_a_timeout_uses_a_separate_client_and_keeps_the_cached_one():
    """A cold Ollama model load can take several seconds -- far longer than the short
    request-path timeout, which is sized to keep the Mac client inside its own budget. When
    `warmup` is given its own `timeout_s`, it must build a second client at that timeout via
    the factory rather than reusing (or replacing) the cached request-path client, so a slow
    warm-up load never inherits the short timeout and the request path never inherits the
    long one."""
    request_client = FakeClient(reply="ok")
    warmup_clients = []

    def factory(host, timeout):
        if timeout == 120:
            c = FakeClient(reply="ok")
            warmup_clients.append(c)
            return c
        assert timeout == 8.0  # the refiner's own configured request-path timeout
        return request_client

    r = OllamaRefiner("qwen2.5:1.5b", HOST, 8.0, "30m", client_factory=factory)
    took = r.warmup(timeout_s=120)
    assert isinstance(took, float)
    assert len(warmup_clients) == 1
    assert warmup_clients[0].calls[0]["messages"][-1] == {"role": "user", "content": "ok"}
    assert request_client.calls == []  # the cached request-path client was never touched
    assert r._client is None  # and it was never built or cached by this call either

    r.refine("some text", "clean")  # now the cached client is built, at the short timeout
    assert request_client.calls[0]["messages"][-1] == {"role": "user", "content": "some text"}
    assert r._client is request_client


def test_warmup_without_a_timeout_uses_the_cached_client_as_before():
    c = FakeClient(reply="ok")
    r = make(c)
    r.refine("hi", "clean")  # builds and caches the request-path client
    assert r._client is c
    r.warmup()
    assert len(c.calls) == 2  # the refine call, then warmup on the same cached client
    assert r._client is c


def test_warmup_with_a_timeout_still_records_its_own_error():
    r = OllamaRefiner("qwen2.5:1.5b", HOST, 8.0, "30m",
                      client_factory=lambda host, timeout: FakeClient(exc=ConnectionError("down")))
    r.warmup(timeout_s=120)
    assert r.last_warmup_error == "ConnectionError"


def test_warmup_stops_consuming_a_dribbling_stream_and_records_a_timeout():
    """The client's own `timeout` is a per-read socket timeout: a server that keeps sending
    small chunks (or one stuck generating forever) never trips it. `warmup` must check its
    own wall clock per chunk, the same way `refine()` does, so a dribbling stream cannot hold
    the keepalive thread open indefinitely."""
    ticks = iter([0.0, 3.0, 9.0, 9.5])  # t0, after chunk 1, after chunk 2 (past the 8s budget)
    consumed = []

    def stream():
        for piece in ["a", "b", "c"]:
            consumed.append(piece)
            yield {"message": {"content": piece}}

    class SlowClient:
        def chat(self, **kw):
            return stream()

    r = make(SlowClient(), clock=lambda: next(ticks))  # `make` sets timeout_s to 8.0
    took = r.warmup()
    assert r.last_warmup_error == "timeout"
    assert consumed == ["a", "b"]
    assert isinstance(took, float)


def test_warmup_with_its_own_timeout_also_stops_on_a_dribbling_stream():
    ticks = iter([0.0, 3.0, 130.0, 130.5])  # past the 120s warm-up budget, not the 8s request one
    consumed = []

    def stream():
        for piece in ["a", "b", "c"]:
            consumed.append(piece)
            yield {"message": {"content": piece}}

    class SlowClient:
        def chat(self, **kw):
            return stream()

    r = OllamaRefiner("qwen2.5:1.5b", HOST, 8.0, "30m",
                      client_factory=lambda host, timeout: SlowClient(),
                      clock=lambda: next(ticks))
    r.warmup(timeout_s=120)
    assert r.last_warmup_error == "timeout"
    assert consumed == ["a", "b"]


def test_warmup_with_a_timeout_closes_the_one_off_client_but_not_the_cached_one():
    """Nit fix: the ephemeral client built for a `timeout_s` warm-up is never used again, so
    it must be closed if it can be; the cached request-path client must never be closed by a
    warm-up, since a later `refine()` call still needs it."""
    closed = []

    class ClosableClient(FakeClient):
        def close(self):
            closed.append(1)

    cached = FakeClient(reply="ok")

    def factory(host, timeout):
        return ClosableClient(reply="ok") if timeout == 120 else cached

    r = OllamaRefiner("qwen2.5:1.5b", HOST, 8.0, "30m", client_factory=factory)
    r.warmup(timeout_s=120)
    assert closed == [1]
    r.warmup()  # builds and uses the cached client, which has no close() -- must not raise
    assert r._client is cached
    assert closed == [1]  # still just the one-off client, never the cached one


def test_warmup_records_why_the_backend_was_unreachable():
    """A swallowed warm-up error is a refiner that falls back on every dictation with nothing
    at the terminal to say why. cmd_run reads this attribute and prints one line."""
    r = make(FakeClient(exc=ConnectionError("connection refused")))
    r.warmup()
    assert r.last_warmup_error == "ConnectionError"
    assert r.refine("raw text here", "clean").used_fallback is True
    r._factory = lambda host, timeout: FakeClient(reply="cleaned up now")
    r._client = None
    r.warmup()
    assert r.last_warmup_error == ""  # a later warm-up that works clears it


def test_unknown_mode_raises():
    with pytest.raises(ValueError):
        make(FakeClient(reply="x")).refine("x", "bogus")


# Script-flip guardrail: cleanup that swings a script-pure input to the opposite script
# entirely is a stronger, more concrete failure than a length change (the length guardrail
# alone can miss it, since a translated sentence often lands within the length allowance).
ENGLISH_INPUT = "we ship the new feature next Monday for the client team"
DEVANAGARI_REPLY = "हम अगले सोमवार को ग्राहक टीम के लिए नई सुविधा भेजेंगे शीघ्र ही"


def test_script_flip_english_input_devanagari_reply_falls_back_in_clean_mode():
    # A full script flip is also a full reword: every token differs, so word_drift (which runs
    # first, and is active in clean mode) is what actually catches this here, not script_flip --
    # script_flip is unreachable in clean mode for exactly this reason. See
    # test_script_flip_reason_is_reachable_when_word_drift_does_not_trip below, which exercises
    # it via formal mode, where word_drift does not run.
    r = make(FakeClient(reply=DEVANAGARI_REPLY)).refine(ENGLISH_INPUT, "clean")
    assert r.used_fallback is True
    assert r.reason == "word_drift"
    assert r.text == ENGLISH_INPUT


def test_script_flip_devanagari_input_english_reply_falls_back_in_formal_mode():
    # word_drift does not run in formal mode, so script_flip is the guardrail that catches this.
    r = make(FakeClient(reply=ENGLISH_INPUT)).refine(DEVANAGARI_REPLY, "formal")
    assert r.used_fallback is True
    assert r.reason == "script_flip"
    assert r.text == DEVANAGARI_REPLY


def test_script_flip_reason_is_reachable_when_word_drift_does_not_trip():
    # Same fixtures as the clean-mode test above, but in formal mode, where word_drift is
    # inactive: script_flip fires on its own here, unmasked.
    r = make(FakeClient(reply=DEVANAGARI_REPLY)).refine(ENGLISH_INPUT, "formal")
    assert r.used_fallback is True
    assert r.reason == "script_flip"
    assert r.text == ENGLISH_INPUT


def test_script_flip_does_not_trip_on_a_hinglish_mix():
    text = "कल की meeting में client ने budget approve कर दिया था uh"
    reply = "कल की meeting में client ने budget approve कर दिया था।"
    r = make(FakeClient(reply=reply)).refine(text, "clean")
    assert r.used_fallback is False
    assert r.text == reply


def test_script_flip_check_is_skipped_in_hindi_and_english_modes():
    r = make(FakeClient(reply=DEVANAGARI_REPLY)).refine(ENGLISH_INPUT, "hindi")
    assert r.used_fallback is False
    assert r.text == DEVANAGARI_REPLY
    r = make(FakeClient(reply=ENGLISH_INPUT)).refine(DEVANAGARI_REPLY, "english")
    assert r.used_fallback is False
    assert r.text == ENGLISH_INPUT


def test_script_flip_check_is_skipped_under_three_tokens():
    # script_flip itself is skipped below SCRIPT_FLIP_MIN_TOKENS, but word_drift has no such
    # exemption and fires first: every token here is a full reword, not just a script change.
    text = "hi there"  # 2 tokens
    reply = "नमस्ते वहाँ पर"
    r = make(FakeClient(reply=reply)).refine(text, "clean")
    assert r.used_fallback is True
    assert r.reason == "word_drift"


# word_drift guardrail: a known failure shape, where two short Hindi questions come
# back reworded within the length allowance -- "vendor का कुछ mail आया कि नहीं?" gained क्या and
# lost कि नहीं, and "vendor से कोई mail आया?" lost "vendor से" outright. Neither length_ratio
# nor script_flip notices either failure.


def test_word_drift_catches_an_added_word_and_a_dropped_negation_in_clean_mode():
    text = "vendor का कुछ mail आया कि नहीं?"
    reply = "क्या vendor का कुछ mail आया?"
    r = make(FakeClient(reply=reply)).refine(text, "clean")
    assert r.used_fallback is True
    assert r.reason == "word_drift"
    assert r.text == text


def test_word_drift_catches_a_dropped_subject_in_clean_mode():
    text = "vendor से कोई mail आया?"
    reply = "कोई mail आया।"
    r = make(FakeClient(reply=reply)).refine(text, "clean")
    assert r.used_fallback is True
    assert r.reason == "word_drift"
    assert r.text == text


def test_word_drift_allows_filler_removal_and_danda_addition():
    text = "um so कल की meeting में client ने uh budget approve कर दिया"
    reply = "कल की meeting में client ने budget approve कर दिया।"
    r = make(FakeClient(reply=reply)).refine(text, "clean")
    assert r.used_fallback is False
    assert r.text == reply


def test_word_drift_is_case_insensitive():
    r = make(FakeClient(reply="email भेज दिया क्या?")).refine("Email भेज दिया क्या?", "clean")
    assert r.used_fallback is False


def test_word_drift_allows_stutter_collapse():
    r = make(FakeClient(reply="We ship on Monday.")).refine("we ship on on Monday", "clean")
    assert r.used_fallback is False


def test_word_drift_passes_an_unchanged_bilingual_question():
    text = "आप कहाँ जा रहे हैं? Where are you going?"
    r = make(FakeClient(reply=text)).refine(text, "clean")
    assert r.used_fallback is False
    assert r.text == text


def test_word_drift_rejects_a_single_added_word():
    r = make(FakeClient(reply="कल मीटिंग बिल्कुल है")).refine("कल मीटिंग है", "clean")
    assert r.used_fallback is True
    assert r.reason == "word_drift"


def test_word_drift_is_skipped_in_hindi_and_english_modes():
    text = "vendor का कुछ mail आया कि नहीं?"
    reply = "क्या vendor का कुछ mail आया?"
    assert make(FakeClient(reply=reply)).refine(text, "hindi").used_fallback is False
    assert make(FakeClient(reply=reply)).refine(text, "english").used_fallback is False


def test_word_drift_is_skipped_in_formal_mode_even_when_tightening_drops_real_words():
    # formal mode's whole job is to tighten wording, which legitimately drops and replaces
    # words -- word_drift only runs in clean mode, so dropping "please" and "final" here (both
    # real, non-filler words) must not cause a fallback.
    text = "Please confirm the final budget approval by tomorrow for the client team"
    reply = "Confirm the budget approval by tomorrow."
    r = make(FakeClient(reply=reply)).refine(text, "formal")
    assert r.used_fallback is False
    assert r.text == reply


# ---- repetition-loop guardrail --------------------------------------------------------------
# word_drift is a presence check, so it cannot see a hallucinated repetition
# loop the refiner faithfully preserves. All text below
# is invented; the repeated placeholder word is the point under test.
# Six repeats (REPETITION_MIN_TOKEN_RUN): a run of five or fewer is left alone as ordinary
# emphatic speech (see test_textstats.py), so both the raw text and the reply need six or more
# here for either one to actually get trimmed.
LOOP6 = "घूम " * 6


def test_a_repeated_loop_in_the_reply_is_trimmed_not_rejected_to_raw():
    text = ("start " + LOOP6 + "end").strip()  # raw whisper text: the loop is already here too
    reply = ("start " + LOOP6 + "end").strip()  # the model faithfully reproduced it
    r = make(FakeClient(reply=reply)).refine(text, "clean")
    assert r.used_fallback is False  # trimming is a successful refine, not a fallback to raw
    assert r.reason == "repetition_loop"
    assert r.text == "start घूम end"


def test_a_short_repeat_below_the_threshold_is_not_treated_as_a_loop():
    text = "start घूम घूम end"
    reply = "start घूम घूम end।"
    r = make(FakeClient(reply=reply)).refine(text, "clean")
    assert r.used_fallback is False
    assert r.reason == ""
    assert r.text == reply


def test_a_repeated_two_word_phrase_in_the_reply_is_trimmed():
    text = ("start " + "फिर से " * 4 + "end").strip()
    reply = ("start " + "फिर से " * 4 + "end").strip()
    r = make(FakeClient(reply=reply)).refine(text, "clean")
    assert r.used_fallback is False
    assert r.reason == "repetition_loop"
    assert r.text == "start फिर से end"


def test_a_trimmed_loop_does_not_also_trip_word_drift_or_length_ratio():
    """A big trim shortens the text far past length_ok's ordinary allowance; the loop check
    must win outright rather than hand a now-short reply to the other guardrails."""
    text = "पहले " + "घूम " * 20 + "बाद में"
    reply = "पहले " + "घूम " * 20 + "बाद में"
    r = make(FakeClient(reply=reply)).refine(text.strip(), "clean")
    assert r.used_fallback is False
    assert r.reason == "repetition_loop"
    assert r.text == "पहले घूम बाद में"


def test_a_loop_already_in_the_raw_text_is_trimmed_even_on_a_guardrail_fallback():
    """The raw text is whisper's, not the refiner's, and can carry the same hallucinated loop.
    A fallback to "raw" should not re-paste an untrimmed loop it could fix for free."""
    text = ("start " + LOOP6 + "end").strip()
    reply = "पूरी तरह से अलग जवाब जो raw से कोई मेल नहीं खाता"  # unrelated: forces word_drift
    r = make(FakeClient(reply=reply)).refine(text, "clean")
    assert r.used_fallback is True
    assert r.reason == "word_drift"
    assert r.text == "start घूम end"


def test_loop_trimmed_is_true_on_a_fallback_for_a_different_reason():
    """reason can only ever report one thing, and a real fallback reason (word_drift here)
    wins that slot over "repetition_loop" -- but the fact that a loop was ALSO trimmed out of
    the raw/pasted text must not be lost just because reason is busy reporting something else.
    This is what loop_trimmed is for, carried independently of reason."""
    text = ("start " + LOOP6 + "end").strip()
    reply = "पूरी तरह से अलग जवाब जो raw से कोई मेल नहीं खाता"  # unrelated: forces word_drift
    r = make(FakeClient(reply=reply)).refine(text, "clean")
    assert r.used_fallback is True and r.reason == "word_drift"
    assert r.loop_trimmed is True


def test_loop_trimmed_is_false_on_an_ordinary_fallback_with_no_loop():
    r = make(FakeClient(exc=ConnectionError("down"))).refine("raw text here", "clean")
    assert r.used_fallback is True
    assert r.loop_trimmed is False


def test_loop_trimmed_is_true_when_the_reply_itself_loops():
    text = ("start " + LOOP6 + "end").strip()
    reply = ("start " + LOOP6 + "end").strip()
    r = make(FakeClient(reply=reply)).refine(text, "clean")
    assert r.reason == "repetition_loop"
    assert r.loop_trimmed is True


def test_loop_trimmed_is_true_on_an_otherwise_clean_success_when_the_raw_had_a_loop():
    """The raw input's loop is gone by the time the model even sees it (it is fed the trimmed
    text), so a fully successful, non-fallback refine can still owe its clean pasted text to a
    trim that happened before generation -- that should still be visible. The model faithfully
    echoes the already-trimmed input unchanged, so no other guardrail fires."""
    text = ("start " + LOOP6 + "end").strip()
    r = make(FakeClient(reply="start घूम end")).refine(text, "clean")
    assert r.used_fallback is False and r.reason == ""
    assert r.loop_trimmed is True


def test_loop_trimmed_is_false_on_an_ordinary_clean_success():
    r = make(FakeClient(reply="कल की meeting में client ने budget approve कर दिया।")) \
        .refine("um कल की meeting में client ने uh budget approve कर दिया", "clean")
    assert r.used_fallback is False and r.reason == ""
    assert r.loop_trimmed is False


def test_a_loop_in_the_raw_text_is_trimmed_on_a_timeout_fallback_too():
    text = ("start " + LOOP6 + "end").strip()

    class SlowClock:
        def __init__(self):
            self.calls = 0

        def __call__(self):
            self.calls += 1
            return 0.0 if self.calls == 1 else 100.0

    r = make(FakeClient(chunks=["partial"]), clock=SlowClock()).refine(text, "clean")
    assert r.used_fallback is True
    assert r.reason == "timeout"
    assert r.text == "start घूम end"


def test_a_clean_reply_with_no_loop_is_unaffected_by_the_new_guardrail():
    text = "client ने आज budget approve कर दिया"
    reply = "client ने आज budget approve कर दिया।"
    r = make(FakeClient(reply=reply)).refine(text, "clean")
    assert r.used_fallback is False
    assert r.reason == ""
    assert r.text == reply


def test_a_translated_reply_containing_a_loop_still_falls_back_to_word_drift():
    """A loop is not a licence to skip the other guardrails: a reply that both loops AND
    translates the input must still report the real failure (word_drift), not quietly say
    "repetition_loop" as if trimming were all that happened to it."""
    text = "please send the file to the client today for review"
    reply = ("कृपया " + LOOP6 + "फ़ाइल भेजें").strip()  # translated, and loops on its own
    r = make(FakeClient(reply=reply)).refine(text, "clean")
    assert r.used_fallback is True
    assert r.reason == "word_drift"
    assert r.text == text  # no loop in the raw itself, so the raw is returned untouched


# ---- should_yield: gives way to other GPU work rather than fight it for the refiner's slot ----

def test_should_yield_is_false_when_the_gate_is_disabled():
    """`yield_to_gpu_work=False` must never even ask the gate, so a refiner constructed with it
    off behaves exactly as before this feature existed."""
    calls = []
    r = OllamaRefiner("qwen3-coder:30b", HOST, 8.0, "30m", yield_to_gpu_work=False,
                      ps_fetcher=lambda: calls.append(1) or {"models": []},
                      free_mem_fetcher=lambda: calls.append(1) or 0)
    assert r.should_yield() == (False, [])
    assert calls == []


def test_should_yield_defers_to_the_gate_when_enabled():
    ps = {"models": [{"name": "qwen3-coder:30b-64k", "context_length": 65536,
                      "size_vram": 25 * 1024 ** 3}]}
    r = OllamaRefiner("qwen3-coder:30b", HOST, 8.0, "30m", yield_to_gpu_work=True,
                      yield_min_free_margin_gb=2.0, refiner_vram_gb_default=20.0,
                      ps_fetcher=lambda: ps, free_mem_fetcher=lambda: 5 * 1024 ** 3)
    assert r.should_yield() == (True, ["qwen3-coder:30b-64k"])


def test_should_yield_uses_this_refiners_own_model_name_and_num_ctx():
    ps = {"models": [{"name": "qwen2.5:1.5b", "context_length": 4096, "size_vram": 1}]}
    r = OllamaRefiner("qwen2.5:1.5b", HOST, 8.0, "30m", ps_fetcher=lambda: ps,
                      free_mem_fetcher=lambda: (_ for _ in ()).throw(AssertionError("unused")))
    assert r.should_yield() == (False, [])  # resident at the right context: never asks for free


def test_should_yield_defaults_to_querying_ollamas_own_host(monkeypatch):
    """No fetchers injected: the default ps_fetcher must GET this refiner's own configured
    host's /api/ps, not some other address. subprocess.run is monkeypatched too -- an empty
    /api/ps means nothing is resident, so should_yield() would otherwise fall through to a
    REAL nvidia-smi call on whatever machine runs this suite."""
    import io
    import subprocess

    from sayso.refine import gpu_yield

    seen = []

    def fake_open_url(url, timeout_s):
        seen.append((url, timeout_s))
        return io.BytesIO(b'{"models": []}')

    def must_not_run(*a, **kw):
        raise AssertionError("this test must never shell out to a real nvidia-smi")

    monkeypatch.setattr(gpu_yield, "open_url", fake_open_url)
    monkeypatch.setattr(subprocess, "run", must_not_run)
    r = OllamaRefiner("qwen2.5:1.5b", HOST, 8.0, "30m", free_mem_fetcher=lambda: 30 * 1024 ** 3)
    assert r.should_yield() == (False, [])
    assert seen and seen[0][0] == f"{HOST}/api/ps"


def test_a_script_flipped_reply_containing_a_loop_still_falls_back_to_script_flip():
    """formal mode has no word_drift check, so this isolates script_flip specifically: a
    reply that flips script AND loops must still report script_flip, not repetition_loop."""
    text = "please send the file to the client today for review"
    reply = ("कृपया " + LOOP6 + "फ़ाइल भेजें").strip()
    r = make(FakeClient(reply=reply)).refine(text, "formal")
    assert r.used_fallback is True
    assert r.reason == "script_flip"
    assert r.text == text


# ---- a refiner that answers with its own input twice (doubled transcript) ---

def test_word_drift_alone_does_not_see_a_doubled_reply():
    """Why word_drift alone is not enough: it is a presence check per token,
    so X and X+X have exactly the same token set and it reports nothing, at any length. The
    strict guard (refine.strict_word_guard, on by default) counts words and
    does see it; collapse_input_echo still runs first, so a doubled reply is collapsed, not
    rejected (the two tests below)."""
    from sayso.refine.ollama_refiner import length_ok, word_drift_detected
    short, long_ = "I agree", "I think there is some problem and it is fine"
    assert word_drift_detected("clean", short, f"{short}. {short}.", strict=False) is False
    assert word_drift_detected("clean", long_, f"{long_}. {long_}.", strict=False) is False
    assert word_drift_detected("clean", short, f"{short}. {short}.") is True
    assert word_drift_detected("clean", long_, f"{long_}. {long_}.") is True
    # length_ok only rescues an input of 15+ characters; its allowance floor lets the short one by.
    assert length_ok("clean", short, f"{short}. {short}.") is True
    assert length_ok("clean", long_, f"{long_}. {long_}.") is False


def test_a_refiner_that_doubles_a_long_input_is_collapsed_to_one_copy():
    text = "um The courier is running late we can wait"
    once = "The courier is running late. We can wait."
    r = make(FakeClient(reply=f"{once} {once}")).refine(text, "clean")
    assert r.used_fallback is False
    assert r.text == once
    assert r.reason == "repetition_loop" and r.loop_trimmed is True


def test_a_refiner_that_doubles_a_short_input_is_collapsed_too():
    """Two words per copy is under the self-contained floor, and the length guardrail lets it
    through (17 chars against a 15 char allowance floor): only the input comparison sees it."""
    r = make(FakeClient(reply="I agree. I agree.")).refine("I agree", "clean")
    assert r.used_fallback is False
    assert r.text == "I agree."
    assert r.reason == "repetition_loop" and r.loop_trimmed is True


def test_a_refiner_that_doubles_a_devanagari_input_is_collapsed():
    r = make(FakeClient(reply="ठीक है। ठीक है।")).refine("ठीक है", "clean")
    assert r.used_fallback is False
    assert r.text == "ठीक है।"
    assert r.loop_trimmed is True


def test_a_refiner_that_triples_a_short_input_is_collapsed():
    r = make(FakeClient(reply="I agree. I agree. I agree.")).refine("I agree", "clean")
    assert r.text == "I agree." and r.loop_trimmed is True


def test_a_faithful_echo_of_a_stutter_is_not_treated_as_doubling():
    """Input "haan haan" back as "haan haan" is one copy of the input, not two."""
    r = make(FakeClient(reply="haan haan")).refine("haan haan", "clean")
    assert r.text == "haan haan"
    assert r.reason == "" and r.loop_trimmed is False


def test_a_doubled_input_that_the_speaker_really_said_twice_is_not_inflated_or_collapsed():
    """The input itself was "haan haan haan haan"; a faithful reply is the same four words."""
    r = make(FakeClient(reply="haan haan haan haan")).refine("haan haan haan haan", "clean")
    assert r.text == "haan haan haan haan"
    assert r.loop_trimmed is False


def test_a_doubled_reply_that_also_changes_a_word_still_falls_back_on_the_real_failure():
    text = "The courier is running late we can wait"
    reply = "The courier is running late. We can hold. The courier is running late. We can hold."
    r = make(FakeClient(reply=reply)).refine(text, "clean")
    assert r.used_fallback is True and r.reason == "word_drift"


# ---- the refiner may never ADD a doubling, and never deletes a real one ----------

def test_a_reply_that_keeps_the_speakers_own_repeat_is_untouched():
    """The input is already "oh my god" twice, as said. A faithful reply keeps it."""
    r = make(FakeClient(reply="Oh my god, oh my god")).refine("Oh my god, oh my god", "clean")
    assert r.used_fallback is False and r.text == "Oh my god, oh my god"
    assert r.reason == "" and r.loop_trimmed is False


def test_a_reply_that_keeps_a_repeated_chant_is_untouched():
    chant = "जय श्री राम जय श्री राम"
    r = make(FakeClient(reply=chant)).refine(chant, "clean")
    assert r.text == chant and r.loop_trimmed is False


@pytest.mark.parametrize("said", ["no no no", "haan haan haan", "nahi nahi nahi",
                                  "thank you thank you thank you"])
def test_an_echoed_short_repeat_stays_as_the_input(said):
    r = make(FakeClient(reply=said)).refine(said, "clean")
    assert r.used_fallback is False and r.text == said
    assert r.reason == "" and r.loop_trimmed is False


def test_the_echo_check_runs_before_the_loop_trim_so_a_tripled_stutter_is_one_copy_of_the_input():
    r = make(FakeClient(reply="haan haan haan haan haan haan")).refine("haan haan haan", "clean")
    assert r.text == "haan haan haan"
    assert r.loop_trimmed is True


def test_a_reply_doubling_of_a_non_repeating_input_with_an_attached_joiner_is_collapsed():
    text = "um send the file today"
    r = make(FakeClient(reply="Send the file today, send the file today.")).refine(text, "clean")
    assert r.text == "Send the file today."


def test_clean_mode_falls_back_when_the_reply_drops_a_repeated_word():
    """Presence-only word_drift would accept this reply; the default strict guard does not."""
    raw = "send the file and check the file today"
    r = make(FakeClient(reply="Send the file and check today.")).refine(raw, "clean")
    assert r.used_fallback is True
    assert r.reason == "word_drift"
    assert r.text == raw


def test_clean_mode_still_accepts_punctuation_fillers_and_stutter_collapse():
    r = make(FakeClient(reply="We ship on Monday.")).refine("okay so uh we ship on on Monday", "clean")
    assert r.used_fallback is False
    assert r.text == "We ship on Monday."


def test_strict_word_guard_off_restores_the_presence_only_check():
    raw = "send the file and check the file today"
    r = make(FakeClient(reply="Send the file and check today."), strict_word_guard=False).refine(raw, "clean")
    assert r.used_fallback is False
    assert r.text == "Send the file and check today."


@pytest.mark.parametrize("mode", ["formal", "hindi", "english"])
def test_strict_word_guard_does_not_apply_outside_clean_mode(mode):
    raw = "send the file and check the file today"
    r = make(FakeClient(reply="Send the file and check today.")).refine(raw, mode)
    assert r.reason != "word_drift"
