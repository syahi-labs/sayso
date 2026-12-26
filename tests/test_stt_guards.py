"""The text guards for whisper's doubling and short-English-as-Devanagari failures
(stt/guards.py). Pure functions: no model, no audio.

The doubled examples are made up but have the shape of a real failure: one
segment holding the sentence twice, at high confidence."""
import zlib

import numpy as np
import pytest

from sayso.stt.guards import (
    DICTATED_PHRASES,
    SILENCE_PHRASES,
    all_devanagari,
    collapse_repeat,
    compression_ratio,
    drop_edge_stock_phrases,
    drop_foreign_script,
    has_latin,
    has_voice,
    inside_prompt,
    is_mostly_silent,
    is_silence_hallucination,
    is_stock_phrase,
    keeps_dictated_phrase,
    latin_only_prompt,
    looks_like_short_utterance,
    model_doubts,
    retry_echoes_prompt,
)
from sayso.textstats import trim_repetition_loops

# ---- collapse_repeat: what it must catch ------------------------------------------------------

DOUBLED_SAMPLES = [
    ("Sure, let's begin the walkthrough now. Sure, let's begin the walkthrough now.",
     "Sure, let's begin the walkthrough now."),
    ("It's like a soft ping sound. It's like a soft ping sound.",
     "It's like a soft ping sound."),
    ("Okay, I have repotted the plant now. Okay, I have repotted the plant now.",
     "Okay, I have repotted the plant now."),
    ("We are packing now. We are packing now.",
     "We are packing now."),
    ("This looks fine. We painted a small shed today. This looks fine. We painted a small shed today.",
     "This looks fine. We painted a small shed today."),
]


@pytest.mark.parametrize("doubled, single", DOUBLED_SAMPLES)
def test_the_five_doubled_outputs_collapse_to_one_copy(doubled, single):
    assert collapse_repeat(doubled) == (single, True)


def test_a_three_word_whole_text_repeat_is_collapsed():
    # "Merged it now." twice: 3 words a copy, and the copies are the whole text.
    assert collapse_repeat("Merged it now. Merged it now.") == ("Merged it now.", True)


def test_a_run_of_doubled_sentences_is_collapsed_including_a_three_word_one():
    """A A B B C C, every word inside a repeated block: the long-clip doublings look like this.
    The last block has 3 words and is collapsed with the rest because nothing is left over."""
    text = ("We will not wait for the early train today. We will not wait for the early "
            "train today. Let's wait for the evening train instead. Let's wait for the evening "
            "train instead. Don't skip lunch. Don't skip lunch.")
    assert collapse_repeat(text) == (
        "We will not wait for the early train today. Let's wait for the evening train "
        "instead. Don't skip lunch.", True)


def test_a_third_copy_goes_too():
    assert collapse_repeat("Can you hold anything for me? " * 3) == ("Can you hold anything for me?", True)


def test_a_doubled_hinglish_sentence_collapses():
    text = "मैं आज meeting में हूँ। मैं आज meeting में हूँ।"
    assert collapse_repeat(text) == ("मैं आज meeting में हूँ।", True)


def test_a_doubled_devanagari_sentence_collapses_and_keeps_its_vowel_signs():
    assert collapse_repeat("देवघर किधर है? देवघर किधर है?") == ("देवघर किधर है?", True)


def test_a_doubled_mixed_script_tail_collapses():
    text = "Yeah, that's fine. I would also pick B, कि ग्लास ट्रे सेट. " * 2
    assert collapse_repeat(text.strip()) == (
        "Yeah, that's fine. I would also pick B, कि ग्लास ट्रे सेट.", True)


# ---- collapse_repeat: case, danda and punctuation ---------------------------------------------

def test_case_and_punctuation_do_not_hide_a_doubling():
    text = "Right, what next for today? Right, What next for Today?"
    assert collapse_repeat(text) == ("Right, what next for today?", True)


def test_a_danda_attached_or_standalone_does_not_hide_a_doubling():
    assert collapse_repeat("आज मौसम बहुत अच्छा है। आज मौसम बहुत अच्छा है।") == (
        "आज मौसम बहुत अच्छा है।", True)
    # A danda as its own token belongs to the word before it.
    assert collapse_repeat("आज मौसम बहुत अच्छा है । आज मौसम बहुत अच्छा है ।") == (
        "आज मौसम बहुत अच्छा है ।", True)


def test_the_first_copy_keeps_its_own_spelling_and_punctuation():
    out, changed = collapse_repeat("Remind me about the things we bought. remind me about the things we bought")
    assert changed and out == "Remind me about the things we bought."


# ---- collapse_repeat: the closing mark when the last block ends the text ----------------------

def test_the_last_copys_closing_mark_is_carried_when_the_first_has_a_different_one():
    assert collapse_repeat("We are packing now We are packing now.") == ("We are packing now.", True)
    assert collapse_repeat("Never give up, never give up, never give up.") == ("Never give up.", True)
    assert collapse_repeat("हाँ हाँ ठीक है, हाँ हाँ ठीक है।") == ("हाँ हाँ ठीक है।", True)


def test_the_first_copys_mark_stays_when_the_last_copy_has_none():
    assert collapse_repeat("Let's do it tonight. Let's do it tonight") == ("Let's do it tonight.", True)


def test_a_mark_is_not_carried_into_a_block_that_does_not_end_the_text():
    text = ("Go to the store, go to the store. Then come home, then come home.")
    out, changed = collapse_repeat(text)
    assert changed and out == "Go to the store, Then come home."


# ---- collapse_repeat: what it must leave alone ------------------------------------------------

def test_the_three_word_near_miss_that_a_looser_rule_cut_is_left_alone():
    """"is it parked" sits twice in a row here, inside a longer sentence. A 3-word rule
    that ignored the surrounding text cut a real sentence; the 4-word floor does not."""
    text = "अब where is it parked? Is it parked on Linux और विंडोज़?"
    assert collapse_repeat(text) == (text, False)


@pytest.mark.parametrize("text", [
    "no no no",
    "no no no no",
    "haan haan",
    "haan haan haan haan",
    "bye bye bye bye",
    "very very very good",
    "नहीं नहीं नहीं",
    "no no no, I said no no no",
])
def test_short_legitimate_repeats_are_not_touched(text):
    assert collapse_repeat(text) == (text, False)


def test_a_deliberate_whole_utterance_repeat_of_three_words_is_collapsed_known_limit():
    """The rule, stated as a limit rather than hidden. On the page a deliberate
    whole-utterance repeat ("Go team go! Go team go!") and a decoder doubling are identical, and
    3 words a copy is the floor that catches "Let's do it tonight. Let's do it tonight." With
    0 of 544 normal outputs changed, the trade was taken; the collapse's own tests list the cases it
    costs (a chant, "Are you sure? Are you sure?") and gates its own collapse on words per second."""
    assert collapse_repeat("Go team go! Go team go!") == ("Go team go!", True)


@pytest.mark.parametrize("text", [
    "Thank you so much, thank you so much for coming.",
    "I really want this, I really want this, please.",
    "so I think we should go to the store I think we should go to the store and buy milk",
    "We are packing now. We are packing now. Thanks.",        # one stray word outside the copies
    "Okay. We are packing now. We are packing now.",
])
def test_a_repeat_inside_a_longer_sentence_is_left_alone(text):
    """The narrowed rule: every word must sit inside a repeated block. A doubling covers the
    whole clip (all 28 measured ones have nothing left over); these do not, and the first two are
    ordinary emphasis. The cost is a doubling with a stray word beside it, which is left as
    written."""
    assert collapse_repeat(text) == (text, False)


def test_a_two_word_repeat_inside_a_sentence_is_not_a_doubling():
    text = "tell me tell me what happened at the office today"
    assert collapse_repeat(text) == (text, False)


def test_a_one_word_run_is_left_to_the_loop_trimmer_even_when_long_enough_to_tile():
    # Six of the same word tile into two 3-word blocks; that is a run, not a doubled sentence.
    text = "no no no no no no"
    assert collapse_repeat(text) == (text, False)


def test_a_short_phrase_loop_is_left_whole_for_trim_repetition_loops():
    """The collapse must not take the first few copies of a loop and leave a residue the trimmer
    no longer recognises: 5 copies of a 2-word phrase stay 5 copies here, then the trim owns it."""
    loop = "Come on, Come on, Come on, Come on, Come on,"
    assert collapse_repeat(loop) == (loop, False)
    trimmed, notes = trim_repetition_loops(loop)
    assert notes and trimmed.strip(", ") == "Come on"


def test_a_long_token_run_inside_a_sentence_is_not_a_doubling():
    text = "okay so " + "विशेष " * 8 + "that is all"
    assert collapse_repeat(text) == (text, False)


@pytest.mark.parametrize("text", [
    "1 2 3 4 1 2 3 4",
    "one two three four one two three four",
    "एक दो तीन चार एक दो तीन चार",
    "9 8 7 6 5 9 8 7 6 5",
    "twenty five thirty twenty five thirty",
    "नब्बे नब्बे सत्रह नब्बे नब्बे सत्रह",
    "फोर फोर एट टू फोर फोर एट टू",
])
def test_a_number_reading_said_twice_is_not_a_doubling(text):
    assert collapse_repeat(text) == (text, False)


def test_a_block_with_a_real_word_among_numbers_is_not_exempt():
    text = "call me on 12345 67890 call me on 12345 67890"
    assert collapse_repeat(text) == ("call me on 12345 67890", True)


def test_near_duplicates_that_differ_in_a_word_are_left_alone():
    text = "We are packing the new box now. We are packing the old box now."
    assert collapse_repeat(text) == (text, False)


def test_a_long_text_with_no_repeat_is_returned_quickly():
    text = " ".join(f"word{i}" for i in range(3000))
    assert collapse_repeat(text) == (text, False)


def test_ordinary_text_is_returned_unchanged_down_to_the_byte():
    text = "  two  spaces\tand a tab, plus a trailing space "
    out, changed = collapse_repeat(text)
    assert out == text and changed is False


def test_empty_and_one_word_texts():
    assert collapse_repeat("") == ("", False)
    assert collapse_repeat("Hello") == ("Hello", False)


def test_collapse_is_idempotent():
    for doubled, _ in DOUBLED_SAMPLES:
        once, _ = collapse_repeat(doubled)
        assert collapse_repeat(once) == (once, False)


# ---- all_devanagari ---------------------------------------------------------------------------

@pytest.mark.parametrize("text", [
    "शेले मोज़ दो पियार।",
    "आपको इस सच द्वारा",
    "शले मोज्ड पियर",
])
def test_all_devanagari_true_for_wrong_script_output(text):
    assert all_devanagari(text)


@pytest.mark.parametrize("text", [
    "",
    "Shall I merge the PR?",
    "या much better.",          # mixed script: left alone on purpose
    "मैं आज meeting में हूँ",
    "।",                         # a danda alone is not Devanagari text
    "१२३ ।",                     # Devanagari digits and a danda are not letters
    "...",
])
def test_all_devanagari_false_otherwise(text):
    assert not all_devanagari(text)


def test_has_latin():
    assert has_latin("Mojde.") and has_latin("café") and has_latin("Øre")
    assert not has_latin("मोज़") and not has_latin("123 ।")
    assert not has_latin("3 \u00d7 4 \u00f7 2")  # the multiplication and division signs


# ---- latin_only_prompt and inside_prompt ------------------------------------------------------

PROMPT = "हाँ, तो आज का plan यह है: पहले meeting, फिर client call. Let's get started. Okay, done. ठीक है।"


def test_latin_only_prompt_drops_every_word_that_has_devanagari_and_keeps_the_rest_in_order():
    assert latin_only_prompt(PROMPT) == "plan meeting, client call. Let's get started. Okay, done."


def test_latin_only_prompt_of_an_all_devanagari_prompt_is_empty():
    assert latin_only_prompt("हाँ, तो आज ठीक है।") == ""


def test_latin_only_prompt_drops_a_word_with_devanagari_attached_to_punctuation_or_latin():
    assert latin_only_prompt("PR। merge") == "merge"


def test_inside_prompt_is_true_for_a_piece_of_it_ignoring_case_and_punctuation():
    assert inside_prompt("Let's get started.", PROMPT)
    assert inside_prompt("lets get started", "Let's get started.")      # apostrophe is punctuation
    assert inside_prompt("okay done", PROMPT)


def test_inside_prompt_needs_whole_words_and_a_contiguous_run():
    assert not inside_prompt("get start", PROMPT)            # "start" is not a word of the prompt
    assert not inside_prompt("Let's get done", PROMPT)       # words are not adjacent in the prompt
    assert not inside_prompt("Shall I merge the PR?", PROMPT)


def test_inside_prompt_false_for_empty_text_or_prompt():
    assert not inside_prompt("", PROMPT)
    assert not inside_prompt("hello", "")
    assert not inside_prompt("...", PROMPT)


# ---- retry_echoes_prompt ----------------------------------------------------------------------

VOCAB_PROMPT = PROMPT + " Syahi, zenith, Approve, Merged, Okay."


@pytest.mark.parametrize("text", ["Approve.", "Okay.", "Done.", "Syahi.", "Merged.", "Merged it."])
def test_a_one_or_two_word_piece_of_the_vocabulary_is_an_answer_not_an_echo(text):
    assert not retry_echoes_prompt(text, latin_only_prompt(VOCAB_PROMPT), VOCAB_PROMPT)


def test_a_default_prompt_sentence_is_an_echo_even_when_it_is_short():
    assert retry_echoes_prompt("Let's get started.", latin_only_prompt(VOCAB_PROMPT), VOCAB_PROMPT)
    assert retry_echoes_prompt("Okay, done.", latin_only_prompt(VOCAB_PROMPT), VOCAB_PROMPT)
    assert retry_echoes_prompt("okay done", latin_only_prompt(VOCAB_PROMPT), VOCAB_PROMPT)


def test_three_or_more_words_of_any_prompt_is_an_echo():
    assert retry_echoes_prompt("client call. Let's get", latin_only_prompt(VOCAB_PROMPT))
    # Only in the full prompt, with its Devanagari: the second prompt catches it.
    assert retry_echoes_prompt("plan यह है", latin_only_prompt(VOCAB_PROMPT), VOCAB_PROMPT)
    assert not retry_echoes_prompt("plan यह है", latin_only_prompt(VOCAB_PROMPT))


def test_new_words_are_not_an_echo():
    assert not retry_echoes_prompt("Shall I merge the PR?", latin_only_prompt(VOCAB_PROMPT), VOCAB_PROMPT)
    assert not retry_echoes_prompt("", VOCAB_PROMPT)


# ---- silence stock phrases ---------------------------------------------------------------------

SR = 16000


def click_then_silence(seconds=19.0):
    """A 60 ms click at the start and nothing else. A simplified stand-in: the real subtitle-outro
    clip had 0.18 s voiced in 19.0 s and counts as voice under `has_voice` (see
    `outro_incident` and the transcriber-level incident tests)."""
    audio = np.zeros(int(seconds * SR), dtype=np.float32)
    audio[:960] = 0.5
    return audio


def clear_short_speech(seconds=1.5, voiced=0.9):
    """Stand-in for a short clip that is mostly speech: a tone filling `voiced` seconds."""
    audio = np.zeros(int(seconds * SR), dtype=np.float32)
    t = np.arange(int(voiced * SR), dtype=np.float32) / SR
    audio[: len(t)] = 0.3 * np.sin(2 * np.pi * 220 * t)
    return audio


@pytest.mark.parametrize("text", [
    "Thank you for watching.", "thank you for watching", "  THANKS for watching!  ",
    "Thank you.", "Thank you so much for watching.", "Please subscribe.", "Like and subscribe!",
    "Bye.", "you", "Thank you. Thank you.", "धन्यवाद।", "शुक्रिया",
])
def test_stock_phrases_are_recognised_after_normalising(text):
    assert is_stock_phrase(text)


@pytest.mark.parametrize("text", [
    "", "   ", "Thank you for the update on the build.", "Thank you, I will check the logs.",
    "Please subscribe me to the list", "you know what", "Thank you x4", "धन्यवाद मैं कल आऊँगा",
    "thank you thank you thank you thank you thank you",
])
def test_anything_beyond_a_bare_stock_phrase_is_not(text):
    assert not is_stock_phrase(text)


def test_click_then_silence_is_mostly_silent():
    assert is_mostly_silent(click_then_silence())
    assert is_mostly_silent(np.zeros(0, dtype=np.float32))


def test_clear_speech_is_not_mostly_silent():
    assert not is_mostly_silent(clear_short_speech())
    # Even a long clip: a tenth of 60 s is 6 s of speech, over the one second cap.
    long_clip = np.zeros(60 * SR, dtype=np.float32)
    long_clip[: 6 * SR] = 0.3
    assert not is_mostly_silent(long_clip)


def test_whispers_own_no_speech_prob_counts_as_a_second_signal():
    assert is_mostly_silent(clear_short_speech(), no_speech_prob=0.8)
    assert not is_mostly_silent(clear_short_speech(), no_speech_prob=0.2)


def test_stock_phrase_on_silence_is_a_hallucination_but_not_on_speech():
    assert is_silence_hallucination("Thank you for watching.", click_then_silence())
    assert not is_silence_hallucination("Thank you.", clear_short_speech())
    # A silent clip with a real sentence is not this guard's business.
    assert not is_silence_hallucination("Ship it tomorrow morning.", click_then_silence())


# ---- stock phrases at the edge of real speech ---------------------------------------------------

def speech_then_silence(speech_s=2.0, silence_s=3.0):
    audio = np.zeros(int((speech_s + silence_s) * SR), dtype=np.float32)
    t = np.arange(int(speech_s * SR), dtype=np.float32) / SR
    audio[: len(t)] = 0.3 * np.sin(2 * np.pi * 220 * t)
    return audio


def tseg(text, start, end, no_speech_prob=0.1):
    from types import SimpleNamespace
    return SimpleNamespace(text=text, start=start, end=end, no_speech_prob=no_speech_prob)


def test_trailing_outro_over_silence_is_dropped():
    segs = [tseg(" Pack the boxes for Friday.", 0.0, 2.0), tseg(" Thanks for watching!", 2.2, 4.8)]
    kept, dropped = drop_edge_stock_phrases(segs, speech_then_silence())
    assert [s.text for s in kept] == [" Pack the boxes for Friday."] and dropped == 1


def test_leading_and_repeated_trailing_outros_are_dropped():
    audio = np.zeros(8 * SR, dtype=np.float32)
    audio[2 * SR:4 * SR] = 0.3
    segs = [tseg(" Thank you.", 0.0, 1.8), tseg(" Send the report.", 2.0, 4.0),
            tseg(" Thank you.", 4.5, 6.0), tseg(" Thank you.", 6.2, 7.9)]
    kept, dropped = drop_edge_stock_phrases(segs, audio)
    assert [s.text for s in kept] == [" Send the report."] and dropped == 3


def test_a_spoken_thank_you_at_the_end_stays():
    audio = speech_then_silence(speech_s=5.0, silence_s=1.0)
    segs = [tseg(" Send the report.", 0.0, 3.5), tseg(" Thank you.", 3.6, 4.6)]
    kept, dropped = drop_edge_stock_phrases(segs, audio)
    assert dropped == 0 and kept is segs


def test_an_outro_in_the_middle_or_alone_is_not_this_guards_business():
    audio = np.zeros(6 * SR, dtype=np.float32)
    segs = [tseg(" Thank you.", 0.0, 2.0)]
    assert drop_edge_stock_phrases(segs, audio) == (segs, 0)
    mid = [tseg(" Call him.", 0.0, 1.0), tseg(" Thank you.", 1.5, 3.0), tseg(" Then go.", 3.2, 4.0)]
    assert drop_edge_stock_phrases(mid, speech_then_silence(1.0, 5.0))[1] == 0


def _edge_audio(real_voice_s=0.6, pause_s=8.0):
    """3 s of dictation, then a 0.6 s closing word at 3.2 s, then a long pause."""
    out = np.zeros(int((6.0 + real_voice_s + pause_s) * SR), dtype=np.float32)
    out[: 3 * SR] = 0.3                                   # the dictation
    a = int(3.2 * SR)
    out[a:a + int(real_voice_s * SR)] = 0.3               # the closing "Thank you."
    return out


def test_a_closing_thank_you_stretched_over_a_long_pause_is_dropped():
    """An 8.6 s segment is not one short utterance (over 3 s), so the rescue does not apply and
    the segment goes, as it did before the voice rescue. The conservative side, on purpose."""
    from types import SimpleNamespace
    audio = _edge_audio()
    segs = [tseg(" Send the report.", 0.0, 3.0),
            SimpleNamespace(text=" Thank you.", start=3.2, end=11.8, avg_logprob=-0.2,
                            no_speech_prob=0.01)]
    kept, dropped = drop_edge_stock_phrases(segs, audio)
    assert dropped == 1 and [s.text for s in kept] == [" Send the report."]


def _short_edge():
    """3 s of dictation, then a quiet 0.15 s closing word at 3.2 s, in a 2 s segment (7.5%)."""
    return _edge_audio(real_voice_s=0.15, pause_s=0.0)


def test_a_short_quiet_closing_thank_you_is_kept():
    from types import SimpleNamespace
    segs = [tseg(" Send the report.", 0.0, 3.0),
            SimpleNamespace(text=" Thank you.", start=3.2, end=5.2, avg_logprob=-0.2,
                            no_speech_prob=0.01)]
    kept, dropped = drop_edge_stock_phrases(segs, _short_edge())
    assert dropped == 0 and kept is segs


def test_a_hallucinated_outro_over_silence_is_dropped_even_when_confident():
    from types import SimpleNamespace
    audio = _edge_audio()
    segs = [tseg(" Send the report.", 0.0, 3.0),
            SimpleNamespace(text=" Thanks for watching!", start=4.0, end=11.8, avg_logprob=-0.2,
                            no_speech_prob=0.01)]
    kept, dropped = drop_edge_stock_phrases(segs, audio)
    assert dropped == 1 and [s.text for s in kept] == [" Send the report."]


@pytest.mark.parametrize("logprob, nsp, dropped", [
    (-0.2, 0.01, 0), (-1.1, 0.01, 0), (-1.2, 0.01, 1), (-0.2, 0.6, 1), (-0.2, 0.59, 0),
    (None, 0.01, 1)])
def test_the_edge_rule_is_the_same_doubt_as_the_whole_clip_rule(logprob, nsp, dropped):
    from types import SimpleNamespace
    segs = [tseg(" Send the report.", 0.0, 3.0),
            SimpleNamespace(text=" Thank you.", start=3.2, end=5.2, avg_logprob=logprob,
                            no_speech_prob=nsp)]
    assert drop_edge_stock_phrases(segs, _short_edge())[1] == dropped


def test_a_click_under_an_edge_outro_does_not_keep_it():
    from types import SimpleNamespace
    audio = np.zeros(12 * SR, dtype=np.float32)
    audio[: 3 * SR] = 0.3
    audio[int(5.0 * SR) - 10:int(5.0 * SR) + 150] = 0.5
    segs = [tseg(" Send the report.", 0.0, 3.0),
            SimpleNamespace(text=" Thanks for watching!", start=3.2, end=11.8, avg_logprob=-0.2,
                            no_speech_prob=0.01)]
    assert drop_edge_stock_phrases(segs, audio)[1] == 1


# ---- model_doubts and has_voice -----------------------------------------------------------------

def _frames(seconds, voiced_frames, level=0.3):
    """A quiet clip with `voiced_frames` consecutive 30 ms frames at `level`, from frame 17."""
    out = np.random.default_rng(1).normal(0, 0.001, int(seconds * SR)).astype(np.float32)
    frame = int(0.03 * SR)
    out[17 * frame:(17 + voiced_frames) * frame] = level
    return out


def test_a_short_quiet_thank_you_is_mostly_silent_by_energy_but_has_voice():
    """1.52 s, 0.12 s voiced: the energy test alone calls it silent, so the guard needs doubt."""
    audio = _frames(1.52, 4)
    assert is_silence_hallucination("Thank you.", audio, 3.8e-09)
    assert has_voice(audio)
    assert not model_doubts(audio, -0.626, 3.8e-09)


@pytest.mark.parametrize("logprob, nsp, doubts", [
    (-0.626, 3.8e-09, False), (-1.1, 0.0, False), (-1.1001, 0.0, True), (-0.626, 0.6, True),
    (-0.626, 0.5999, False), (None, 0.0, True), (-0.626, None, False)])
def test_model_doubts_limits(logprob, nsp, doubts):
    assert model_doubts(_frames(1.52, 4), logprob, nsp) is doubts


@pytest.mark.parametrize("voiced_frames, voice", [(0, False), (1, False), (2, False), (3, True)])
def test_has_voice_needs_three_frames_in_150_ms(voiced_frames, voice):
    audio = _frames(1.5, voiced_frames)
    assert has_voice(audio) is voice
    assert model_doubts(audio, -0.1, 0.0) is (not voice)


def test_has_voice_is_false_on_a_clip_shorter_than_three_frames():
    assert not has_voice(np.full(int(0.08 * SR), 0.3, dtype=np.float32))
    assert not has_voice(np.zeros(0, dtype=np.float32))


# ---- outros at the edge, over the tail of the last word ------------------------------------------

def test_an_outro_that_starts_inside_the_last_words_tail_is_still_dropped():
    """Speech runs to 3.0 s and the outro's segment starts at 2.9 s, so the last word's tail
    spills 0.1 s into it: the segment has voice and the model is sure of it. An outro is never
    rescued, so it still goes."""
    from types import SimpleNamespace
    audio = np.zeros(12 * SR, dtype=np.float32)
    audio[: 3 * SR] = 0.3
    for text in (" Thanks for watching!", " Thank you for watching.", " Please subscribe."):
        segs = [tseg(" Send the report.", 0.0, 2.9),
                SimpleNamespace(text=text, start=2.9, end=11.8, avg_logprob=-0.2,
                                no_speech_prob=0.01)]
        assert has_voice(audio[int(2.9 * SR):int(11.8 * SR)])
        kept, dropped = drop_edge_stock_phrases(segs, audio)
        assert dropped == 1 and [s.text for s in kept] == [" Send the report."], text


def test_a_short_outro_segment_over_a_word_tail_is_still_dropped():
    """The same 0.1 s spill into a 2 s outro segment is 6% voiced and short, but an outro is not
    a phrase a person dictates on its own, so it is never rescued."""
    from types import SimpleNamespace
    audio = np.zeros(12 * SR, dtype=np.float32)
    audio[: 3 * SR] = 0.3
    segs = [tseg(" Send the report.", 0.0, 2.9),
            SimpleNamespace(text=" Thanks for watching!", start=2.9, end=4.9, avg_logprob=-0.2,
                            no_speech_prob=0.01)]
    assert drop_edge_stock_phrases(segs, audio)[1] == 1


def test_a_dictated_closing_word_over_only_the_tail_of_speech_is_dropped():
    """Same 0.1 s spill under a "Thank you." segment that is otherwise 8.8 s of silence: 1.1%
    voiced and longer than 3 s, so it does not look like a short utterance."""
    from types import SimpleNamespace
    audio = np.zeros(12 * SR, dtype=np.float32)
    audio[: 3 * SR] = 0.3
    segs = [tseg(" Send the report.", 0.0, 2.9),
            SimpleNamespace(text=" Thank you.", start=2.9, end=11.8, avg_logprob=-0.2,
                            no_speech_prob=0.01)]
    assert drop_edge_stock_phrases(segs, audio)[1] == 1


def test_known_gap_a_short_thank_you_segment_over_a_word_tail_is_kept():
    """KNOWN GAP (guards.py, RESCUE_MAX_S comment): speech runs to 3.0 s and a confident
    " Thank you." segment covers 2.9 to 4.9 s, so the 0.1 s tail of the last word gives it
    voice and 6% voiced in 2 s. It is kept as a short utterance. If this starts failing, the gap
    was closed: update that comment and docs/developers.md, and delete this test."""
    from types import SimpleNamespace
    audio = np.zeros(12 * SR, dtype=np.float32)
    audio[: 3 * SR] = 0.3
    segs = [tseg(" Send the report.", 0.0, 2.9),
            SimpleNamespace(text=" Thank you.", start=2.9, end=4.9, avg_logprob=-0.3,
                            no_speech_prob=0.2)]
    kept, dropped = drop_edge_stock_phrases(segs, audio)
    assert dropped == 0 and kept is segs


def test_segments_without_timing_are_never_dropped():
    from types import SimpleNamespace
    segs = [SimpleNamespace(text=" Call him."), SimpleNamespace(text=" Thank you.")]
    assert drop_edge_stock_phrases(segs, np.zeros(SR, dtype=np.float32)) == (segs, 0)


# ---- third-script words -------------------------------------------------------------------------

@pytest.mark.parametrize("text, want, n", [
    ("date of joining, salary, какой", "date of joining, salary", 1),
    ("date of joining, salary, какой?", "date of joining, salary?", 1),
    ("मुझे call करो 东京 please", "मुझे call करो please", 1),
    ("привет мир", "", 2),
    ("café naïve résumé, कल मिलते हैं।", "café naïve résumé, कल मिलते हैं।", 0),
    ("PIN 4 4 2 1, ठीक है।", "PIN 4 4 2 1, ठीक है।", 0),
])
def test_drop_foreign_script(text, want, n):
    out, dropped = drop_foreign_script(text)
    assert (out, dropped) == (want, n)
    if not n:
        assert out is text


# ---- comma-list loops ----------------------------------------------------------------------------

@pytest.mark.parametrize("text, want", [
    ("send it by email, email, email, email", "send it by email"),
    ("share the invoice, invoice, invoice, invoice, then call", "share the invoice, then call"),
    ("फ़ाइल, फ़ाइल, फ़ाइल, फ़ाइल।", "फ़ाइल।"),
])
def test_a_comma_list_of_one_word_collapses_from_four(text, want):
    out, notes = trim_repetition_loops(text)
    assert out == want and notes


@pytest.mark.parametrize("text", [
    "email, email, email",           # three copies: below the list threshold
    "no, no, no, no",                # short word: emphatic
    "haan, haan, haan, haan",        # emphatic Hinglish
    "jaldi, jaldi, jaldi, jaldi",
    "email email email email",       # no commas: only the generous bare-run rule applies
    "email, phone, email, phone",
])
def test_emphatic_or_short_lists_are_left_alone(text):
    assert trim_repetition_loops(text) == (text, [])


def quarter_second_in_ten():
    """A known shape: 10.3 s with about 0.24 s of voice (2.3% voiced)."""
    audio = np.zeros(int(10.3 * SR), dtype=np.float32)
    t = np.arange(int(0.24 * SR), dtype=np.float32) / SR
    audio[SR: SR + len(t)] = 0.3 * np.sin(2 * np.pi * 220 * t)
    return audio


@pytest.mark.parametrize("text", [
    "I DIDN'T catch THAT", "i didn\u2019t catch that", "I didn\u02bct catch that",
    "sorry i didnt catch that",
])
def test_didnt_catch_that_over_a_mostly_silent_clip_is_dropped(text):
    assert is_silence_hallucination(text, quarter_second_in_ten())


@pytest.mark.parametrize("text", [
    "sorry i didnt catch that, could you spell the street?", "i didnt catch that last part",
])
def test_a_sentence_that_goes_on_past_didnt_catch_that_is_kept(text):
    assert not is_silence_hallucination(text, quarter_second_in_ten())


def test_a_clearly_said_didnt_catch_that_still_pastes():
    assert not is_silence_hallucination("sorry i didnt catch that", clear_short_speech(2.0, 1.5))


def test_didnt_catch_that_never_drops_an_edge_segment():
    # whole-clip only: a real trailing line whose segment timing stretched over a pause stays
    audio = speech_then_silence(speech_s=4.2, silence_s=7.8)
    segs = [tseg(" Hey Meera, call me back.", 0.0, 3.3), tseg(" sorry i didnt catch that", 3.4, 12.0)]
    kept, dropped = drop_edge_stock_phrases(segs, audio)
    assert dropped == 0 and kept is segs
    assert not is_stock_phrase("sorry i didnt catch that")   # not in the edge rule's set


# ---- the rescue: dictated phrases on short utterances only ---------------------------------------

def outro_incident():
    """The real subtitle-outro shape: 19.0 s, 0.18 s voiced in six adjacent frames (0.9%)."""
    return _frames(19.0, 6)


def test_both_founding_shapes_count_as_voice_but_are_not_short_utterances():
    for audio in (outro_incident(), quarter_second_in_ten()):
        assert is_mostly_silent(audio) and has_voice(audio)
        assert not looks_like_short_utterance(audio)


def test_a_short_quiet_thank_you_looks_like_a_short_utterance():
    assert looks_like_short_utterance(_frames(1.52, 4))


@pytest.mark.parametrize("seconds, voiced_frames, short", [
    (1.52, 4, True), (3.0, 6, True), (3.0, 5, True), (3.0, 4, False), (3.03, 20, False),
    (5.0, 8, False), (5.0, 9, False), (5.0, 40, False), (1.44, 2, False), (0.0, 0, False)])
def test_short_utterance_is_at_most_3_s_and_at_least_5_percent_voiced(seconds, voiced_frames,
                                                                     short):
    """On 3.0 s: 6 frames is 6%, 5 frames exactly 5% (the boundary, kept), 4 frames 4%. On 5.0 s
    the 5% boundary falls between 8 frames (4.8%) and 9 (5.4%), and neither side is a short
    utterance: the clip is over the 3 s cap whatever its voiced share. 1.44 s with 2 frames
    (4.2%) is short but under 5%: an "either" rule would have kept it."""
    audio = _frames(seconds, voiced_frames)
    assert looks_like_short_utterance(audio) is short


def test_the_dictated_phrases_are_nfc_and_a_subset_of_the_silence_phrases():
    import unicodedata
    for phrase in DICTATED_PHRASES:
        assert unicodedata.normalize("NFC", phrase) == phrase
    assert DICTATED_PHRASES <= SILENCE_PHRASES
    assert DICTATED_PHRASES == {
        "thank you", "thanks", "bye", "धन्यवाद", "शुक्रिया"}


@pytest.mark.parametrize("text", [
    "Thank you.", "Thanks!", "Bye.", "धन्यवाद।", "शुक्रिया", "Thank you. Thank you."])
def test_dictated_phrases_are_kept_on_a_short_quiet_clip(text):
    assert keeps_dictated_phrase(text, _frames(1.52, 4), -0.626, 3.8e-09)


@pytest.mark.parametrize("text", [
    "शु\u200cक्रिया।",        # ZWNJ inside the word
    "शुक्रिया\u200d",         # ZWJ after it
    "धन्य\u200dवाद।",         # ZWJ inside
    "\u200cधन्यवाद",          # ZWNJ before it
])
def test_a_hindi_thanks_with_a_joiner_in_it_is_still_a_dictated_phrase(text):
    """Zero-width joiners are format characters, not letters or marks, so the key drops them."""
    assert text != text.replace("\u200c", "").replace("\u200d", "")
    assert keeps_dictated_phrase(text, _frames(1.52, 4), -0.626, 3.8e-09)


def test_the_phrase_key_normalises_both_spellings_of_a_nukta_letter():
    """U+0958 (क़ as one code point) and क plus the nukta sign U+093C are canonically equal. NFC
    keeps the two-code-point form (U+0958 is excluded from composition), so `_norm` must give
    both spellings that one key. A Latin letter with a combining accent is composed."""
    import unicodedata

    from sayso.stt.guards import _norm
    precomposed, decomposed = "\u0958", "\u0915\u093c"
    assert precomposed != decomposed
    assert _norm(precomposed) == _norm(decomposed) == unicodedata.normalize("NFC", decomposed)
    assert _norm("Cafe\u0301") == "caf\u00e9"


@pytest.mark.parametrize("text", [
    "Thank you for watching.", "Thanks for watching!", "Thank you so much for watching.",
    "Please subscribe.", "Subscribe.", "Like and subscribe!", "you",
    "Sorry, I didn't catch that.", "I didn't catch that."])
def test_outros_and_assistant_lines_are_never_rescued(text):
    assert not keeps_dictated_phrase(text, _frames(1.52, 4), -0.1, 1e-09)


@pytest.mark.parametrize("text", ["Thank you.", "धन्यवाद।"])
def test_a_dictated_phrase_on_a_founding_shape_is_not_rescued(text):
    assert not keeps_dictated_phrase(text, outro_incident(), -0.3, 0.2)
    assert not keeps_dictated_phrase(text, quarter_second_in_ten(), -0.4, 0.1)


def test_the_rescue_still_needs_the_model_to_be_sure():
    audio = _frames(1.52, 4)
    assert not keeps_dictated_phrase("Thank you.", audio, -1.5, 1e-09)
    assert not keeps_dictated_phrase("Thank you.", audio, -0.3, 0.6)
    assert not keeps_dictated_phrase("Thank you.", audio, None, 1e-09)
    assert not keeps_dictated_phrase("Thank you.", _frames(1.52, 2), -0.3, 1e-09)


def test_the_rescue_takes_the_callers_logprob_limit():
    audio = _frames(1.52, 4)
    assert keeps_dictated_phrase("Thank you.", audio, -1.05, 1e-09)
    assert not keeps_dictated_phrase("Thank you.", audio, -1.05, 1e-09, logprob_limit=-1.0)


NUMBERS_SAID_TWICE = [
    "twenty-five thirty-six forty-one",
    "two + two = four",        # a sign that stands alone is no word
    "one two nine- ।",
    "two+ three four",
    "twenty-five + thirty-six = sixty-one",
    "98-76 five twenty-five -",
    "पच्चीस, तीस, दो",
]


@pytest.mark.parametrize("line", NUMBERS_SAID_TWICE)
def test_a_text_of_only_numbers_said_twice_is_kept_whole(line):
    text = f"{line} {line}"
    assert collapse_repeat(text) == (text, False)


def test_a_hyphenated_word_that_is_no_number_is_still_collapsed():
    text = "a one-way street, a one-way street."
    assert collapse_repeat(text) == ("a one-way street.", True)


# ---- compression_ratio: how much a text repeats itself ------------------------------------------

HINDI_SENTENCE = "कल की मीटिंग में हमने तय किया कि अगले हफ्ते तक रिपोर्ट तैयार हो जाएगी।"
ENGLISH_SENTENCE = "In the meeting yesterday we agreed to have the report ready by next week."


def test_ascii_text_scores_as_whisper_scores_it():
    for text in (ENGLISH_SENTENCE, " ".join([ENGLISH_SENTENCE] * 5), "ok"):
        data = text.encode("utf-8")
        assert compression_ratio(text) == len(data) / len(zlib.compress(data))
    assert compression_ratio("") == 0.0


def test_hindi_and_english_share_one_scale():
    once = compression_ratio(HINDI_SENTENCE), compression_ratio(ENGLISH_SENTENCE)
    loop = tuple(compression_ratio(" ".join([t] * 6)) for t in (HINDI_SENTENCE, ENGLISH_SENTENCE))
    assert max(once) < 1.2 and min(loop) > 3.5
    assert loop[0] == pytest.approx(loop[1], rel=0.15)
    # Which letters they are makes no difference, only how they repeat.
    shifted = HINDI_SENTENCE.translate({c: c + 0x80 for c in range(0x0900, 0x0980)})
    assert compression_ratio(shifted) == compression_ratio(HINDI_SENTENCE)


def test_a_page_of_ordinary_hindi_keeps_its_letters_apart():
    # Few bytes for many letters would make different words look alike.
    text = " ".join(["आप चाहें तो मैं पूरा प्लान एक बार फिर से समझा देता हूँ, ताकि कोई भ्रम न रहे।",
                     "टीम के बाकी लोग भी इस काम में हाथ बँटाएँगे, लेकिन ज़िम्मेदारी मेरी ही रहेगी।",
                     "सबसे पहले हमें पुराने आँकड़े जाँचने होंगे, फिर नए आँकड़ों से उनका मिलान करना होगा।",
                     "अगर कहीं कोई गड़बड़ी दिखे तो तुरंत बता देना, क्योंकि समय बहुत कम बचा है।",
                     "मौसम आज सुबह से ही खराब था, इसलिए दफ़्तर पहुँचने में काफ़ी देर हो गई।"])
    assert compression_ratio(text) < 1.6


def test_a_text_of_very_many_different_letters_has_a_ratio():
    assert compression_ratio("".join(map(chr, range(0x4E00, 0x4E00 + 300)))) > 0
