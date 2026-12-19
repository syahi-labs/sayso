"""Pure logic only: get_chunks is tested against a monkeypatched get_speech_timestamps
rather than the real Silero VAD, because what needs covering is our own filtering, merging and
fallback rules, not the vendored model's accuracy at detecting speech. All audio here is
synthetic zeros; nothing here is, or comes from, a real dictation."""
import numpy as np
import pytest

from sayso.stt import chunking
from sayso.stt.chunking import (
    CHUNK_THRESHOLD_S,
    MAX_CHUNK_S,
    MAX_MERGE_GAP_S,
    Chunk,
    get_chunks,
    majority_language,
    should_chunk,
)

SR = 16000


def _patch_timestamps(monkeypatch, timestamps):
    """`get_chunks` does `from faster_whisper.vad import ... get_speech_timestamps` inside
    its own body, so patching the attribute on the real module is what a call-time import
    picks up; there is no need to fake the whole faster_whisper package for this. Returns the
    list `calls` is appended to, one (audio, vad_options, sampling_rate) tuple per call, so a
    test can inspect exactly what options get_chunks asked the VAD for."""
    calls = []

    def fake(audio, vad_options, sampling_rate=16000):
        calls.append((audio, vad_options, sampling_rate))
        return timestamps

    monkeypatch.setattr("faster_whisper.vad.get_speech_timestamps", fake)
    return calls


class TestShouldChunk:
    def test_true_for_a_long_forced_hindi_clip_on_cuda(self):
        assert should_chunk(CHUNK_THRESHOLD_S, True, "hi", "cuda") is True

    def test_true_for_a_long_auto_clip_on_cuda(self):
        assert should_chunk(CHUNK_THRESHOLD_S + 5, True, "auto", "cuda") is True

    def test_false_below_the_threshold(self):
        assert should_chunk(CHUNK_THRESHOLD_S - 0.01, True, "hi", "cuda") is False

    def test_false_when_vad_filter_is_off(self):
        """The warm-up probe always wants the simple path."""
        assert should_chunk(1000.0, False, "hi", "cuda") is False

    def test_false_for_forced_english_even_when_long(self):
        """Pure English is already reliable unchunked; forcing per-chunk auto-detection on
        it would only add a wrong-language-pick risk with no measured benefit."""
        assert should_chunk(1000.0, True, "en", "cuda") is False

    def test_false_on_cpu_even_when_everything_else_qualifies(self):
        """On the CPU fallback chunking is a large win on garbled clips but a large
        regression on ordinary clean ones, so
        it stays off outside a GPU device regardless of language or duration."""
        assert should_chunk(1000.0, True, "hi", "cpu") is False

    def test_false_on_an_unknown_device_string(self):
        """Defensive: only "cuda" or "cuda:N" opts in, not "anything but cpu"."""
        assert should_chunk(1000.0, True, "hi", "mps") is False

    def test_false_on_auto(self):
        """A device string that merely starts with "cuda" without being "cuda" or "cuda:N"
        exactly must not slip through (e.g. a hypothetical "cudart" or "cuda-ish" typo)."""
        assert should_chunk(1000.0, True, "hi", "auto") is False
        assert should_chunk(1000.0, True, "hi", "cudart") is False

    def test_true_on_a_specific_cuda_device_index(self):
        assert should_chunk(1000.0, True, "hi", "cuda:0") is True
        assert should_chunk(1000.0, True, "hi", "cuda:1") is True


class TestVadOptions:
    """get_chunks must actually ask the VAD for the tuned options, not just happen to filter
    correctly on top of whatever defaults faster-whisper ships with."""

    def test_passes_the_tuned_cap_gap_and_padding(self, monkeypatch):
        calls = _patch_timestamps(monkeypatch, [])
        get_chunks(np.zeros(SR, dtype=np.float32), SR)
        assert len(calls) == 1
        _audio, opts, sampling_rate = calls[0]
        assert opts.max_speech_duration_s == chunking.MAX_CHUNK_S
        assert opts.min_silence_duration_ms == chunking.MIN_SILENCE_MS == 700
        assert opts.min_speech_duration_ms == chunking.MIN_SPEECH_MS == 250
        assert opts.speech_pad_ms == chunking.SPEECH_PAD_MS
        assert sampling_rate == SR


class TestGetChunks:
    def test_a_single_span_passes_through_unchanged(self, monkeypatch):
        _patch_timestamps(monkeypatch, [{"start": 0, "end": 10 * SR}])
        audio = np.zeros(10 * SR, dtype=np.float32)
        assert get_chunks(audio, SR) == [Chunk(0, 10 * SR)]

    def test_two_spans_with_a_short_gap_are_merged_into_one_chunk(self, monkeypatch):
        """Combined span (0 to 21s) fits under MAX_CHUNK_S (25s) and the gap between them (10s
        to 11s, 1.0s) is under MAX_MERGE_GAP_S (1.5s), so it is folded in rather than costing a
        second whisper call and a second chunk boundary."""
        _patch_timestamps(monkeypatch, [
            {"start": 0, "end": 10 * SR},
            {"start": 11 * SR, "end": 21 * SR},
        ])
        audio = np.zeros(21 * SR, dtype=np.float32)
        assert get_chunks(audio, SR) == [Chunk(0, 21 * SR)]

    def test_two_spans_with_a_long_gap_stay_separate_even_well_under_the_duration_cap(
            self, monkeypatch):
        """The exact failure this cap exists for: a real sentence or topic (and language)
        boundary is not "close together" just because the combined duration would still fit
        under MAX_CHUNK_S. A known failure shape: merging across a gap like this on an
        English+Hindi clip produced one chunk labelled "en" as a whole, and the Hindi
        sentence vanished from the output entirely."""
        _patch_timestamps(monkeypatch, [
            {"start": 0, "end": 10 * SR},
            {"start": 12 * SR, "end": 15 * SR},  # 2.0s gap: over MAX_MERGE_GAP_S (1.5s)
        ])
        audio = np.zeros(15 * SR, dtype=np.float32)
        assert get_chunks(audio, SR) == [Chunk(0, 10 * SR), Chunk(12 * SR, 15 * SR)]

    def test_a_gap_exactly_at_the_cap_still_merges(self, monkeypatch):
        gap_samples = int(MAX_MERGE_GAP_S * SR)
        _patch_timestamps(monkeypatch, [
            {"start": 0, "end": 10 * SR},
            {"start": 10 * SR + gap_samples, "end": 15 * SR},
        ])
        audio = np.zeros(15 * SR, dtype=np.float32)
        assert get_chunks(audio, SR) == [Chunk(0, 15 * SR)]

    def test_a_gap_one_sample_past_the_cap_does_not_merge(self, monkeypatch):
        gap_samples = int(MAX_MERGE_GAP_S * SR) + 1
        _patch_timestamps(monkeypatch, [
            {"start": 0, "end": 10 * SR},
            {"start": 10 * SR + gap_samples, "end": 15 * SR},
        ])
        audio = np.zeros(15 * SR, dtype=np.float32)
        chunks = get_chunks(audio, SR)
        assert len(chunks) == 2

    def test_spans_that_would_exceed_the_duration_cap_together_stay_separate(self, monkeypatch):
        """Combined span (0 to 30s) is over MAX_CHUNK_S (25s) even though the gap between them
        (10s) is well under MAX_MERGE_GAP_S: the duration cap still applies independently."""
        _patch_timestamps(monkeypatch, [
            {"start": 0, "end": 10 * SR},
            {"start": 11 * SR, "end": 30 * SR},
        ])
        audio = np.zeros(30 * SR, dtype=np.float32)
        assert get_chunks(audio, SR) == [Chunk(0, 10 * SR), Chunk(11 * SR, 30 * SR)]

    def test_three_spans_merge_up_to_the_cap_then_start_a_new_chunk(self, monkeypatch):
        # 0-8s, 9-17s (combined 0-17s, still under 25s, 1.0s gaps throughout), 18-27s (combined
        # 0-27s would be over 25s, so this one starts a new chunk on its own).
        _patch_timestamps(monkeypatch, [
            {"start": 0, "end": 8 * SR},
            {"start": 9 * SR, "end": 17 * SR},
            {"start": 18 * SR, "end": 27 * SR},
        ])
        audio = np.zeros(27 * SR, dtype=np.float32)
        assert get_chunks(audio, SR) == [Chunk(0, 17 * SR), Chunk(18 * SR, 27 * SR)]

    def test_empty_when_the_vad_finds_no_speech(self, monkeypatch):
        """No sentinel whole-clip chunk any more: an empty list is the caller's signal to fall
        back to its own whole-clip, VAD-filtered call instead of chunking noise."""
        _patch_timestamps(monkeypatch, [])
        audio = np.zeros(30 * SR, dtype=np.float32)
        assert get_chunks(audio, SR) == []


class TestMajorityLanguage:
    def test_the_longer_duration_wins_even_with_fewer_votes(self):
        """One long "hi" chunk must outvote two short "en" chunks: duration-weighted, not
        counted by chunk."""
        assert majority_language([("en", 1.0), ("en", 1.0), ("hi", 5.0)]) == "hi"

    def test_more_votes_still_wins_when_durations_are_equal(self):
        assert majority_language([("en", 2.0), ("hi", 2.0), ("en", 2.0)]) == "en"

    def test_none_when_every_entry_is_falsy(self):
        assert majority_language([(None, 3.0), (None, 1.0)]) is None

    def test_none_for_an_empty_sequence(self):
        assert majority_language([]) is None

    def test_ignores_none_entries_among_real_ones(self):
        assert majority_language([(None, 10.0), ("hi", 1.0), ("hi", 1.0), (None, 5.0)]) == "hi"

    def test_single_language_is_returned_outright(self):
        assert majority_language([("en", 0.5)]) == "en"

    def test_a_negative_weight_never_pulls_a_total_below_zero(self):
        """Defensive: a caller should never pass a negative duration, but a bogus one must not
        let a language "win" with a negative total that reads as smaller than a real one."""
        assert majority_language([("hi", -5.0), ("en", 0.1)]) == "en"
