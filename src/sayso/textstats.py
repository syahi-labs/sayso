"""Shared text statistics: script-mix measurement and word-drift comparison used by bench
and the refiner guardrails."""
from __future__ import annotations

import re
import unicodedata
from collections import Counter

_ASCII_LETTER = re.compile(r"[A-Za-z]")


def latin_ratio(text: str) -> float:
    """Fraction of whitespace tokens that contain at least one ASCII letter. 0.0 for empty text."""
    tokens = text.split()
    if not tokens:
        return 0.0
    return sum(1 for tok in tokens if _ASCII_LETTER.search(tok)) / len(tokens)


# Discourse fillers a faithful cleanup is expected to drop, so their disappearance from the
# output is not word drift. "so" is the one legitimate content word the measured refiner drops;
# every other entry is a filler sound in either language. "अच्छा" was added after a known word_drift false positive where a sentence-opening
# "अच्छा," (the Hindi equivalent of a sentence-opening "okay,") was dropped by an otherwise
# faithful cleanup and reported as a missing word. Every filler sound that
# docs/clean-up.md names for Basic belongs here too, or a model's answer that drops it is turned down.
DROPPABLE_FILLERS = {
    "um", "umm", "uh", "uhh", "uhm", "hmm", "erm", "ah", "like", "so", "okay", "well",
    "अं", "अम्म", "उम्म", "हम्म", "अरे", "मतलब", "अच्छा",
}

# Split on whitespace, the Devanagari dandas, and common sentence/quote/bracket punctuation.
# Runs of these characters collapse to nothing (empty tokens are dropped), so punctuation-only
# padding never becomes a token of its own.
_TOKEN_SPLIT = re.compile(r"[\s।॥.,!?;:'\"“”‘’()\[\]{}]+")


def _tokenize(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFC", text).casefold()
    return [tok for tok in _TOKEN_SPLIT.split(normalized) if tok]


def is_short_and_clean(text: str, max_words: int) -> bool:
    """True when `text` is short enough and plain enough to skip the refiner outright.

    `max_words > 0` is required (0 is the "always refine" setting from config), the token
    count -- via the same tokenizer `word_drift` uses -- must be at most `max_words`, and no
    token may be a discourse filler (`DROPPABLE_FILLERS`): a filler is exactly the kind of
    thing the refiner exists to remove, so its presence means cleanup still has a job to do.
    """
    if max_words <= 0:
        return False
    tokens = _tokenize(text)
    return len(tokens) <= max_words and not any(tok in DROPPABLE_FILLERS for tok in tokens)


def word_drift(raw: str, out: str) -> tuple[list[str], list[str]]:
    """Token comparison between the raw transcript and the refined output.

    Catches exactly the failure a loose length-ratio check misses: the model rewording or
    dropping content while keeping the character count roughly the same.

    This is a presence check per token, not a count-aware multiset diff: a token is "there" if
    it appears at least once on the other side, no matter how many times either side repeats it.
    That is deliberate -- it is what lets a stutter collapse such as "on on Monday" to "on
    Monday" pass as faithful rather than as one dropped "on".

    Returns (missing, added):
    - `missing`: raw tokens with zero occurrences anywhere in the output, except a discourse
      filler (`DROPPABLE_FILLERS`), which a faithful cleanup is expected to remove.
    - `added`: output tokens with zero occurrences anywhere in the raw input. Any addition
      counts, including a filler word the model introduced on its own.

    Both sides are NFC-normalised and casefolded before tokenising, so a decomposed nukta or a
    stray capital never registers as drift.
    """
    raw_tokens = _tokenize(raw)
    out_tokens = _tokenize(out)
    out_counts = Counter(out_tokens)
    raw_counts = Counter(raw_tokens)

    missing = [
        tok for tok in raw_tokens
        if tok not in DROPPABLE_FILLERS and out_counts[tok] == 0
    ]
    added = [tok for tok in out_tokens if raw_counts[tok] == 0]
    return missing, added


# The longest phrase an accidental repeat may span and still be collapsed by the strict guard,
# the same lengths the repetition-loop trim below looks at: "I think I think", "send the send
# the", "मैं कल मैं कल" are ordinary restarts in a long dictation, and the refiner prompt (rule 1)
# asks for them to go.
REPEAT_PHRASE_MAX_WORDS = 3


def _squash_repeats(tokens: list[str], max_words: int = REPEAT_PHRASE_MAX_WORDS) -> list[str]:
    """`tokens` with every phrase of 1 to `max_words` words that is immediately repeated cut
    down to one copy, until none is left ("we we we" and "I think I think" both collapse)."""
    out = list(tokens)
    i = 0
    while i < len(out):
        for n in range(1, max_words + 1):
            if i + 2 * n <= len(out) and out[i:i + n] == out[i + n:i + 2 * n]:
                del out[i + n:i + 2 * n]
                # A deletion can complete a repeat that starts behind i ("send it send send
                # it" becomes "send it send it"), so step back far enough to see it.
                i = max(0, i - 2 * max_words)
                break
        else:
            i += 1
    return out


def _repeated_phrases(tokens: list[str],
                      max_words: int = REPEAT_PHRASE_MAX_WORDS) -> set[tuple[str, ...]]:
    """Every phrase of 1 to `max_words` words that appears twice back to back in `tokens`."""
    return {tuple(tokens[i:i + n]) for n in range(1, max_words + 1)
            for i in range(len(tokens) - 2 * n + 1) if tokens[i:i + n] == tokens[i + n:i + 2 * n]}


def _is_subsequence(short: list[str], long_: list[str]) -> bool:
    remaining = iter(long_)
    return all(tok in remaining for tok in short)


def word_sequence_changed(raw: str, out: str) -> bool:
    """The strict form of `word_drift`: True unless `out` is `raw` with only the two deletions
    a faithful cleanup makes, the rest of its words kept in the same order.

    - `out` may only delete words: its tokens, fillers included, must be a subsequence of the
      raw tokens. Nothing is added, doubled or moved.
    - The deleted non-filler words must all be copies in an accidental adjacent repeat of 1 to
      `REPEAT_PHRASE_MAX_WORDS` words ("on on Monday" to "on Monday", "I think I think we" to
      "I think we"): with fillers set aside, both sides are equal once such repeats are
      collapsed. A discourse filler (`DROPPABLE_FILLERS`) may be deleted anywhere, and keeping
      one that is really a content word ("I like it") is fine too. The flip side, shared with
      `word_drift`: a filler-list word used as content ("like", "so", "मतलब") may be deleted
      unnoticed ("I like it" to "I it" passes), and one sitting between two copies of a phrase
      lets them collapse ("I said so I said it" to "I said it").

    The second rule is checked by comparing fully collapsed forms of both sides, which is an
    approximation of "reachable by deleting repeat copies": a reply that only partly collapses
    a nested repeat ("I think I I think" to "I think I think") falls back to raw, and a rare
    odd leftover ("I think I I think" to "I I think") passes. Neither loses, moves or brings in
    a word from elsewhere.

    `word_drift` is a presence check, so it passes a reply that drops a word said twice, moves a
    word, or adds a second copy of one. In judged samples the
    refiner made exactly those edits, and the ones that were judged came out
    further from what was said. Same tokenizer as `word_drift`, so case, punctuation, the dandas
    and NFC differences never count."""
    raw_tokens, out_tokens = _tokenize(raw), _tokenize(out)
    if not _is_subsequence(out_tokens, raw_tokens):
        return True
    raw_words = [tok for tok in raw_tokens if tok not in DROPPABLE_FILLERS]
    out_words = [tok for tok in out_tokens if tok not in DROPPABLE_FILLERS]
    # Collapsing the reply too would hide a repeat the reply made by deleting the words between
    # two copies ("the file the file" to "the the file"), so it may only repeat what raw did.
    if _repeated_phrases(out_words) - _repeated_phrases(raw_words):
        return True
    return _squash_repeats(raw_words) != _squash_repeats(out_words)


# word_drift is a presence check, not a count check (see its own docstring): a token repeated
# any number of times is only ever "there" once it appears at all. That is exactly right for an
# ordinary stutter, but it means word_drift structurally cannot see a hallucinated repetition
# loop (the same word repeated many times in a row) when the refiner faithfully preserves it --
# in testing, the guardrail caught few genuinely garbled long dictations, and
# those only through a timeout, not through word_drift. This is a separate check for exactly
# that shape of failure, on whitespace tokens (not the punctuation-stripped ones word_drift
# uses) so the trimmed text keeps its original spelling, punctuation and whitespace.
#
# Thresholds are deliberately generous: a run of up to 5 repeats, or a short phrase repeated up
# to 3 times, is left alone even when it is not a number (see below), because ordinary emphatic
# speech does this on purpose ("very very very good", "haan haan haan haan", "bye bye bye
# bye") and none of that is a hallucination.
REPETITION_MIN_TOKEN_RUN = 6        # the same single token, back to back, at least this many times
REPETITION_MIN_PHRASE_REPEATS = 4   # a short phrase, back to back, at least this many times
REPETITION_PHRASE_LENGTHS = (2, 3)  # phrase lengths checked, after the single-token case

# A comma-separated list of one word ("email, email, email, email") is the decoder's loop shape
# in a list, and the refiner passes it through untouched (seen in practice): collapsed from this
# many copies, below the bare-run threshold above. Emphatic repetition is still left alone: a
# word under LIST_RUN_MIN_LETTERS letters and marks ("no, no, no, no") and the common emphatic words below
# never take this path, only the generous REPETITION_MIN_TOKEN_RUN one.
REPETITION_MIN_LIST_RUN = 4
LIST_RUN_MIN_LETTERS = 4
_EMPHATIC_WORDS = frozenset({
    "haan", "nahi", "nahin", "accha", "acha", "achha", "chalo", "jaldi", "ruko", "suno",
    "please", "sorry", "okay", "wait", "stop", "hello", "very", "really", "never", "yeah",
    "thanks", "नहीं", "अच्छा", "चलो", "जल्दी", "रुको", "सुनो", "हाँ", "हां",
})

# The reason string a caller reports when trim_repetition_loops actually changed something.
# Shared here, not owned by the refiner, because more than one caller can be the one that
# trims a loop out of whisper's raw text (OpenAIRefiner.refine, pipeline.finalize, and a
# host application's raw-text route all call trim_repetition_loops) and all of them should agree on
# what to call it.
REPETITION_LOOP_REASON = "repetition_loop"

# Hindi 11 to 99, a row for each ten, with the usual spellings of one number joined by "/".
_HINDI_NUMBERS = (
    "ग्यारह बारह तेरह चौदह पंद्रह/पन्द्रह सोलह सत्रह अठारह/अट्ठारह उन्नीस",
    "बीस इक्कीस बाईस/बाइस तेईस/तेइस चौबीस पच्चीस/पचीस छब्बीस सत्ताईस/सत्ताइस अट्ठाईस/अट्ठाइस/अठाईस उनतीस/उन्तीस",
    "तीस इकतीस/इकत्तीस बत्तीस तैंतीस/तैतीस चौंतीस/चौतीस पैंतीस/पैतीस छत्तीस सैंतीस/सैतीस अड़तीस उनतालीस/उन्तालीस/उनचालीस",
    "चालीस इकतालीस बयालीस/ब्यालीस तैंतालीस/तैतालीस चौवालीस/चवालीस पैंतालीस/पैतालीस छियालीस सैंतालीस/सैतालीस अड़तालीस उनचास",
    "पचास इक्यावन बावन तिरेपन/तिरपन चौवन पचपन छप्पन सत्तावन अट्ठावन/अठावन उनसठ",
    "साठ इकसठ बासठ तिरेसठ/तिरसठ चौंसठ/चौसठ पैंसठ/पैसठ छियासठ सड़सठ/सरसठ अड़सठ उनहत्तर",
    "सत्तर इकहत्तर बहत्तर तिहत्तर चौहत्तर पचहत्तर/पिचहत्तर छिहत्तर सतहत्तर अठहत्तर उनासी/उन्यासी",
    "अस्सी इक्यासी बयासी तिरासी चौरासी पचासी/पिचासी छियासी सत्तासी/सतासी अट्ठासी/अठासी नवासी",
    "नब्बे इक्यानबे/इक्यानवे बानबे/बानवे तिरानबे/तिरानवे चौरानबे/चौरानवे पंचानबे/पंचानवे/पचानवे छियानबे/छियानवे "
    "सत्तानबे/सत्तानवे अट्ठानबे/अट्ठानवे/अठानवे निन्यानबे/निन्यानवे/निन्नानवे",
)
# The same in Roman letters: as Sayso writes the first spelling, and shorter ones people type. Not 60:
# "saath" is nearly always "with".
_ROMAN_NUMBERS = """
gyarah barah terah chaudah pandrah solah satrah atharah unnees/unnis bees/bis ikkees/ikkis
bais/baees teis chaubees/chaubis pacchees/pachees/pacchis/pachis chhabbees/chhabbis sattais
atthais untees/untis tees/tis iktees/iktis battees/battis taintees/taintis chauntees/chauntis
paintees/paintis chhattees/chhattis saintees/saintis adtees/adtis untalees/untalis chalees/chalis
iktalees/iktalis bayalees/bayalis taintalees/taintalis chauwalees/chauwalis paintalees/paintalis
chhiyalees/chhiyalis saintalees/saintalis adtalees/adtalis unchas pachas/pachaas ikyavan
bavan/bawan tirepan/tirpan chauvan/chauwan pachpan chhappan sattavan atthavan unsath iksath basath
tiresath/tirsath chaunsath painsath chhiyasath sadsath adsath unhattar sattar ikhattar bahattar
tihattar chauhattar pachhattar chhihattar sathattar athhattar unasi assi ikyasi bayasi tirasi
chaurasi pachasi chhiyasi sattasi atthasi nawasi/navasi nabbe ikyanbe/ikyanve baanbe/banve
tiranbe/tiranve chauranbe/chauranve panchanbe/panchanve/pachanve chhiyanbe/chhiyanve
sattanbe/sattanve atthanbe/atthanve ninyanbe/ninyanve
"""
# English numbers as the speech model writes them inside Hindi (roman/english.py has more such
# words). Then a half and the like, which people say twice for "each", the usual Roman spelling of
# ten, and a quarter.
_SAID_IN_HINDI = """
ज़ीरो/जीरो वन टू थ्री फ़ोर/फोर फ़ाइव/फाइव सिक्स सेवन एट नाइन टेन इलेवन ट्वेल्व थर्टीन
फ़ोर्टीन/फोर्टीन फ़िफ़्टीन/फिफ्टीन सिक्सटीन सेवनटीन एटीन नाइनटीन ट्वेंटी थर्टी फ़ोर्टी/फोर्टी
फ़िफ़्टी/फिफ्टी सिक्सटी सेवेंटी एटी नाइंटी हंड्रेड थाउज़ेंड/थाउजेंड मिलियन बिलियन डबल ट्रिपल
आधा/आधे/आधी हाफ़/हाफ सवा डेढ़ ढाई aadha/aadhe/aadhi half sava dedh dhai dus
पाव क्वार्टर paav/pav quarter
"""

# Number words -- English, Hindi (Devanagari), and Hindi romanized -- spoken alongside bare
# digits. A PIN, phone number or amount read out digit by digit ("1 0 0 0 0
# rupees", "PIN 1 1 1 1", "98 00 00 00 00") is real, intentional repetition, never a
# hallucination loop, and unlike an ordinary repeated word it can legitimately run past even
# the generous thresholds above (an 8-digit PIN read as individual digits, for instance) -- so
# any run containing a digit or a number word is exempt from collapsing altogether, regardless
# of length. "double" and "triple" are the Indian-English convention for reading out a repeated
# digit ("double zero" for "00"), so a phrase built around them is exempt the same way.
_NUMBER_WORDS = {
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
    "nineteen", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    "double", "triple",
    # "oh" for zero (a phone or PIN digit, "nine oh oh oh"): only ever matters through the
    # all-tokens-must-be-numbers phrase check below, the same as every other word in this set,
    # so a bare, contextless "oh oh oh" repeated is (deliberately, like every other entry here)
    # treated the same as a bare "one one one" would be.
    "oh",
    "शून्य", "एक", "दो", "तीन", "चार", "पांच", "पाँच", "छह", "छः", "सात", "आठ", "नौ", "दस",
    # Scale words, Hindi and their common English/romanized spellings: "5 लाख rupees" or "2
    # करोड़" repeats a scale word the same structural way a bare digit run does. Both common
    # spellings of "thousand" (with and without the nukta on ज़) are real, distinct words
    # people use interchangeably, not a nukta-normalisation gap; "lac" is a common alternate
    # spelling of "lakh".
    "सौ", "हज़ार", "हजार", "लाख", "करोड़", "अरब",
    "hundred", "thousand", "lakh", "lakhs", "lac", "lacs", "crore", "crores", "million", "billion",
    "hazaar", "hazar", "karod", "sau",
    # Romanized Hindi 1-10, the spellings a Latin-script dictation or a keyboard transliterator
    # is likely to produce.
    "ek", "do", "teen", "char", "chaar", "paanch", "panch", "chhe", "chhah", "che",
    "saat", "aath", "aat", "nau", "das",
    *" ".join((*_HINDI_NUMBERS, _ROMAN_NUMBERS, _SAID_IN_HINDI)).replace("/", " ").split(),
}
# Many people leave the nukta out: करोड for करोड़, डेढ for डेढ़.
_NUMBER_WORDS |= {word.replace("\u093c", "") for word in _NUMBER_WORDS}

# Stripped from a token's edges before the number check, so "1," "1." "१," and "एक," are still
# recognised: a number is often followed by a comma or a danda in real speech-to-text output.
_EDGE_PUNCT = " \t.,;:!?()[]{}\"'।॥"

_WS_SPLIT = re.compile(r"(\s+)")


def _norm_token(token: str) -> str:
    return unicodedata.normalize("NFC", token).casefold()


def _is_number_token(key: str) -> bool:
    """True for a token with any numeric character in it (`str.isnumeric`: a digit in any script, a
    fraction sign such as ½, also Ⅻ), a common number word (English, Hindi, or a romanized Hindi
    spelling), or "double"/"triple", checked after stripping edge punctuation. One such character
    is enough, so "1,200" (an internal thousands separator, no edge punctuation to strip) and "1," /
    "१," (a trailing comma) are both recognised, and so is "twenty-five". `key` is expected
    already NFC-normalised and casefolded (`_norm_token`'s job), as the words above are."""
    stripped = key.strip(_EDGE_PUNCT)
    if not stripped:
        return False
    if any(ch.isnumeric() for ch in stripped):      # ½ too, which is no digit
        return True
    return all(part in _NUMBER_WORDS for part in stripped.split("-"))


def _list_run_end(keys: list[str], i: int) -> int:
    """End index (exclusive) of a comma list of one content word starting at keys[i]
    ("email, email, email, email"): each copy but the last ends in a comma, and the word is
    long enough and neither a common emphatic one nor a number ("four, four, four, four" is a PIN).
    Returns i when there is no such list."""
    if not keys[i].endswith(","):
        return i
    word = keys[i][:-1]
    # Letters and marks: a Devanagari vowel sign or nukta is a mark, and counts.
    letters = sum(1 for ch in word if unicodedata.category(ch)[0] in "LM")
    if letters < LIST_RUN_MIN_LETTERS or word in _EMPHATIC_WORDS or _is_number_token(word):
        return i
    j = i + 1
    while j < len(keys) and keys[j - 1].endswith(",") and keys[j].rstrip(".,!?\u0964") == word:
        j += 1
    return j


def _trim_runs(text: str) -> tuple[str, list[str]]:
    """Collapse a run of the same token, or a short repeated phrase, down to one occurrence.

    Returns `(trimmed_text, notes)`. `notes` is empty when nothing needed trimming, in which
    case `trimmed_text` is `text` itself, unchanged down to the byte: nothing here ever
    normalises whitespace or line breaks it did not have a reason to touch. When something is
    trimmed, the original whitespace between every surviving word (including inside the one
    kept occurrence of a collapsed phrase) is preserved by splitting on `re.split(r"(\\s+)",
    text)` rather than `text.split()`, so a multi-line dictation keeps its line breaks and a
    single space is never substituted for a tab or a run of spaces.

    Checked shortest phrase first at each position: a single-token run only ever matches the
    same token appearing at every position in the window, so it cannot mask a distinct
    multi-word phrase repeating one level up: that case simply fails the length-1 check and
    falls through to the length-2 and length-3 checks at the same starting position. A run is
    never collapsed when every token in the phrase is a digit or number word
    (`_is_number_token`) -- not when merely one of them is: "yeh 1 rupya" repeated is not a
    number reading (only "1" is a number, "yeh" and "rupya" are not), but "bata do", "कर दो"
    and "to do" repeated genuinely are hallucination loops even though दो/do is also the Hindi
    word for two, because none of the OTHER words in those phrases are numbers either.
    """
    pieces = _WS_SPLIT.split(text)
    words = pieces[0::2]
    seps = pieces[1::2]  # one fewer than words: seps[k] sits between words[k] and words[k + 1]
    n_words = len(words)
    keys = [_norm_token(w) for w in words]
    out: list[str] = []
    notes: list[str] = []
    i = 0
    while i < n_words:
        collapsed = False
        j = _list_run_end(keys, i)
        if j - i >= REPETITION_MIN_LIST_RUN:
            # Keep the LAST copy (it carries the list's own closing mark, or none), then the
            # separator after the list.
            out.append(words[j - 1])
            if j - 1 < len(seps):
                out.append(seps[j - 1])
            notes.append(f"{words[i]!r} x{j - i} (list)")
            i = j
            continue
        for n in (1, *REPETITION_PHRASE_LENGTHS):
            if i + n > n_words:
                continue
            phrase_key = tuple(keys[i:i + n])
            if all(_is_number_token(k) for k in phrase_key):
                continue
            j = i + n
            run = 1
            while j + n <= n_words and tuple(keys[j:j + n]) == phrase_key:
                run += 1
                j += n
            min_run = REPETITION_MIN_TOKEN_RUN if n == 1 else REPETITION_MIN_PHRASE_REPEATS
            if run >= min_run:
                # Keep the first occurrence whole, including its own internal separators, then
                # reattach the separator that originally followed the whole repeated block (the
                # boundary to whatever comes next), if the block was not the very end of `text`.
                for k in range(n):
                    out.append(words[i + k])
                    if k < n - 1:
                        out.append(seps[i + k])
                if j - 1 < len(seps):
                    out.append(seps[j - 1])
                notes.append(f"{' '.join(words[i:i + n])!r} x{run}")
                i = j
                collapsed = True
                break
        if not collapsed:
            out.append(words[i])
            if i < len(seps):
                out.append(seps[i])
            i += 1
    if not notes:
        return text, []
    return "".join(out), notes


def _trim_runs_to_fixpoint(text: str) -> tuple[str, list[str]]:
    """Run `_trim_runs` repeatedly until a pass makes no changes, returning the final text and
    all collected notes.

    One pass can leave a new run behind, because collapsing a long run of one word can bring a
    neighbouring phrase repeat up to its threshold. For example, "very good" three times, then
    "very" six times, then "good" becomes "very good" four times once the six "very" are one word,
    and only the next pass trims it."""
    all_notes: list[str] = []
    while True:
        text, notes = _trim_runs(text)
        if not notes:
            break
        all_notes.extend(notes)
    return text, all_notes


# ---- whole-utterance duplication ---------------------------------------------------------------
# A known failure shape: a 2.58 s clip comes back as one short two-sentence
# text twice over, 16 words in 2.58 s. The run-based thresholds above need 6
# token repeats or 4 phrase repeats, so a 2x copy of a whole utterance is invisible to them.
# Whisper can do this on its own (a decoder hallucination), and a refiner can do it to a clean
# input, so the check runs wherever trim_repetition_loops does: a caller cannot tell which side
# produced it and does not need to.
#
# Collapsing is CONDITIONAL: "जय श्री राम जय श्री राम", "Oh my god, oh my god!",
# "I love you, I love you." and a read-back of "milk, eggs, bread." are real, deliberate speech
# and look exactly like a decoder duplicate on the page. The only thing that tells them apart is
# time: a duplicate is too many words for the clip. So trim_repetition_loops collapses only when
# the caller supplies audio_s and the text being collapsed runs above TILED_WORDS_PER_S (see the
# implausible-rate block below). With no audio it never collapses a whole utterance. The refiner,
# which has no audio, may only undo a doubling it introduced itself (see collapse_input_echo).
#
# The text is "exactly one word sequence repeated": every word of the text belongs to one of
# k >= 2 back-to-back copies, with nothing before, between or after them. A copy must be at
# least WHOLE_REPEAT_MIN_WORDS words long, measured on whitespace words, so "haan haan", "bye
# bye", "very very good" and "It's fine. It's fine." are real speech and never touched. An
# utterance with extra words around the repeat is not matched either: this is deliberately the
# narrow, near-certain shape, not a general n-gram dedupe.
WHOLE_REPEAT_MIN_WORDS = 3
WHOLE_REPEAT_MIN_COPIES = 2

# Notes from collapse_whole_repeat start with this, so a caller can tell a whole-utterance
# collapse from an ordinary run trim (finalize reports the former as rate-driven).
WHOLE_REPEAT_NOTE = "utterance"


def has_whole_repeat_note(notes: list[str]) -> bool:
    return any(n.startswith(WHOLE_REPEAT_NOTE) for n in notes)

_SENTENCE_END = ".!?।॥…"


def _word_key(word: str) -> str:
    """NFC, casefolded, with every punctuation character removed ("It's" and "its" agree, a
    trailing danda or comma never matters). Categories, not `\\w`: Devanagari vowel signs are
    not `\\w` characters and a regex would cut words in half."""
    folded = unicodedata.normalize("NFC", word).casefold()
    return "".join(ch for ch in folded if not unicodedata.category(ch).startswith("P"))

_FILLER_KEYS = {_word_key(f) for f in DROPPABLE_FILLERS}


def is_number(word: str) -> bool:
    """Whether a word as it stands in the text is a number: digits or number words. Only a hyphen
    inside it counts ("twenty-five"). Any other mark is dropped, also one that stands alone after
    the word: the guards' words can be "two +" or "nine- ।"."""
    folded = unicodedata.normalize("NFC", word).casefold()
    parts = ("".join(ch for ch in part if unicodedata.category(ch)[0] in "LMN")
             for part in folded.split("-"))
    return _is_number_token("-".join(filter(None, parts)))


def _word_spans(text: str) -> list[tuple[str, int, int]]:
    """(key, start, end) for every whitespace word that has anything left after punctuation is
    stripped; a bare "-" or "..." between copies is not a word."""
    spans = []
    for m in re.finditer(r"\S+", text):
        key = _word_key(m.group())
        if key:
            spans.append((key, m.start(), m.end()))
    return spans


def _trailing_punct(s: str) -> str:
    n = len(s)
    while n and unicodedata.category(s[n - 1]).startswith("P"):
        n -= 1
    return s[n:]


def _first_copy_only(text: str, spans: list[tuple[str, int, int]], p: int) -> str:
    """`text` reduced to its first `p` words, keeping the first copy's own characters.

    The leading and trailing whitespace of `text` survives. A first copy that ends on a
    sentence terminator is kept as it stands. One that ends on a joiner (a comma, say, because
    the copies were written "X, X.") loses it and takes the closing punctuation of the whole
    text instead, so a dangling comma never survives the collapse."""
    lead_end = spans[0][1]
    first = text[lead_end:spans[p - 1][2]]
    trail = _trailing_punct(first)
    if not any(ch in _SENTENCE_END for ch in trail):
        first = first[:len(first) - len(trail)] + _trailing_punct(text[spans[-1][1]:spans[-1][2]])
    return text[:lead_end] + first + text[len(text.rstrip()):]


def _smallest_period(keys: list[str]) -> int | None:
    """The shortest p such that `keys` is exactly `keys[:p]` repeated len(keys) / p times
    (at least WHOLE_REPEAT_MIN_COPIES times), or None."""
    n = len(keys)
    for p in range(1, n // WHOLE_REPEAT_MIN_COPIES + 1):
        if n % p == 0 and keys == keys[:p] * (n // p):
            return p
    return None


def collapse_whole_repeat(text: str) -> tuple[str, list[str]]:
    """Collapse a text that is exactly one sentence sequence repeated 2 or more times down to
    the first copy (see the block comment above for what counts and what never does).

    Returns `(text, notes)`; `notes` is empty and `text` is returned byte-identical when
    nothing matched. Copies are compared case-folded, NFC-normalised and ignoring punctuation
    and whitespace differences, so the second copy may be "it's fine" where the first was "It's
    fine." The shortest repeating unit wins ("X X X X" is one X, not "X X"). A unit made only
    of digits and number words is never collapsed, for the same reason the run check exempts
    them: a PIN or phone number read out is real repetition."""
    spans = _word_spans(text)
    keys = [k for k, _, _ in spans]
    p = _smallest_period(keys)
    if p is None or p < WHOLE_REPEAT_MIN_WORDS:
        return text, []
    words = [word for _, start, end in spans[:p] if any(map(str.isalnum, word := text[start:end]))]
    if words and all(map(is_number, words)):   # a sign alone, as in "two + two", is no word
        return text, []
    copies = len(keys) // p
    first = text[spans[0][1]:spans[p - 1][2]]
    return _first_copy_only(text, spans, p), [f"{WHOLE_REPEAT_NOTE} x{copies}: {' '.join(first.split())!r}"]


def collapse_input_echo(text: str, out: str) -> tuple[str, list[str]]:
    """A refiner that answers with its own input repeated: `out` is `text` two or more times
    over, word for word (same normalisation as `collapse_whole_repeat`). Collapsed to the first
    copy of `out`, keeping the refiner's own cleaned-up characters.

    The input may also be the same text with droppable fillers skipped ("um I agree" answered
    "I agree. I agree."). A filler is treated as skipped only when the repeated unit does not
    use it itself: a speaker's own repeat of a filler word ("okay okay" answered "Okay, okay.")
    is a real repeat and is left alone, while "um okay" answered "Okay. Okay." is still a
    true doubling because the dropped "um" is not part of the unit.

    Compared against the input, not against itself, so it has no word floor: a one- or
    two-word input the refiner doubled ("I agree" to "I agree. I agree.") is caught here,
    where the self-contained check would rightly leave "haan haan" alone. The length guardrail
    does not see that case either, because its allowance never drops below 15 characters."""
    in_keys = [k for k, _, _ in _word_spans(text)]
    spans = _word_spans(out)
    out_keys = [k for k, _, _ in spans]
    p = len(in_keys)
    if not p:
        return out, []
    # Existing exact case: out is the input repeated 2+ times with no dropped fillers.
    if len(out_keys) >= WHOLE_REPEAT_MIN_COPIES * p and len(out_keys) % p == 0:
        if out_keys == in_keys * (len(out_keys) // p):
            return _first_copy_only(out, spans, p), [f"echo x{len(out_keys) // p}"]
    # Filler-dropped echo: the refiner may have removed droppable fillers from the input, then
    # doubled (or tripled) the remainder. The reply must itself be one unit repeated at least
    # WHOLE_REPEAT_MIN_COPIES times; the unit must be the input with only droppable fillers
    # skipped, and a filler is only skippable when the unit does not use it itself (so the
    # speaker's own repeat "okay okay" is never treated as a dropped filler).
    unit_p = _smallest_period(out_keys)
    if unit_p is None:
        return out, []
    copies = len(out_keys) // unit_p
    if copies < WHOLE_REPEAT_MIN_COPIES:
        return out, []
    unit = out_keys[:unit_p]
    unit_words = set(unit)
    u_i = 0
    skipped_any = False
    consumed_all = True
    for key in in_keys:
        if u_i < unit_p and key == unit[u_i]:
            u_i += 1
        elif key in _FILLER_KEYS and key not in unit_words:
            skipped_any = True
        else:
            consumed_all = False
            break
    if consumed_all and u_i == unit_p and skipped_any:
        return _first_copy_only(out, spans, unit_p), [f"echo x{copies}"]
    return out, []


def trim_repetition_loops(text: str, audio_s: float | None = None,
                          collapse_repeat: bool | None = None) -> tuple[str, list[str]]:
    """Collapse a hallucinated repetition out of `text`: a run of the same token or a short
    repeated phrase (`_trim_runs`), and, only when licensed, the whole utterance said twice or
    more (`collapse_whole_repeat`). Returns `(trimmed_text, notes)`; `notes` is empty, and
    `trimmed_text` is `text` itself byte for byte, when nothing needed trimming.

    The whole-utterance collapse is licensed by `collapse_repeat`: True forces it, False forbids
    it, and None (the default) lets the rate decide: it runs only when `audio_s` is given and the
    text, as it stands after the run trim, is above TILED_WORDS_PER_S words/s for a clip under
    10 s. No `audio_s` means no whole-utterance collapse, only the run trim.

    The run trim goes first and the whole-utterance check second, on its result, so two copies
    that match once their own stutters are collapsed are caught when the stutters carry the same
    punctuation (copies whose stutters differ in punctuation do not tile and are left alone). A
    collapse can swap a joiner for the closing punctuation and so create a new run ("go. go, go"
    becomes six alike), hence one more run trim after it. That makes the result a fixed point,
    which a randomised idempotency sweep in the tests confirms. Every caller of the old run
    trimmer (finalize's raw side, the refiner's input and reply, a host's raw-text route)
    gets this through one name."""
    text, notes = _trim_runs_to_fixpoint(text)
    if collapse_repeat is None:
        collapse_repeat = audio_s is not None and implausible_rate(
            audio_s, text, threshold=TILED_WORDS_PER_S)
    if collapse_repeat:
        text, dup_notes = collapse_whole_repeat(text)
        if dup_notes:
            text, more = _trim_runs_to_fixpoint(text)
            notes = notes + dup_notes + more
    return text, notes


# ---- implausible speaking rate -------------------------------------------------------------------
# A warning signal only, never a reason to change the text: real dictation rarely runs past about
# 4 words a second, so a short clip whose final text is denser than this is almost certainly a
# decoder or refiner artefact the repetition checks did not recognise (a known doubled-text shape
# is 16 words in 2.58 s, 6.2 words/s). Clips of 10 s or more are never flagged: a long clip's
# average says little, and the long-dictation path has its own guardrails. The word floor keeps a
# one- or two-word clip from tripping it on a rounding quirk of a very short audio_s.
IMPLAUSIBLE_WORDS_PER_S = 5.0
IMPLAUSIBLE_MAX_AUDIO_S = 10.0
IMPLAUSIBLE_MIN_WORDS = 4

# The lower line at which a text that is exactly one sequence repeated is collapsed: being
# tiled is itself evidence, so it needs less rate evidence than the bare warning flag above.
# On a sample of ordinary short dictations, speech rates were p50 1.98, p95 3.10, p99 3.62,
# max 3.71 words/s. 4.0 sits above the fastest ordinary rate seen, and a doubled text runs 6.2.
TILED_WORDS_PER_S = 4.0


def implausible_rate(audio_s: float, text: str, threshold: float = IMPLAUSIBLE_WORDS_PER_S) -> bool:
    """True when `text` has more than `threshold` whitespace words per second of `audio_s`
    (default IMPLAUSIBLE_WORDS_PER_S), for a clip shorter than IMPLAUSIBLE_MAX_AUDIO_S and a
    text of at least IMPLAUSIBLE_MIN_WORDS words."""
    if audio_s <= 0 or audio_s >= IMPLAUSIBLE_MAX_AUDIO_S:
        return False
    words = len(text.split())
    return words >= IMPLAUSIBLE_MIN_WORDS and words / audio_s > threshold
