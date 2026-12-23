"""A number is pasted exactly as the speech model wrote it, and so is a name such as .env or ../src.

The whole path, from the transcript to the text the injector gets, in the two tiers that need no
model, Off and Basic, with the Hindi words in Devanagari and in Roman script. All lines are made
up."""
import dataclasses
import time

import numpy as np
import pytest
from fakes import FakeTranscriber, build

from sayso.config import Config
from sayso.factories import make_refiner
from sayso.original import same_words
from sayso.refine.guards import number_changed
from sayso.textnorm import normalize, number_dashes

NUMBERS = [".5", "0.5", "-5", "-.5", "50%", ".5%", "₹.50", "₹500", "1,000", "1,00,000", "5:30", "5-6",
           "5", "५", ".५", "५.५", "-५", "५०%", "₹.५०", "१,०००", "५:३०", "५-६",
           "12345 67890", "+91 12345 67890", "१२३४५ ६७८९०",   # a phone number
           "482913", "4 8 2 9 1 3", "४८२९१३",                  # a one-time code
           "5 .6", "5 ,600", "५ ,६००"]                        # two numbers stay two
NAMES = [".env", ".gitignore", ".MD", "./build.sh", "../src"]
# For each script: the words of a first sentence, those after the number, and a filler sound.
WORDS = {"latin": ("take this", "mg twice a day", "um"),
         "devanagari": ("यह दवाई लेना", "गोली रोज़", "उम्म")}
FILLERS = ("um", "उम्म", "umm")   # Basic removes them, but not beside a digit; the last is Roman
# Those Hindi words as hindi_script = "roman" writes them. It writes the digits ० to ९ as 0 to 9.
ROMAN = {"यह": "yeh", "दवाई": "dawai", "लेना": "lena", "गोली": "goli", "रोज़": "roz"}
DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def lines(item, script):
    """`item` at the start, in the middle and at the end of a line, after each mark and before it,
    and after a filler that has the mark. Each mark is written both ways, with no space in front of
    it and with one. A dash has a space on both sides: it must not become a minus sign."""
    before, after, filler = WORDS[script]
    yield f"{item} {after}"
    for mark in ("", ",", " ,", ".", " .", "?", " ?", "!", " !", "।", " ।", " -"):
        yield f"{before}{mark} {item} {after}"
        yield f"{before}{mark} {item}"
        yield f"{before} {item}{mark}"
        yield f"{filler}{mark} {item} {after}"
        yield f"{before} {filler}{mark} {item} {after}"
    if item in NUMBERS:   # "लेना।.env" is one address to the Roman script step, copied as it is
        yield f"{before}।{item} {after}"


def words(text):
    """The words of a line, but for the fillers, a capital first letter and the sentence mark after a
    word. A danda parts two words with or without a space, and is never part of a number."""
    bare = [token.rstrip(",.?!।") for token in text.replace("।", "। ").split()]
    return [w for w in (b[0].lower() + b[1:] for b in bare if b) if w not in FILLERS]


@pytest.mark.parametrize("hindi_script", ["devanagari", "roman"])
@pytest.mark.parametrize("script", WORDS)
@pytest.mark.parametrize("strength,tier", [("off", "none"), ("light", "basic")])
def test_every_number_is_pasted_exactly_as_it_was_heard(strength, tier, script, hindi_script):
    refine = dataclasses.replace(Config().refine, strength=strength, hindi_script=hindi_script)
    cfg = dataclasses.replace(Config(), refine=refine)
    heard = FakeTranscriber()
    session, parts = build(cfg=cfg, transcriber=heard, refiner=make_refiner(cfg))
    assert parts["refiner"].name == tier
    audio = np.zeros(16000, dtype=np.float32)
    wrong = []
    for item in NUMBERS + NAMES:
        for line in lines(item, script):
            heard.text = line
            rec = session.process_audio(audio, save_audio=False)
            pasted = parts["injector"].texts[-1]
            want = words(line)
            if hindi_script == "roman":
                want = [ROMAN.get(word, word.translate(DIGITS)) for word in want]
            # used_fallback: Basic's own check saw a changed word and gave up the whole clean-up.
            if words(pasted) != want or rec["used_fallback"]:
                wrong.append((line, pasted))
    assert not wrong, f"{len(wrong)} lines changed (heard, pasted), the first ones: {wrong[:5]}"


# A long dash (U+2014), then what each tier pastes for the line. Off adds no capital and no end mark.
DASHES = [
    # Between two numbers it is a range, a date or a code.
    ("take 5\u20146 mg a day", "take 5-6 mg a day"),
    ("read pages 10 \u2014 12 today", "read pages 10 - 12 today"),
    ("it costs ₹500\u2014₹600 now", "it costs ₹500-₹600 now"),
    ("come at 5:30\u20146:30 today", "come at 5:30-6:30 today"),
    ("come at 10am\u201412pm today", "come at 10am-12pm today"),
    ("it is 5%\u20146% more", "it is 5%-6% more"),
    ("we met on 12\u20143\u20142026 there", "we met on 12-3-2026 there"),
    ("call 98765\u201443210 now", "call 98765-43210 now"),
    # Right before a number, after a space, it is a minus sign.
    ("it is \u20145 today", "it is -5 today"),
    ("it is \u2014.5 today", "it is -.5 today"),
    ("\u20145 is cold", "-5 is cold"),
    ("today (\u20145) is cold", "today (-5) is cold"),
    ("from \u20145 to \u20143 today", "from -5 to -3 today"),
    ('it said "\u20145" today', 'it said "-5" today'),
    ("it said '\u20145' today", "it said '-5' today"),
    ("room (4) \u20145 today", "room (4) -5 today"),
    # Anywhere else it is a comma.
    ("yes \u2014 of course", "yes, of course"),
    ("yes \u2014 \u2014 of course", "yes,, of course"),
    ("we saw 5 \u2014 \u20146 today", "we saw 5, -6 today"),
    ("oh yes\u2014of course", "oh yes, of course"),
    ("oh yes\u20145 people came", "oh yes, 5 people came"),
    ("yes \u2014 5 people came", "yes, 5 people came"),
    ("there were 5 \u2014 not many", "there were 5, not many"),
    ("we left at 5pm\u20146 people stayed", "we left at 5pm, 6 people stayed"),
    ("we saw 10 \u201412 people", "we saw 10, 12 people"),            # a range or a minus? nobody knows
    ("it was 5kg \u20146 of them", "it was 5kg, 6 of them"),
    ('he said "no"\u20145 times', 'he said "no", 5 times'),          # a quote that closes
    ("the boys'\u20145 of them", "the boys', 5 of them"),
    ("she said \u201cno\u201d\u20145 times", "she said \u201cno\u201d, 5 times"),
]
DASHES_IN_HINDI = [   # the line, in Devanagari, and in Roman script
    ("दवाई 5\u20146 गोली रोज़", "दवाई 5-6 गोली रोज़", "dawai 5-6 goli roz"),
    ("दवाई ५\u2014६ गोली रोज़", "दवाई ५-६ गोली रोज़", "dawai 5-6 goli roz"),
    ("आज \u20145 है", "आज -5 है", "aaj -5 hai"),
    ("आज \u2014५ है", "आज -५ है", "aaj -5 hai"),
    ("कल 5बजे\u20146बजे आना", "कल 5बजे-6बजे आना", "kal 5baje-6baje aana"),
    ("हाँ \u2014 ठीक है", "हाँ, ठीक है", "haan, theek hai"),
    ("हाँ\u20145 लोग थे", "हाँ, 5 लोग थे", "haan, 5 log the"),
    ("कल 10 \u201412 लोग थे", "कल 10, 12 लोग थे", "kal 10, 12 log the"),
]


@pytest.mark.parametrize("hindi_script", ["devanagari", "roman"])
@pytest.mark.parametrize("strength", ["off", "light"])
def test_a_long_dash_beside_a_number_is_a_hyphen_or_a_minus_sign(strength, hindi_script):
    refine = dataclasses.replace(Config().refine, strength=strength, hindi_script=hindi_script)
    cfg = dataclasses.replace(Config(), refine=refine)
    heard = FakeTranscriber()
    session, parts = build(cfg=cfg, transcriber=heard, refiner=make_refiner(cfg))
    rows = DASHES + [(line, roman if hindi_script == "roman" else devanagari)
                     for line, devanagari, roman in DASHES_IN_HINDI]
    for line, want in rows:
        heard.text = line
        rec = session.process_audio(np.zeros(16000, dtype=np.float32), save_audio=False)
        if strength == "light":
            latin = not any("\u0900" <= ch <= "\u097f" for ch in want)
            want = want[0].upper() + want[1:] + ("." if latin else "।")
        assert parts["injector"].texts[-1] == want
        assert not rec["used_fallback"]


@pytest.mark.parametrize("line", [" " * 50000 + "x", "yes" + " " * 50000 + "no", "'" * 50000 + "\u20145"])
def test_a_long_run_of_one_character_takes_no_time(line):
    """The search for a dash must not start again at every space of a run."""
    began = time.perf_counter()
    number_dashes(line)
    normalize(line)
    same_words(line, line)
    number_changed("clean", line, line)
    assert time.perf_counter() - began < 1
