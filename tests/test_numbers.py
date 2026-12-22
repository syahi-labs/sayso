"""A number is pasted exactly as the speech model wrote it, and so is a name such as .env or ../src.

The whole path, from the transcript to the text the injector gets, in the two tiers that need no
model, Off and Basic, with the Hindi words in Devanagari and in Roman script. All lines are made
up."""
import dataclasses

import numpy as np
import pytest
from fakes import FakeTranscriber, build

from sayso.config import Config
from sayso.factories import make_refiner

NUMBERS = [".5", "0.5", "-5", "-.5", "50%", ".5%", "₹.50", "₹500", "1,000", "1,00,000", "5:30", "5-6",
           "5", "५", ".५", "५.५", "-५", "५०%", "₹.५०", "१,०००", "५:३०", "५-६",
           "98765 43210", "+91 98765 43210", "९८७६५ ४३२१०",   # a phone number
           "482913", "4 8 2 9 1 3", "४८२९१३",                  # a one-time code
           "5 .6", "5 ,600", "५ ,६००", "5 :30"]               # two numbers stay two
NAMES = [".env", ".gitignore", ".NET", "./build.sh", "../src"]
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
