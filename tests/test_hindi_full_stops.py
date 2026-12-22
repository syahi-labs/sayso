"""A full stop that belongs to a Hindi abbreviation (डॉ., रु.) stays as it is, and one that ends a
Hindi sentence still becomes a danda.

The whole path, from the transcript to the text the injector gets, in the two tiers that need no
model, Off and Basic, with the Hindi words in Devanagari and in Roman script. All lines are made
up."""
import dataclasses
import re
from pathlib import Path

import numpy as np
import pytest
from fakes import FakeTranscriber, build

from sayso.config import Config
from sayso.factories import make_refiner
from sayso.textnorm import normalize

ABBREVIATIONS = ["डॉ.", "डा.", "प्रो.", "पं.", "मि.", "मो.", "स्व.", "कु.", "इंजी.",   # titles
                 "रु.", "रू.", "नं.", "क्र.", "सं.", "पृ.", "प्रा.", "लि.", "उ.प्र.", "म.प्र.",
                 "कि.मी.", "से.मी.", "मि.मी.", "कि.ग्रा.", "मि.ली."]
# In all these lines a * is a full stop that ends a Hindi sentence.
AROUND_AN_ABBREVIATION = [
    "{} मीरा से मिलना है* फिर चलो*",
    "कल {} मीरा से मिलना है* फिर चलो*",
    "कल {} Mehta से मिलना है* फिर चलो*",
    "कल {} Mehta se milna hai. Phir chalo.",
    "यह ठीक है* {} मीरा आएँगी*",
    "यह ठीक है। {} मीरा आएँगी।",
    "कुल 500 {} हुए* फिर चलो*",
    "कुल {} 500 हुए* फिर चलो*",
    "“{} मीरा” और ({} मीरा) आए*",
    "पहले यह {}\nफिर वह*",
    "यह {} 5* फिर चलो*",             # the sentence goes on after it, so this 5 ends it
]
LINES = [line.replace("{}", a) for line in AROUND_AN_ABBREVIATION for a in ABBREVIATIONS]
LINES += ["यह ठीक है* चलो*", "कमरा 5* फिर चलो*"]


def shape(text):
    """The line with x for each word, to compare the marks of a line in two scripts."""
    return re.sub(r"[^\s.()“”]+", "x", text)


@pytest.mark.parametrize("hindi_script", ["devanagari", "roman"])
@pytest.mark.parametrize("strength,tier", [("off", "none"), ("light", "basic")])
def test_only_a_full_stop_that_ends_a_hindi_sentence_becomes_a_danda(strength, tier, hindi_script):
    refine = dataclasses.replace(Config().refine, strength=strength, hindi_script=hindi_script)
    cfg = dataclasses.replace(Config(), refine=refine)
    heard = FakeTranscriber()
    session, parts = build(cfg=cfg, transcriber=heard, refiner=make_refiner(cfg))
    assert parts["refiner"].name == tier
    audio = np.zeros(16000, dtype=np.float32)
    wrong = []
    for line in LINES:
        heard.text = line.replace("*", ".")
        session.process_audio(audio, save_audio=False)
        pasted = parts["injector"].texts[-1]
        if hindi_script == "roman":   # there every sentence ends in a full stop
            same = shape(pasted) == shape(heard.text.replace("।", "."))
        else:
            same = pasted == line.replace("*", "।")
        if not same:
            wrong.append((heard.text, pasted))
    assert not wrong, f"{len(wrong)} lines changed (heard, pasted), the first ones: {wrong[:5]}"


def test_an_ordinary_word_at_the_end_of_a_sentence_still_gets_its_danda():
    """So no abbreviation on the lists may be a word of its own. The words named here look like one."""
    listed = Path(__file__).parent / "fixtures" / "hindi_script" / "hindi_words.txt"
    lines = listed.read_text(encoding="utf-8").splitlines()
    words = [line for line in lines if line and not line.startswith("#")]
    words += ["न", "जी", "पी", "आई", "के", "सी", "ली", "से", "कि", "श्री", "एड", "किमी"]
    assert len(words) > 1000
    kept = [w for w in words if normalize(f"यह लो {w} . फिर चलो") != f"यह लो {w}। फिर चलो"]
    assert not kept
