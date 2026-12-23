"""What clean-up did to a dictation's words (cleaned.py), worked out from the two texts History
keeps: what was pasted and what was heard."""
import random
import unicodedata

import pytest

from sayso.cleaned import left_out
from sayso.config import RefineCfg
from sayso.pipeline import finalize
from sayso.refine.basic import BasicRefiner
from sayso.textstats import DROPPABLE_FILLERS, word_sequence_changed


@pytest.mark.parametrize("text, heard, words", [
    ("Kal milte hain.", "um matlab kal milte hain", ["um", "matlab"]),
    ("कल मिलते हैं।", "अं मतलब कल मिलते हैं", ["अं", "मतलब"]),
    ("Send the file.", "send the, uh, file, you know", ["uh", "you", "know"]),
    ("We ship on Monday.", "we ship on on Monday", ["on"]),              # said twice, kept once
    ("I think we go.", "I think I think we go", ["I", "think"]),
    ("Kal aana.", "Um, kal, um, aana. UM", ["Um"]),                      # each one once, as heard first
    ("Aana.", "aana 5", ["5"]),
    ("Don't go at 5 pm.", "um dont go at 5 p.m.", ["um"]),               # beside marks that changed
    ("Ok. Then we go.", "um ok.Then we go", ["um"]),                     # and spaces
    ("Website kholo.", "um web site kholo", ["um"]),
    ("Meeting 5:30 baje hai.", "um meeting 5 :30 baje hai", ["um"]),
    ("Kal milte hain.", "अं, मतलब कल मिलते हैं", ["अं", "मतलब"]),           # and script: as heard
    ("WhatsApp par bhejo.", "uh WhatsAppपर भेजो", ["uh"]),
    ("Don't.", "I don't, I don't", ["I", "don't"]),                      # a whole word, not its parts
    ("Theek hai.", "...uh... theek hai", ["uh"]),
])
def test_words_only_taken_out_are_named_once_in_order_as_they_were_heard(text, heard, words):
    assert left_out(text, heard) == words


@pytest.mark.parametrize("text, heard", [
    ("Kal milte hain.", "kal milte hain"),
    ("कल मिलते हैं।", "कल  मिलते हैं ."),
    ("Kal, parso.", "kal\u2014parso"),
    ("Kal chalein.", "\u00abkal\u00bb \u201cchalein\u201d"),
    ("Don't do it.", "dont do it"),
    ("Don\u2019t do it.", "don't do it"),
    ("Email bhejo.", "e-mail bhejo"),
    ("5 pm par aana.", "5 p.m. par aana"),
    ("Ok. Then we go.", "ok.Then we go"),
    ("It was cold. -5 at night.", "it was cold।-5 at night"),
    ("5:30 baje aana.", "5 :30 baje aana"),
    ("1,000 log.", "1000 log"), ("₹100000 bhejo.", "₹1,00,000 bhejo"),   # commas that group
    ("-12,34,567.5 hai.", "-1234567.5 hai"), ("१,००० लोग।", "1000 लोग"),
    ("Website kholo.", "web site kholo"),
    ("Every day.", "everyday"),
    ("Kal milte hain.", "कल मिलते हैं"),                                    # Roman script
    ("Meeting 5 baje hai.", "मीटिंग ५ बजे है"),
    ("मीटिंग ५ बजे है।", "meeting 5 baje hai"),                              # and Devanagari
    ("WhatsApp par bhejo.", "WhatsAppपर भेजो"),
    ("क\u093c\u093cलम.", unicodedata.normalize("NFC", "क\u093c\u093cलम")),
    ("राज\u093c है।", "रा\u095b है"),                                     # one letter, written two ways
    ("क्\u200dया हुआ?", "क्या हुआ"),                                        # a joiner has no sound
])
def test_marks_capitals_spaces_and_script_are_no_change(text, heard):
    assert left_out(text, heard) == []


@pytest.mark.parametrize("text, heard", [
    ("Ko kal Meera call karna.", "Meera ko kal call karna"),             # another order
    ("Meera ko call karna.", "Mira ko call karna"),                      # another word
    ("Meera ko kal call karna.", "Meera ko call karna"),                 # one more
    ("Please meet tomorrow.", "um kal milte hain"),
    ("Kal hain.", "um kal milte hai"),                                   # one left out, one changed
    ("530 log.", "5 30 log"),                                            # numbers never run together
    ("35 log.", "3.5 log"), ("3.5 log.", "35 log"),
    ("15 kilo.", "1,5 kilo"), ("530 log.", "5,30 log"),                  # not every comma groups
    ("120000 log.", "12,0000 log"), ("1000200 log.", "1,000,20 log"), ("0.1000", "0.1,000"),
    ("1000 log.", "1,001 log"), ("2000 log.", "1,000 log"),
    ("5 mg.", ".5 mg"), ("५ mg लेना।", ".५ mg लेना"),
    ("Taapman 5 hai.", "taapman -5 hai"), ("Taapman 5 hai.", "taapman \u22125 hai"),
    ("50 discount.", "50% discount"), ("₹500 bhejo.", "500 bhejo"),
    ("Ticket 46.", "ticket #46"), ("Kavya and Meera.", "kavya & meera"),
    ("उसने कहा की ठीक है।", "उसने कहा कि ठीक है"),                             # one spelling in Roman script
    ("वो हैं।", "वो है"),
])
def test_anything_else_is_a_change(text, heard):
    assert left_out(text, heard) is None


def test_forty_words_are_all_named():
    fillers = [f"filler{chr(97 + i // 26)}{chr(97 + i % 26)}" for i in range(40)]
    assert left_out("Theek hai.", " ".join(fillers) + " theek hai") == fillers


SAID = ("kal", "Meera", "ko", "report", "bhejna", "hai", "कल", "मीटिंग", "में", "बजे", "है", "file", "5",
        "12:30", "₹500", "don't", "ok", "Kavya", "Labs", "ठीक", "था", "client", "ने", "भेजा")
MARKS = ("", "", "", "", ",", ".", "।", "?", "...", " ,")


def _speech(rng, extra, count=14):
    """A made-up line of speech with some of `extra` between its words, and which ones. None of them
    next to a number: there Light keeps a sound, which may be a unit (5 mm)."""
    said, added = [], []
    for _ in range(count):
        word = rng.choice(SAID)
        beside = "".join(said[-1:]) + word
        if rng.random() < 0.3 and not any(ch.isdigit() for ch in beside):
            added.append(rng.choice(extra))
            said.append(added[-1] + rng.choice(MARKS))
        said.append(word + rng.choice(MARKS))
    return " ".join(said), added


@pytest.mark.parametrize("script", ["auto", "roman"])
def test_light_clean_up_is_never_called_a_change(script):
    """Light promises never to change a word, so for its text the answer is always which fillers
    went, also when the Hindi words are written in Roman script."""
    cfg = RefineCfg(backend="basic", hindi_script=script)
    basic = BasicRefiner.from_cfg(cfg)
    rng = random.Random(7)
    for _ in range(150):
        heard, fillers = _speech(rng, ("um", "uh", "hmm", "अं", "हम्म"))
        text = finalize(heard, cfg, basic).text
        assert left_out(text, heard) == list(dict.fromkeys(fillers)), heard


def test_what_the_word_guard_lets_through_is_never_called_a_change():
    """The guard holds the model behind Polished to the same promise (guards.py)."""
    rng = random.Random(11)
    fillers = sorted(DROPPABLE_FILLERS)
    kept = 0
    for _ in range(300):
        heard, _added = _speech(rng, fillers)
        text = " ".join(word for word in heard.split()
                        if word.strip(",.।?").casefold() not in DROPPABLE_FILLERS or rng.random() < 0.3)
        if not word_sequence_changed(heard, text):
            kept += 1
            assert left_out(text, heard) is not None, (heard, text)
    assert kept > 200
