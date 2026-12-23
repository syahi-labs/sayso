"""A full stop that belongs to a Hindi abbreviation (डॉ., रु.) or to a numbered list stays as it is,
and one that ends a Hindi sentence still becomes a danda.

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

ABBREVIATIONS = ["डॉ.", "डा.", "पं.", "मि.", "मो.", "स्व.", "कु.", "इंजी.",   # titles
                 "रु.", "रू.", "नं.", "क्र.", "सं.", "पृ.", "प्रा.", "लि.", "प्रा.लि.",
                 "उ.प्र.", "म.प्र.", "वि.सं.", "ई.पू.", "कि.मी.", "से.मी.", "सें.मी.", "मि.मी.",
                 "कि.ग्रा.", "मि.ग्रा.", "मि.ली."]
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
AFTER_A_NUMBER = [
    "कुल 500रु. हुए* फिर चलो*",
    "कुल (1,200रु. लगभग) हुए*",
    "घर 5कि.मी. दूर है*",
    "घर 1.5कि.मी. दूर है*",
    "घर ५-६कि.मी. दूर है*",
]
LISTS = [
    "1. दूध 2. ब्रेड 3. अंडे*",
    "१. दूध २. ब्रेड ३. अंडे*",
    "1. दूध लाना\n2. ब्रेड लाना\n3. अंडे लाना*",
    "1. दूध* 2. ब्रेड* 3. अंडे*",
    "ये लाना है* 1. दूध 2. ब्रेड* फिर 1. चाय 2. कॉफ़ी*",
    "1. डॉ. मीरा 2. रु. 500*",
    "1. दूध 2* 2. ब्रेड 1* 3. अंडे 12*",      # how many of each
    "१. दूध २*\n\n२. ब्रेड १*",
    " ".join(f"{i}. कमरा {i + 1}*" for i in range(1, 12)),
    "1. 1 किलो दूध 2. 2.5 किलो आटा*",
    "1. मीरा को चाहिए 1*\n2. राहुल को चाहिए 6*\n3. मुझे चाहिए 6*",
    "1. कमरा 5* फिर 2. कमरा 7* चलो*",
    "1. दूध 2* 2. ब्रेड 3* 1. चावल 4* 2. दाल 5*",   # two lists
    "जवाब हैं 1. 41 2. 48 3. 78* ठीक है*",
    " ".join(f"{n}. चीज़" for n in range(1, 13)) + "*",
    "कोड है 1. 2. 3. चलो*",
    "१. २. शुरू करो*",
    "जवाब हैं 1. 1* 2. 2.",     # each answer is the same as its number; "2. 2." has no word
    "जवाब हैं 1. 4। 2. 1। 3. 3। 4. 4।",
    "जवाब हैं 1. 1* 2. 4. ठीक है*",
    "जवाब हैं 1. 1* 2. 2.5 किलो*",
    "जवाब हैं 1. 1* 2. 2. 3. दूध*",
    # A sentence that ends in 1, and then a list of numbers.
    "कमरा 1* 1. 2. 2. 3.",
    "कमरा 1* 1. 2. 2. 4. 3. 1. ठीक है*",
    "कमरा 1* 1. 2. 2. दूध* 3. 4.",
    "कमरा १*\n१. १*\n२. ३*",
]
NO_LISTS = [
    "यह ठीक है* चलो*",
    "कमरा 5* फिर चलो*",
    "कमरा 1* फिर चलो*",
    "कमरा २* फिर चलो*",
    "कमरा 1* फिर कमरा 1* चलो*",
    "कमरा 1* फिर कमरा 3* चलो*",
    "कमरा 2* फिर कमरा 3* चलो*",
    "कमरा 1* फिर कमरा 2*",           # nothing comes after the 2
    "पहले 1* फिर 2002* चलो*",
]
# A danda that was heard after a number with no word in its sentence.
ONLY_A_NUMBER = [
    "ठीक है। 500।",
    "ठीक है। 500। चलो।",
    "ठीक है* ₹1,200। (600)। 5:30। चलो*",
    "ठीक है? 500। चलो।",
    "कुल रु. 500।\n600।\nफिर चलो*",
    "500। ठीक है। 600।",
]
LINES = [line.replace("{}", a) for line in AROUND_AN_ABBREVIATION for a in ABBREVIATIONS]
LINES += AFTER_A_NUMBER + LISTS + NO_LISTS + ONLY_A_NUMBER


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
    words += ["न", "जी", "पी", "आई", "के", "सी", "ली", "से", "कि", "श्री", "एड", "किमी", "प्रो"]
    assert len(words) > 1000
    kept = [w for w in words if normalize(f"यह लो {w} . फिर चलो") != f"यह लो {w}। फिर चलो"]
    assert not kept


# Lines whose danda becomes a full stop after a Latin or Roman word, or in a text of numbers only: as
# heard, then as Off and Basic paste them with the Hindi words in Roman script.
IN_ROMAN_SCRIPT = [
    ("ठीक है।कल आना है", "theek hai. kal aana hai", "Theek hai. Kal aana hai."),
    ("ठीक है।कल", "theek hai. kal", "Theek hai. Kal."),
    ("ठीक है।(कल) आना", "theek hai. (kal) aana", "Theek hai. (kal) aana."),
    ("ठीक है।“कल” आना", "theek hai. “kal” aana", "Theek hai. “kal” aana."),
    ("(take this।) then go", "(take this.) then go", "(Take this.) Then go."),
    ("“ठीक है।” कल", "“theek hai.” kal", "“Theek hai.” Kal."),
    ("यह API ठीक है।.OTP आ गया", "yeh API theek hai. .OTP aa gaya", "Yeh API theek hai. .OTP aa gaya."),
    ("ठीक है।example.com देखो", "theek hai. example.com dekho", "Theek hai. example.com dekho."),
    ("वह डॉ०। कल आना", "woh Dr. kal aana", "Woh Dr. Kal aana."),      # one full stop, not two
    ("डॉ०. साहब आए", "Dr. sahab aaye", "Dr. sahab aaye."),            # as डॉ. is written
    ("डॉ. साहब आए", "Dr. sahab aaye", "Dr. sahab aaye."),
    ("डॉ\u0970. साहब आए", "Dr. sahab aaye", "Dr. sahab aaye."),
    ("कुल रु०.५० हुए", "kul ru0.50 hue", "Kul ru0.50 hue."),            # a point is no full stop
    ("कुल रु०.50 हुए", "kul ru0.50 hue", "Kul ru0.50 hue."),
    ("ठीक है?।कल आना", "theek hai? kal aana", "Theek hai? Kal aana."),
    ("कुल 500 रु०।", "kul 500 ru.", "Kul 500 ru."),
    ("500।", "500.", "500."),
    ("12 34 56।", "12 34 56.", "12 34 56."),
    ("५००।", "500.", "500."),
    ("500", "500", "500"),
    ("कोड 4821।", "code 4821.", "Code 4821."),
]


@pytest.mark.parametrize("heard, off, basic", IN_ROMAN_SCRIPT)
def test_a_danda_in_roman_script_is_a_full_stop_that_joins_no_words(heard, off, basic):
    """And Use Original has the same marks, so the recording bar offers nothing for these lines."""
    for strength, want in (("off", off), ("light", basic)):
        refine = dataclasses.replace(Config().refine, strength=strength, hindi_script="roman")
        cfg = dataclasses.replace(Config(), refine=refine)
        session, parts = build(cfg=cfg, transcriber=FakeTranscriber(text=heard),
                               refiner=make_refiner(cfg))
        rec = session.process_audio(np.zeros(16000, dtype=np.float32), save_audio=False)
        assert parts["injector"].texts == [want]
        assert session.roman_original(heard) == off and rec["original_same"] is True


@pytest.mark.parametrize("line", ["ठीक है।कल आना है", "500।", "५००।", "(ठीक है।) कल",
                                  "ठीक है। 500। चलो।"])
def test_a_danda_that_stays_one_gets_no_space(line):
    assert normalize(line) == line


@pytest.mark.parametrize("line, want", [
    ("is it ok?।kal aana", "is it ok? kal aana"), ("is it ok?।5 log", "is it ok? 5 log"),
    ("(ok?)।(yes)", "(ok?) (yes)"), ("wow!।।.env", "wow! .env"),
    ("is it ok?। kal aana", "is it ok? kal aana"), ("is it ok?।", "is it ok?"),
    ("क्या हुआ?।कल", "क्या हुआ?।कल"),
])
def test_a_danda_dropped_after_a_question_mark_joins_no_words(line, want):
    assert normalize(line) == want
    assert normalize(want) == want


def test_smart_leaves_the_danda_of_a_number_between_hindi_sentences():
    from test_smart_refiner import FakeLlama, refiner

    line = "मीटिंग कल शाम को है। 500। सब लोग समय पर आ जाना।"    # too long to skip the model
    cfg = Config()
    cfg = dataclasses.replace(cfg, refine=dataclasses.replace(cfg.refine, backend="smart"))
    session, parts = build(cfg=cfg, transcriber=FakeTranscriber(text=line),
                           refiner=refiner(FakeLlama(line)))
    rec = session.process_audio(np.zeros(16000, dtype=np.float32), save_audio=False)
    assert parts["injector"].texts == [line]
    assert (rec["refine_reason"], rec.get("refine_skipped")) == ("", None)    # the model's answer


@pytest.mark.parametrize("line, want", [
    ("Room 5।डॉ. मीरा आएँगी।", "Room 5. डॉ. मीरा आएँगी।"),
    ('Room 5।"डॉ. मीरा" आएँगी।', 'Room 5. "डॉ. मीरा" आएँगी।'),
    ("it is done।प्रा.लि. का नाम लिखो।", "it is done. प्रा.लि. का नाम लिखो।"),
    ("is it ok?।डॉ. मीरा आएँगी।", "is it ok? डॉ. मीरा आएँगी।"),
    ('is it "ok?"।।डॉ. मीरा आएँगी।', 'is it "ok?" डॉ. मीरा आएँगी।'),
    ("काम हुआ।डॉ. मीरा आएँगी।", "काम हुआ।डॉ. मीरा आएँगी।"),   # a danda that stays needs no space
])
def test_an_abbreviation_right_after_a_danda_keeps_its_full_stop_in_a_second_pass(line, want):
    assert normalize(line) == want
    assert normalize(want) == want


@pytest.mark.parametrize("line, off, basic", [
    ("is it ok?।डॉ. मीरा आएँगी।", "is it ok? डॉ. मीरा आएँगी।", "Is it ok?डॉ. मीरा आएँगी।"),
    ("वाह!डॉ. मीरा आएँगी।", "वाह!डॉ. मीरा आएँगी।", "वाह!डॉ. मीरा आएँगी।"),
])
def test_an_abbreviation_right_after_a_question_mark_keeps_its_full_stop(line, off, basic):
    for strength, want in (("off", off), ("light", basic)):
        cfg = dataclasses.replace(Config(), refine=dataclasses.replace(
            Config().refine, strength=strength, hindi_script="devanagari"))
        session, parts = build(cfg=cfg, transcriber=FakeTranscriber(text=line),
                               refiner=make_refiner(cfg))
        session.process_audio(np.zeros(16000, dtype=np.float32), save_audio=False)
        assert parts["injector"].texts == [want]
