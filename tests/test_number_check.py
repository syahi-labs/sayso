"""The check that a model's answer keeps every number, and every name that starts with a full stop,
exactly as it was heard (refine/guards.py), and scripts/eval_number_check.py, which counts how often
it says no."""
import itertools
import re
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import eval_number_check as script  # noqa: E402

from test_openai_refiner import Fake, make as openai_tier  # noqa: E402
from test_smart_refiner import FakeLlama, refiner as smart_tier  # noqa: E402

from sayso import config  # noqa: E402
from sayso.config import RefineCfg  # noqa: E402
from sayso.pipeline import finalize  # noqa: E402
from sayso.refine.basic import BasicRefiner  # noqa: E402
from sayso.refine.base import GUARDRAIL_REASONS  # noqa: E402
from sayso.refine.guards import guard_reply, number_changed  # noqa: E402
from sayso.textstats import is_short_and_clean  # noqa: E402


class Model:
    """Answers from `replies` (or with the text itself), judged as every model's answer is."""
    name = "smart"

    def __init__(self, replies):
        self.replies = replies

    def refine(self, text, mode):
        return guard_reply(text, self.replies.get(text, text), mode, self.name, False)


CHANGED = [
    ("take .5 mg twice a day", "Take 5 mg twice a day."),
    ("take 5 mg twice a day", "Take .5 mg twice a day."),
    ("take 5 mg twice a day", "Take.5 mg twice a day."),        # reads as .5
    ("take this।5 mg twice a day", "Take this.5 mg twice a day."),
    ("take 3.5 mg twice a day", "Take 3 5 mg twice a day."),
    ("take 3.5 mg twice a day", "Take 3. 5 mg twice a day."),
    ("दवाई .५ mg लेना", "दवाई ५ mg लेना।"),
    ("we meet at 5:30 today", "We meet at 5.30 today."),
    ("we meet at 5 30 today", "We meet at 5:30 today."),
    ("it costs 1,000 rupees", "It costs 1 000 rupees."),
    ("it costs 1,000 rupees", "It costs 1.000 rupees."),
    ("it costs 1,00,000 rupees", "It costs 1 00,000 rupees."),
    ("it costs 1,23,45,678 rupees", "It costs 1,23,45 678 rupees."),
    ("it costs 1,23,45,67,890 rupees", "It costs 1 23,45,67,890 rupees."),
    ("the rent is ₹10,000-15,000 a month", "The rent is ₹10,000-15 000 a month."),
    ("it will be 10-15,000 rupees", "It will be 10-15, 000 rupees."),
    ("update to 2.5.1 today", "Update to 2.5 1 today."),
    ("the otp is 4 4 8 2", "The OTP is 4 8 2."),                 # said twice stays twice
    ("take 5 5 mg please", "Take 5 mg please."),
    ("add ⅓ ⅓ cup of oil", "Add ⅓ cup of oil."),
    ("कमरे का कोड ५ ५ ३ १ है", "कमरे का कोड ५ ३ १ है।"),
    ("the otp is four four eight two", "The OTP is four eight two."),
    ("dial one one two from any phone", "Dial one two from any phone."),
    ("the code is twenty twenty five", "The code is twenty five."),
    ("the code is twenty-five twenty-five", "The code is twenty-five."),
    ("ओटीपी चार चार आठ दो है", "ओटीपी चार आठ दो है।"),
    ("मेरा नंबर नब्बे नब्बे सत्रह है", "मेरा नंबर नब्बे सत्रह है।"),
    ("mera number pachas pachas das hai", "Mera number pachas das hai."),
    ("ओटीपी फोर फोर एट टू है", "ओटीपी फोर एट टू है।"),
    ("open .env and .gitignore", "Open env and .gitignore."),
    ("open the .env.old file", "Open the .env old file."),
    ("open .env now", "Open.env now."),
    ("open .config now", "Open config now."),
    ("we need a .net developer", "We need a.net developer."),
    ("we need a .net developer", "We need a net developer."),
    ("write to example .com today", "Write to example com today."),
    ("write to example.com today", "Write to example com today."),
    ("run ../src/build now", "Run ./src/build now."),
    ("list the files in ../.. now", "List the files in ../ now."),
    ("run ./build.sh now", "Run /build.sh now."),
    ("अब ../सूची.txt खोलो", "अब ../सूची txt खोलो।"),
]
# In formal mode a number of one or two words may change (see the limits below).
CHANGED_CLEAN = [
    ("room five five is free", "Room five is free."),
    ("the code is A A 4 7 B", "The code is A 4 7 B."),
    ("the code is four seven B B", "The code is four seven B."),
    ("कोड ए ए चार सात है", "कोड ए चार सात है।"),
    ("दोनों को आधा आधा चम्मच देना है", "दोनों को आधा चम्मच देना है।"),
    ("give both of them half half a spoon", "Give both of them half a spoon."),
    ("आलू पाव पाव किलो ले आना", "आलू पाव किलो ले आना।"),
    ("add quarter quarter spoon of salt", "Add quarter spoon of salt."),
    ("दोनों को डेढ डेढ गोली देनी है", "दोनों को डेढ गोली देनी है।"),            # no nukta
    # The price: some number words are also ordinary ones, said twice by a slip.
    ("do do we have time", "Do we have time?"),
    ("the one one we saw", "The one we saw."),
]
FRACTIONS = "¼½¾⅐⅑⅒⅓⅔⅕⅖⅗⅘⅙⅚⅛⅜⅝⅞⅟↉"      # all that Unicode has
# In formal mode the words may change, so no other check sees these.
CHANGED_FORMAL = [
    *[(f"it was {sign}5 yesterday", "It was 5 yesterday.") for sign in "-+\u2013\u2212₹$€£"],
    *[(f"it was 5{mark}30 yesterday", "It was 5 30 yesterday.") for mark in ".:/-\u2013\u2014"],
    ("it was \u20145 yesterday", "It was 5 yesterday."),            # a long dash as a minus sign
    ("so only .5% of them saw it", "Only .5 of them saw it."),
    ("it was -5% yesterday", "It was --5% yesterday."),
    ("it was -5% yesterday", "It was -5%% yesterday."),
    ("it costs ₹.50 only", "It costs ₹50."),
    ("room 5 and then room 6", "Rooms 6 and 5."),
    ("call 12345 67890 please", "Call 12345 67891."),
    # A code or an amount read out: three number words or more in a row.
    ("my number is nine eight seven six five", "My number is nine eight seven five."),
    ("my number is nine eight seven six five", "My number is nine eight seven five six."),
    ("my number is nine eight seven six five", "My number is nine eight seven six four."),
    ("it costs one hundred and twenty five rupees", "It costs one hundred and thirty-five rupees."),
    ("it cost five million two hundred rupees", "It cost five million three hundred rupees."),
    ("it cost five lacs two hundred rupees", "It cost six lacs two hundred rupees."),
    ("दो सौ पचास रुपये देने हैं", "दो सौ साठ रुपये देने हैं।"),
    ("take three point five mg", "Take thirty five mg."),
    ("take three point five mg", "Take three five mg."),
    ("साढ़े पाँच सौ रुपये देने हैं", "पाँच सौ रुपये देने हैं।"),
    ("it costs one and a half lakh", "It costs two and a half lakh."),
    ("it costs two and a quarter crore", "It costs one and a quarter crore."),
    ("ghar do karod bees lakh ka hai", "Ghar teen karod bees lakh ka hai."),
    ("kul teen hazar do sau hue", "Kul chaar hazar do sau hue."),
    ("मेरा नंबर नाइन एट सेवन सिक्स फाइव है", "मेरा नंबर नाइन एट सेवन सिक्स फोर है।"),
    ("तो कुल पाँच करोड दो लाख रुपये हुए ठीक है", "कुल छह करोड दो लाख रुपये हुए।"),
    ("the pin is four four eight two and the code is nine one one five",
     "The pin is nine one one five and the code is four four eight two."),
    # A sign right after a number, and a fraction sign.
    ("we need 10+ people", "We need 10 people."),
    *[(f"add 1{part} cups of milk", "Add 1 cup of milk.") for part in FRACTIONS],
    *[(f"add {part} cup of milk", "Add a cup of milk.") for part in FRACTIONS],
    ("take ⅓ cup of oil", "Take ⅔ cup of oil."),
    ("the flat is 1½ lakh okay", "The flat is 1½ crore."),
    ("कीमत ¾ लाख है", "कीमत ¾ करोड़ है।"),
    ("it is minus ½ degree outside", "It is ½ degree outside."),
    ("पौने ½ कप दूध डालो", "½ कप दूध डालो।"),
    # A word that belongs to a number in digits.
    ("so take point 5 mg twice a day", "Take 5 mg twice a day."),
    ("so it is minus 5 degrees outside", "It is 5 degrees outside."),
    ("the budget is 5 lakh", "The budget is 5 crore."),
    ("we need 15k by monday", "We need 15 by Monday."),
    ("घर २.५ करोड़ का है", "घर २.५ लाख का है।"),
    ("हम साढ़े 5 बजे मिलते हैं", "हम 5 बजे मिलेंगे।"),
]


@pytest.mark.parametrize("mode, heard, reply",
                         [("clean", *row) for row in CHANGED + CHANGED_CLEAN]
                         + [("formal", *row) for row in CHANGED + CHANGED_FORMAL])
def test_an_answer_that_changes_a_number_or_a_dot_name_is_rejected(mode, heard, reply):
    result = guard_reply(heard, reply, mode, "smart", False)
    assert (result.used_fallback, result.reason, result.text) == (True, "number_changed", heard)


GOOD = [
    # The mark before the number, or after the name, is not part of it.
    ("take this।-5 mg twice a day", "Take this. -5 mg twice a day."),
    ("take this।-.5 mg twice a day", "Take this. -.5 mg twice a day."),
    ("take this।-५ mg twice a day", "Take this. -५ mg twice a day."),
    ("take this।+91 12345 67890 twice", "Take this. +91 12345 67890 twice."),
    ("he said ./build.sh", 'He said "./build.sh".'),
    ("the value ./build.sh is fine", "The value (./build.sh) is fine."),
    ("he said ../src", 'He said "../src".'),
    ("the value ../src is fine", "The value (../src) is fine."),
    ("he said ../..", "He said ../..."),
    ("he said ../", "He said ../."),
    # What a clean-up does around a number.
    ("um take .5 mg twice a day", "Take .5 mg twice a day."),
    ("only .5% of them saw it", "Only .5% of them saw it."),
    ("version 1.2 is out and 1.3 is next", "Version 1.2 is out, and 1.3 is next."),
    ("count 1,2,3 and go", "Count 1, 2, 3 and go."),
    ("count 10,20,30 and go", "Count 10, 20, 30 and go."),
    ("on march 25,2026 we open", "On March 25, 2026 we open."),
    ("um it costs 1,23,45,678 rupees", "It costs 1,23,45,678 rupees."),
    ("the code is four four um eight two", "The code is four four eight two."),
    ("um कोड A A 4 7 B है", "कोड A A 4 7 B है।"),
    ("i i think we need 5 more", "I think we need 5 more."),
    ("i think i think we need 5 more", "I think we need 5 more."),
    ("i i do not know what to say", "I do not know what to say."),
    ("it is a a 10 minute walk", "It is a 10 minute walk."),
    ("i'm i'm 5 minutes away", "I'm 5 minutes away."),
    ("it is is one of the best", "It is one of the best."),
    ("the code is is four seven", "The code is four seven."),
    ("we need 10+ people for 1½ hours", "We need 10+ people for 1½ hours."),
    ("the total is 5 .", "The total is 5."),
    ("we need 5. then we go", "We need 5. Then we go."),
    ("we need 5.then we go", "We need 5. Then we go."),
    ("wait...5 minutes more", "Wait... 5 minutes more."),
    ("wait...then 5 more", "Wait... Then 5 more."),
    ("ok.then 5 more", "Ok. Then 5 more."),
    ("ok .Then 5 more", "Ok. Then 5 more."),
    ("covid-19 cases are up 5%", "COVID-19 cases are up 5%."),
    ("pay +91 12345 67890 and rs. 1,250", "Pay +91 12345 67890 and Rs. 1,250."),
    ("open .env and .gitignore", "Open .env and .gitignore."),
    # A capital does not count, as in any other word, nor does a stray space in a web address.
    ("save it as a .pdf file", "Save it as a .PDF file."),
    ("we use .net here", "We use .NET here."),
    *[(f"write to example {end} today", f"Write to example{end.lower()} today.")
      for end in (".com", ".COM", ".co.in", ".org", ".io")],
    ("we are done.come at 5 today", "We are done. Come at 5 today."),
    ("we are done.in 5 minutes we go", "We are done. In 5 minutes we go."),
    ("देखो।.env फ़ाइल खोलो", "देखो। .env फ़ाइल खोलो।"),
    ("ठीक है.then 5 बजे", "ठीक है। Then 5 बजे।"),
    ("../\u095eाइल यहाँ है", "../\u092b\u093cाइल यहाँ है।"),    # one spelling of फ़ and the other
    ("कल ५ बजे 1,00,000 रुपये देने हैं", "कल ५ बजे 1,00,000 रुपये देने हैं।"),
    ("उम्म 50% छूट है क्या", "50% छूट है क्या?"),
    ("um kal 5:30 baje milte hain", "Kal 5:30 baje milte hain."),
]
GOOD_FORMAL = [
    ("so basically we need 5,000 more by 10 am okay", "We need 5,000 more by 10 AM."),
    ("so gate-5 is closed now okay", "Gate 5 is closed now."),
    ("wait --5 minutes more", "Wait, 5 minutes more."),
    ("तो मतलब हमें कल ५ बजे तक 2.5 लाख चाहिए", "हमें कल ५ बजे तक 2.5 लाख चाहिए।"),
    ("so at 5:30 two people will come okay", "Two people will come at 5:30."),
    ("so basically do do we have time okay", "Do we have time?"),
    # The same number in words, written another way.
    ("so it is twenty five thousand rupees okay", "It is twenty-five thousand rupees."),
    ("so it is one hundred and twenty five rupees", "It is one hundred twenty-five rupees."),
    ("so it is one hundred twenty five rupees", "It is one hundred and twenty-five rupees."),
    ("so it is five lakhs twenty thousand rupees", "It is five lakh twenty thousand rupees."),
    ("so take three point five mg twice a day okay", "Take three point five mg twice a day."),
    ("तो कमरे दो तीन चार खाली हैं", "कमरे दो, तीन और चार खाली हैं।"),
    ("to kamre do teen chaar khali hain", "Kamre do, teen aur chaar khali hain."),
    ("तो पांच हज़ार दो सौ रुपये बाकी हैं", "पाँच हजार दो सौ रुपये बाकी हैं।"),
    ("तो हम साढे 5 बजे मिलते हैं ठीक है", "हम साढ़े 5 बजे मिलेंगे।"),
    ("तो घर की कीमत 5 करोड है ठीक है", "घर की कीमत 5 करोड़ है।"),
    *[(f"so the total is five {size}s two hundred rupees okay",
       f"The total is five {size} two hundred rupees.")
      for size in ("hundred", "thousand", "lac", "million", "billion")],
    *[(f"so add 1{part} cups of milk okay", f"Add 1{part} cups of milk.") for part in FRACTIONS],
    ("so we need 5 um lakh by monday okay", "We need 5 lakh by Monday."),
    ("so the flat is 1½ lakhs okay", "The flat is 1½ lakh."),
    ("तो कीमत ¾ करोड है ठीक है", "कीमत ¾ करोड़ है।"),
    ("so it is minus ½ degree outside okay", "It is minus ½ degree outside."),
    ("तो माइनस ½ डिग्री है ठीक है", "माइनस ½ डिग्री है।"),
    ("so there are 5 kids okay", "There are 5 children."),
    ("तो मतलब 5 हज़ार और साढ़े 5 बजे ठीक है", "5 हजार और साढ़े 5 बजे।"),
    ("so say example dot com okay", "Say example.com."),
    ("so we appoint 5 people okay", "We hire 5 people."),
    ("so at this point we have 5 people okay", "We have 5 people now."),
    ("so 5+5 is 10 okay", "5 + 5 is 10."),
]


@pytest.mark.parametrize("mode, heard, reply",
                         [("clean", *row) for row in GOOD]
                         + [("formal", *row) for row in GOOD + GOOD_FORMAL])
def test_a_good_answer_with_a_number_is_pasted(mode, heard, reply):
    result = guard_reply(heard, reply, mode, "smart", False)
    assert (result.used_fallback, result.text) == (False, reply)


# In formal, one row for each meaning, in its spellings. The empty one has no such word.
AFTER = [["k", "thousand", "हज़ार", "हजार", "hazaar", "hazar"],
         ["lakh", "lakhs", "lac", "lacs", "लाख"],
         ["crore", "crores", "karod", "करोड़"], ["hundred", "सौ", "sau"], ["million"],
         ["billion", "अरब"], ["and a half", "and half"], [""]]
BEFORE = [["साढ़े", "saadhe", "sadhe"], ["सवा", "sava"], ["पौने", "paune"],
          ["point", "पॉइंट", "पॉइन्ट", "प्वाइंट", "दशमलव"], ["minus", "माइनस"], [""]]


@pytest.mark.parametrize("number", ["5", "५", "1½", *FRACTIONS])
@pytest.mark.parametrize("line, meanings", [("it was N {} only", AFTER), ("it was {} N only", BEFORE)],
                         ids=["after", "before"])
def test_a_word_that_belongs_to_a_number_in_digits_keeps_its_meaning(line, meanings, number):
    line = line.replace("N", number)
    words = [(meaning, word) for meaning, spellings in enumerate(meanings) for word in spellings]
    for (was, heard), (now, said) in itertools.product(words, words):
        changed = number_changed("formal", line.format(heard), line.format(said))
        assert changed == (was != now), (heard, said)


@pytest.mark.parametrize("word", ["point", "half", "quarter", "पॉइंट", "पॉइन्ट", "प्वाइंट", "दशमलव",
                                  "साढ़े", "साढे", "सवा", "पौने", "डेढ़", "ढाई", "saadhe", "sadhe",
                                  "sava", "paune", "dedh", "dhai"])
def test_a_point_and_a_part_count_in_a_number_that_is_read_out(word):
    assert number_changed("formal", f"लगभग {word} पाँच सौ रुपये", "लगभग पाँच सौ रुपये")


@pytest.mark.parametrize("mode, heard, reply", [
    ("clean", "it is 5 ,600 rupees", "It is 5 600 rupees."),
    ("formal", "it is 5 ,600 rupees", "It is 5 600 rupees."),
    ("clean", "we meet in room A A 4", "We meet in room A 4."),
    ("clean", "कोड बी बी चार सात है", "कोड बी चार सात है।"),
    ("clean", "put a dozen dozen eggs in both boxes", "Put a dozen eggs in both boxes."),
    ("clean", "number das saath saath pachas hai", "Number das saath pachas hai."),   # 10 60 60 50
    ("formal", "so give him two tablets okay", "Give him three tablets."),
    ("formal", "so we owe five hundred rupees okay", "We owe nine hundred rupees."),
    ("formal", "so meet me at 5 pm okay", "Meet me at 5 AM."),
])
def test_a_change_that_is_a_known_limit_goes_unnoticed(mode, heard, reply):
    assert not guard_reply(heard, reply, mode, "smart", False).used_fallback


@pytest.mark.parametrize("mode", ["hindi", "english"])
def test_a_mode_that_rewrites_the_words_may_write_a_number_its_own_way(mode):
    assert not guard_reply("5 30 ko milte hain", "5:30 पर मिलते हैं", mode, "smart", False).used_fallback


@pytest.mark.parametrize("mode, reply, reason", [
    ("clean", "Take 6 mg of it every day.", "word_drift"),
    ("formal", "Take 6 mg of it every day, as the doctor who saw you last week has said.", "length_ratio"),
    ("formal", "हर दिन 6 मिलीग्राम लीजिए।", "script_flip"),
])
def test_the_number_check_is_the_last_one(mode, reply, reason):
    heard = "take 5 mg of it every day"
    assert number_changed(mode, heard, reply)
    assert guard_reply(heard, reply, mode, "smart", False).reason == reason
    assert {reason, "number_changed"} < GUARDRAIL_REASONS


@pytest.mark.parametrize("heard, reply", [("the otp is 4 4 8 2", "The OTP is 4 8 2."),
                                          ("the otp is four four eight two", "The OTP is four eight two."),
                                          ("room 5 then room 6", "Room 6 then room 5.")])
def test_the_looser_word_check_does_not_loosen_this_one(heard, reply):
    result = guard_reply(heard, reply, "clean", "smart", False, strict_word_guard=False)
    assert (result.reason, result.text) == ("number_changed", heard)


def test_an_answer_that_says_the_line_twice_is_checked_as_one():
    result = guard_reply("take 5 mg", "Take 5 mg. Take 5 mg.", "clean", "smart", False)
    assert (result.used_fallback, result.text) == (False, "Take 5 mg.")


@pytest.fixture
def server():
    fake = Fake()
    yield fake
    fake.close()


@pytest.mark.parametrize("tier, mode", [("smart", "clean"), ("openai", "clean"),
                                        ("openai", "formal")])
def test_every_tier_that_asks_a_model_checks_the_answer(tier, mode, server):
    def pasted(reply):
        server.content = reply
        model = {"smart": lambda: smart_tier(FakeLlama(reply)),
                 "openai": lambda: openai_tier(server)}[tier]()
        fin = finalize("um the otp is 4 4 8 2 and take .5 mg twice a day",
                       RefineCfg(backend=tier, mode=mode), model)
        return fin.text, fin.reason

    good = "The OTP is 4 4 8 2 and take .5 mg twice a day."
    assert pasted(good) == (good, "")
    assert pasted("The OTP is 4 8 2 and take .5 mg twice a day.") == (
        "The otp is 4 4 8 2 and take .5 mg twice a day.", "number_changed")


@pytest.mark.parametrize("text", ["-" * 20_000 + "x", "1" + ",22" * 10_000, "." * 20_000],
                         ids=["signs", "groups", "full stops"])
def test_a_long_run_of_marks_does_not_hold_up_the_paste(text):
    start = time.perf_counter()
    assert not number_changed("clean", text, text)
    assert time.perf_counter() - start < 1


def test_the_basic_clean_up_is_pasted_instead_with_the_number_as_heard():
    heard = "um the otp is 4 4 8 2 and take .5 mg twice a day"
    model = Model({heard: "The OTP is 4 8 2 and take .5 mg twice a day."})
    fin = finalize(heard, RefineCfg(backend="smart"), model)
    assert fin.text == "The otp is 4 4 8 2 and take .5 mg twice a day."
    assert (fin.reason, fin.fallback_basic) == ("number_changed", True)


LINES = script.LINES.read_text(encoding="utf-8").splitlines()
# A number with a decimal point, a comma, a minus or a percent sign.
MARKED = re.compile(r"(?<!\S)-?[₹$]?\.\d|(?<!\S)-\d|\d[.,]\d|%")


def test_the_made_up_lines_are_ones_a_model_is_asked_about():
    assert len(LINES) == len(set(LINES)) == 150
    marked = [line for line in LINES if MARKED.search(line)]
    assert len(marked) >= 75
    skip = RefineCfg().skip_short_words
    assert [line for line in LINES if is_short_and_clean(line, skip)] == []


def test_no_made_up_number_can_be_somebodys_mobile():
    # In India those start with 6, 7, 8 or 9.
    assert [line for line in LINES if re.search(r"(?<!\d)[6-9६-९]\d{4}[ -]?\d{5}(?!\d)", line)] == []


@pytest.mark.parametrize("mode", ["clean", "formal"])
def test_the_check_accepts_the_basic_clean_up_of_every_made_up_line(mode):
    basic = BasicRefiner()
    model = Model({line: basic.refine(line, "clean").text for line in LINES})
    assert [line for line in LINES if model.refine(line, mode).used_fallback] == []


def test_the_script_prints_counts_and_shows_lines_only_when_asked(tmp_path, monkeypatch, capsys):
    lines = tmp_path / "lines.txt"
    lines.write_text("take .5 mg\n\nroom 7 is free\ncall Meera at 5\nopen .env\n", encoding="utf-8")

    class Half(Model):
        def refine(self, text, mode):
            if text == "open .env":
                return guard_reply(text, "", mode, self.name, False)
            return super().refine(text, mode)

    model = Half({"take .5 mg": "Take 5 mg.", "call Meera at 5": "Call at 5."})
    monkeypatch.setattr(script, "make_refiner", lambda cfg: model)
    argv = [str(lines), "--set", "refine.backend=smart"]
    assert script.main(argv) == 0
    out = capsys.readouterr().out
    assert [line.split(":")[1].split()[0] for line in out.splitlines()] == ["4", "1", "1", "1", "1"]
    assert "(empty 1)" in out
    assert out.startswith("lines (refine.backend=smart, refine.mode=clean): 4\n")
    assert not any(word in out for word in ("mg", "Meera", "room", "env"))
    assert script.main([*argv, "--show"]) == 0
    assert capsys.readouterr().out == out + "    take .5 mg -> Take 5 mg.\n"


def test_the_script_reads_no_settings_file_and_asks_in_the_mode_it_is_given(tmp_path, monkeypatch, capsys):
    real = tmp_path / "config.toml"
    real.write_text('[refine]\nmode = "english"\n', encoding="utf-8")
    monkeypatch.setattr(config, "DEFAULT_CONFIG_PATH", real)
    lines = tmp_path / "lines.txt"
    lines.write_text("take .5 mg\n", encoding="utf-8")
    modes = []

    class Asked(Model):
        def refine(self, text, mode):
            modes.append(mode)
            return super().refine(text, mode)

    monkeypatch.setattr(script, "make_refiner", lambda cfg: Asked({}))
    argv = [str(lines), "--set", "refine.backend=smart"]
    assert script.main(argv) == script.main([*argv, "--set", "refine.mode=formal"]) == 0
    assert modes == ["clean", "formal"]


def test_the_script_fails_when_no_line_got_an_answer(tmp_path, monkeypatch, capsys):
    lines = tmp_path / "lines.txt"
    lines.write_text("take .5 mg\n", encoding="utf-8")
    monkeypatch.setattr(script, "make_refiner", lambda cfg: Model({"take .5 mg": ""}))
    assert script.main([str(lines), "--set", "refine.backend=smart"]) == 1


@pytest.mark.parametrize("tier", [[], ["--set", "refine.backend=none"],
                                  ["--set", "refine.backend=smart", "--set", "refine.strength=off"]])
def test_the_script_asks_for_a_tier_with_a_model(tier, capsys):
    with pytest.raises(SystemExit):
        script.main(tier)
    assert "refine.backend" in capsys.readouterr().err
