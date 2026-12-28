"""A Dictionary word in English letters is the same word in Hindi ones: with "Sagar" listed, सागर
comes out as Sagar (names.py, roman/sound.py), and an everyday word that sounds like a name stays
(roman/everyday.py). Every person, place and sentence here is made up.

The fixtures in tests/fixtures/both_scripts: `names.txt` has about 1,100 names, `everyday.txt` more
than 300 everyday sentences, `heard.tsv` names with a spelling the speech model may write."""
import json
import time
from datetime import date
from pathlib import Path

import pytest
from fakes import FakeRefiner, FakeTranscriber, build

from sayso import cli, config
from sayso.app.home import dictionary as dic
from sayso.app.home.history_view import read_dictations
from sayso.app.home.text import CLEAN_UP_CHANGED, CLEAN_UP_REMOVED
from sayso.config import RefineCfg
from sayso.names import NameCorrector
from sayso.pipeline import SKIP_SHORT_CLEAN, finalize
from sayso.refine.basic import BasicRefiner
from sayso.refine.none import NoneRefiner
from sayso.roman import convert, everyday, sound
from sayso.stt.base import Transcript
from sayso.vocabulary import SEED_ENTRIES, SEED_HEADER, parse_vocabulary

FIXTURES = Path(__file__).parent / "fixtures"
NAMES = (FIXTURES / "both_scripts" / "names.txt").read_text(encoding="utf-8").split()
EVERYDAY = (FIXTURES / "both_scripts" / "everyday.txt").read_text(encoding="utf-8").splitlines()


@pytest.fixture
def dictionary(tmp_path):
    def make(*lines):
        path = tmp_path / "vocabulary.txt"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return NameCorrector.from_vocabulary(parse_vocabulary(path))
    return make


def same(names, *texts):
    for text in texts:
        assert names.correct(text) == (text, 0)


# ---- the rule ---------------------------------------------------------------------------------

@pytest.mark.parametrize("word, heard, written", [
    ("Sagar", "सागर को call करो", "Sagar को call करो"),
    ("Meera", "कल मीरा आएगी।", "कल Meera आएगी।"),
    ("Neeraj", "नीरज, सुनो", "Neeraj, सुनो"),
    ("Farhan", "फ़रहान और फरहान", "Farhan और Farhan"),
    ("Chhaya Sen", "छाया सेन से पूछो", "Chhaya Sen से पूछो"),
    # Spellings of one sound: x and ksh, a last y, सिंह.
    ("Saxena", "सक्सेना का फोन", "Saxena का फोन"),
    ("Dixit", "दीक्षित का फोन", "Dixit का फोन"),
    ("Reddy", "रेड्डी का फोन", "Reddy का फोन"),
    ("Harpreet Singh", "हरप्रीत सिंह का फोन", "Harpreet Singh का फोन"),
    # A vowel that Hindi doesn't write is in the name or not.
    ("Hadapsar", "हडपसर में घर", "Hadapsar में घर"),
    ("Jignesh", "जिगनेश या जिग्नेश", "Jignesh या Jignesh"),
    ("Koramangala", "कोरमंगला चलो", "Koramangala चलो"),
    # One name in two or three pieces.
    ("Rampur", "राम पुर जाना है", "Rampur जाना है"),
    ("Harpreet", "हर प्रीत से मिलो", "Harpreet से मिलो"),
    ("Gurugram", "गुरु ग्राम ऑफिस", "गुरु ग्राम ऑफिस"),   # two everyday words
    ("Indiranagar", "इंदि रान गर ऑफिस", "Indiranagar ऑफिस"),
    ("Koramangala", "कोर मंगला चलो", "Koramangala चलो"),
    # The Dictionary's own spelling, whatever it is, and a word that is no name.
    ("KaVya", "काव्या ऐप खोलो", "KaVya ऐप खोलो"),
    ("OTP", "ओटीपी भेजो", "OTP भेजो"),
    ("sprint", "स्प्रिंट कब है", "sprint कब है"),
])
def test_a_word_in_english_letters_is_the_same_word_in_hindi_ones(dictionary, word, heard, written):
    changed = word.split()[0] in written
    text, count = dictionary(word).correct(heard)
    assert text == written and (count > 0) == changed


@pytest.mark.parametrize("name, heard", [
    # Spellings of one sound.
    ("Pandey", "पांडे"), ("Pandey", "पांडेय"), ("Dubey", "दुबे"), ("Rao", "राव"), ("Jaisingh", "जयसिंह"), ("Iqbal", "इक़बाल"),
    # What only a name may be written as.
    ("Karthik", "कार्तिक"), ("Geetha", "गीता"), ("Jyothi", "ज्योति"), ("Latha", "लता"),
    ("Jaideep", "जयदीप"), ("Udaipur", "उदयपुर"), ("Sourav", "सौरव"), ("Choudhary", "चौधरी"),
    ("Rahman", "रहमान"), ("Rehman", "रहमान"), ("Ahmad", "अहमद"), ("Sonia", "सोनिया"), ("Soniya", "सोनिया"),
    ("Srinivas", "श्रीनिवास"), ("Sridhar", "श्रीधर"), ("Omkar", "ओंकार"),
    # The last a that Hindi doesn't write is said after two consonants.
    ("Ramachandra", "रामचंद्र"), ("Raghavendra", "राघवेंद्र"), ("Balachandra", "बालचंद्र"),
    # An a may be missing inside, from three consonants on, and not beside a vowel or a y.
    ("Kamala", "कमला"), ("Priyadarshini", "प्रियदर्शिनी"), ("Makarand", "मकरंद"), ("Snehlata", "स्नेहलता"),
    # Pieces, a hyphen, and a title with its full stop.
    ("Rammohan", "राम मोहन"), ("Indiranagar", "इंदिरा नगर"), ("Al-Amin", "अल अमीन"), ("Abdul-Rahim", "अब्दुल रहीम"), ("Mas'ood", "मसूद"),
    ("Dr. Mehta", "डॉ मेहता"), ("Dr. Mehta", "डॉ. मेहता"), ("Dr Mehta", "डॉ. मेहता"), ("Hadapasath", "हडपसत")])
def test_spellings_of_one_sound(dictionary, name, heard):
    assert dictionary(name).correct(f"कल {heard} में मिला") == (f"कल {name} में मिला", 1)


@pytest.mark.parametrize("name, text", [
    ("Parth", "इस पार्ट में"), ("Seth", "अलार्म सेट करो"), ("Thakkar", "टक्कर हो गई"), ("Soumya", "सौम्य स्वभाव"),
    ("Rath", "रात बीत गई"), ("Hadapasath", "हडपसट गाँव"), ("Mukhar", "मुखर्जी आए"),
    ("Kavya Seva Kendra Rampur", "काव्या सेवा केंद्र रामपुर")])
def test_another_sound_or_too_many_words(dictionary, name, text):
    """A th may be a त, but no ट. A name has three words at most."""
    same(dictionary(name), text)


def test_two_people_whose_names_only_a_name_may_share(dictionary):
    """कार्तिक is spelled like Kartik, so it is not Karthik when both are listed."""
    assert dictionary("Karthik", "Kartik").correct("कार्तिक आया") == ("Kartik आया", 1)
    assert dictionary("Kartik", "Karthik").correct("कार्तिक आया") == ("Kartik आया", 1)
    assert dictionary("Srithan").correct("श्रितन आया") == ("Srithan आया", 1)
    same(dictionary("Srithan", "Shrithan"), "श्रितन आया")          # neither is spelled like it: which one?


@pytest.mark.parametrize("name, heard", [
    ("KPI", "केपीआई"), ("KPI", "के पी आई"), ("GST", "जी एस टी"), ("AI", "ए आई"), ("AC", "एसी"), ("JP", "जेपी"),
    ("ACB", "एसीबी"), ("SCB", "एससीबी"), ("KYC", "केवायसी"),
    ("ABCDEF", "ए बी सी डी ई एफ"), ("QRXYZ", "क्यूआरएक्सवाईजेड"), ("GHKLMNO", "जीएचकेएलएमएनओ"), ("UVW", "यूवीडब्ल्यू"),
    ("UVW", "यूवीडब्लू"), ("SAGAR", "सागर"), ("KAVYA Labs", "काव्या लैब्स"), ("GST Team", "जीएसटी टीम")])
def test_an_abbreviation_is_the_names_of_its_letters(dictionary, name, heard):
    assert dictionary(name).correct(f"कल {heard} में देखा") == (f"कल {name} में देखा", 1)


@pytest.mark.parametrize("name, text", [
    ("PI", "चाय पी आई"), ("GI", "माता जी आई थीं"), ("CT", "सीटी बजाओ"), ("DD", "दीदी आई"), ("KG", "घर के जी"),
    ("AG", "ए जी सुनो"), ("RAVI", "रवि आया"), ("GST", "जी, एस टी"), ("S", "एस आया")])
def test_letters_that_are_words(dictionary, name, text):
    same(dictionary(name), text)


def test_the_longest_name_wins(dictionary):
    names = dictionary("Sagar", "Sagar Gupta", "Ram", "Rampur")
    assert names.correct("सागर गुप्ता और सागर") == ("Sagar Gupta और Sagar", 2)
    assert names.correct("राम पुर में राम") == ("Rampur में Ram", 2)
    assert dictionary("GS", "GST").correct("जी एस टी भरो") == ("GST भरो", 1)


def test_a_short_name_needs_the_same_sound(dictionary):
    """With fewer than three consonants too little is left to tell words apart."""
    same(dictionary("Tri"), "तरी वाली सब्ज़ी")
    assert dictionary("Karan").correct("करण आया") == ("Karan आया", 1)


@pytest.mark.parametrize("name, word", [
    ("Sharat", "शर्त"), ("Varad", "वार्ड"), ("Samrat", "स्मार्ट"), ("Sampat", "समाप्त"), ("Karam", "क्रम"),
    ("Ratan", "रत्न"), ("Tarak", "ट्रैक"), ("Bahl", "बहाल"), ("Padhye", "पढ़ाए")])
def test_a_half_letter_has_no_vowel_and_a_written_one_is_said(dictionary, name, word):
    """The names differ from these words only in an a, but Hindi says there is none, or that there
    is one: they stay without the list of everyday words too."""
    form = sound.sound(sound.Heard(word).roman)
    assert sound.bare(form) == sound.bare(sound.of_name(name))
    assert not sound.may_be(word, sound.of_name(name)) and form != sound.of_name(name)
    same(dictionary(name), f"कल {word} है")


def test_two_names_with_one_sound_stay_as_heard(dictionary):
    same(dictionary("Meera", "Mira"), "मीरा आई")
    same(dictionary("Hadapasar", "Hadpsar"), "हडपसर")
    # A name that is exactly the word comes before one that only may be.
    assert dictionary("Jignesh", "Jiganesh").correct("जिगनेश") == ("Jignesh", 1)


def test_two_names_with_one_sound_are_reported(tmp_path, capsys):
    path = tmp_path / "vocabulary.txt"
    path.write_text("Meera\nSagar\nMira\nMiira\n", encoding="utf-8")
    assert cli.main(["vocab", "--check", "--config", str(tmp_path / "none.toml"),
                     "--set", f"stt.vocabulary_path={path}"]) == 0
    warned = [line for line in capsys.readouterr().err.splitlines() if "sounds the same" in line]
    assert len(warned) == 2 and "Mira" in warned[0] and "Meera" in warned[0]
    assert "Miira sounds the same as two others" in warned[1]


# ---- the guard --------------------------------------------------------------------------------

@pytest.mark.parametrize("name, sentence", [
    ("Rahi", "वो आ रही है"), ("Rakha", "फाइल वहाँ रखा था"), ("Bacche", "बच्चे सो गए"), ("Phool", "फूल खिले हैं"),
    ("Khushi", "मुझे बहुत खुशी हुई"), ("Asha", "आशा है सब ठीक होगा"), ("Pooja", "घर में पूजा है"),
    ("Shanti", "शांति से बैठो"), ("Sapna", "यह मेरा सपना है"), ("Seema", "सीमा पार मत करो"), ("Vikas", "गाँव का विकास"),
    ("Karan", "इस कारण देर हुई"), ("Das", "दस लोग आए"), ("Khanna", "खाना खा लो"), ("Jay", "जय हो"),
    ("Suraj", "सूरज निकला"), ("Bill", "बिल भर दो"), ("Ruchi", "मेरी रुचि नहीं है"), ("Kadam", "अगला कदम"), ("Rakhi", "राखी कब है"),
    ("Thane", "पुलिस थाने में है"), ("Mistry", "मिस्त्री कल आएगा"), ("Dange", "शहर में दंगे हुए"), ("Shamil", "मुझे भी शामिल करो"),
    ("Surya", "सूर्य निकल आया"), ("Zaheer", "ज़ाहिर है वो नहीं आएगा"), ("Bhat", "दाल भात बना है"), ("Shobha", "यह शोभा नहीं देता"),
    ("Kai", "वहाँ कई लोग थे"), ("Sanket", "यही संकेत है"), ("Vidhi", "बनाने की विधि"), ("Suhana", "मौसम सुहाना है")])
def test_an_everyday_word_stays_when_a_name_sounds_like_it(dictionary, name, sentence):
    names = dictionary(name)
    same(names, sentence)
    word = next(w for w in sentence.split() if sound.sound(sound.Heard(w).roman) == sound.of_name(name))
    assert names.correct(f"{word} जी आए") == (f"{name} ji आए", 1)      # जी shows that it's a person


@pytest.mark.parametrize("name, sentence", [
    ("Raj", "यह राज़ किसी को मत बताना"), ("Joya", "ज़ोया आई")])
def test_a_written_z_is_not_a_j(dictionary, name, sentence):
    same(dictionary(name), sentence)


@pytest.mark.parametrize("name, sentence", [
    ("Kritika", "कृति का फोन आया"), ("Manisha", "मनीष आ गया"), ("Ankita", "अंकित आ गया"), ("Deepa", "दीप आ रहा है"),
    ("Sonika", "सोनी का घर"), ("Ramya", "राम या श्याम"), ("Karna", "कर ना यार"), ("Pranav", "पर नव वर्ष"),
    ("Kamini", "राम का मिनी ट्रक"), ("Shrikant", "श्री कांत आए"), ("Manjeet", "मन जीत लिया"), ("Ramlal", "राम लाल शर्ट में था"), ("Lele", "यह ले ले"),
    ("Haan", "हाँ जी आता हूँ"), ("Na", "ना जी ना"), ("Bharat", "भा रत का नक्शा")])
def test_ordinary_words_are_not_the_pieces_of_a_name(dictionary, name, sentence):
    same(dictionary(name), sentence)


PHRASES = {
    "Hardik/हार्दिक": (
        "जन्मदिन की हार्दिक शुभकामनाएँ", "हार्दिक शुभकामनाएं", "हार्दिक शुभकामनायें", "हार्दिक शुभ कामनाएँ",
        "हार्दीक शुभकामनाएँ", "हार्दिक शुभकामनाओं के साथ", "हार्दिक बधाई हो", "हार्दिक हार्दिक बधाइयाँ",
        "आपका हार्दिक स्वागत है", "हार्दिक आभार", "हार्दिक धन्यवाद", "हार्दिक अभिनंदन", "शादी का हार्दिक निमंत्रण",
        # However it goes on, a wish is "… की हार्दिक".
        "जन्मदिन की हार्दिक, शुभकामनाएँ", "दिवाली की हार्दिक\nशुभकामनाएँ", "ईद की हार्दिक wishes",
        "नए साल की हार्दिक एवं ढेरों शुभकामनाएँ", "शादी की हार्दिक मंगलकामनाएँ", "आपको हार्दिक मंगल कामनाएँ",
        "हार्दिक सुभकामनाएं", "हार्दिक सुभ कामनाएं", "हार्दिक शुभकामनाओ सहित", "हर्दिक शुभकामनाएँ",
        "हार्दिक प्रणाम", "हार्दिक श्रद्धांजली", "हार्दिक आशीर्वाद", "मेरी हार्दिक इच्छा है"),
    "Vishal/विशाल": (
        "कल विशाल भंडारा है", "एक विशाल मंदिर बना है", "यह बहुत विशाल है", "विशाल रैली निकली",
        "वहाँ विशाल पेड़ हैं", "सबसे विशाल सभा"),
    "Arpit/अर्पित": (
        "श्रद्धांजलि अर्पित करते हैं", "फूल अर्पित किए गए", "जल अर्पित करके आओ", "पुष्पांजलि अर्पित की"),
    "Archana/अर्चना": ("मंदिर में पूजा अर्चना हुई",),
    "Roshan/रोशन": ("देश का नाम रोशन किया", "तुम नाम रोशन करोगे"),
    "Naman/नमन": ("शहीदों को शत शत नमन",),
    "Sandhya/संध्या": ("दिवाली की पूर्व संध्या पर", "शुभ संध्या"),
    "Nidhi/निधि": ("भविष्य निधि का पैसा",),
    "Gaurav/गौरव": ("यह गौरव की बात है",),
    "Prakash/प्रकाश": ("इस पर प्रकाश डालिए", "प्रकाश पर्व"),
    "Raj/राज": ("यह राज की बात है",),
    "Vijay/विजय": ("विजय दशमी की छुट्टी",),
    "Khan/खान": ("खान पान का ध्यान रखना",),
    "Chahal/चहल": ("बाज़ार में चहल पहल है",),
    "Rachna/रचना": ("कविता की रचना की", "उनकी रचना छपी"),
    "Kiran/किरण": ("सुबह की पहली किरण", "आशा की किरण"),
    "Prabhat/प्रभात": ("शुभ प्रभात",),
    "Akshay/अक्षय": ("अक्षय तृतीया पर",),
    "Deepak/दीपक": ("शाम को दीपक जलाना",),
    "Aslam/असलम": ("अस्सलाम वालेकुम", "असलाम अलैकुम"),
    "Hafiz/हाफ़िज़": ("खुदा हाफ़िज़", "अल्लाह हाफिज"),
    "Prabhu/प्रभु": ("प्रभु की कृपा है", "हे प्रभु"),
    "Ayushman/आयुष्मान": ("आयुष्मान भव",)}


@pytest.mark.parametrize("pair", PHRASES)
def test_a_name_in_a_fixed_phrase_names_nobody(dictionary, pair):
    name, word = pair.split("/")
    names = dictionary(name)
    same(names, *PHRASES[pair])
    for text in ("{} को call करो", "{} कल आएगा", "{} से पूछो", "मेरा नाम {} है", "{} जी आए", "क्या {}, सुनो"):
        assert names.correct(text.format(word)) == (text.format(name).replace(" जी", " ji"), 1)


def test_the_phrases_are_for_names_that_change(dictionary):
    """A row for a word that stays anyway would do nothing, and none may catch what is said of a
    person: "विशाल सा" once kept "विशाल से पूछो" too."""
    for row in everyday.PHRASES.strip().splitlines():
        words, before, after = row.split("|")
        assert before.split() or after.split(), row
        for word in words.split():
            assert not sound.is_everyday(word), word
            name = convert.spell(word).capitalize()
            names = dictionary(name)
            for text in ("{} को call करो", "कल {} से पूछो", "{} ने बताया", "मेरा दोस्त {} आया", "{} का फोन",
                         "{} के घर", "{} की गाड़ी", "{} पर भरोसा है", "और {} भी", "{} कहाँ है", "{} जी आए"):
                assert names.correct(text.format(word))[1] == 1, text.format(word)
    names = dictionary("Arpit")
    assert names.correct("अर्पित की गाड़ी") == ("Arpit की गाड़ी", 1)       # की is no form of करना here
    assert names.correct("फूल, अर्पित। करते हैं") == ("फूल, Arpit। करते हैं", 1)     # only the words right beside it


def test_a_greeting_names_no_person(dictionary):
    names = dictionary("Ram", "Krishna", "Bhim")
    same(names, "जय श्री राम", "राम राम जी", "हे राम", "जय राम जी की", "हरे कृष्णा", "सब को जय भीम")
    assert names.correct("श्री राम आए, राम, राम कहाँ है") == ("श्री Ram आए, Ram, Ram कहाँ है", 3)
    assert names.correct("जय और राम") == ("जय और Ram", 1)
    assert names.correct("जय, राम कहाँ है") == ("जय, Ram कहाँ है", 1)


def test_a_greeting_or_a_festival_of_the_gods_stays_whole(dictionary):
    names = dictionary("Ram", "Siya", "Krishna", "Sai", "Radhe", "Ganesh", "Durga", "Sitaram", "Shyam", "Hari",
                       "Om", "Lakshmi", "Shankar", "Hanuman", "Siyaram", "Leela", "Parshuram", "Vishwakarma",
                       "Mahavir", "Shambhu", "Shivaji", "Mahadev", "Shiv", "Govardhan", "Vandana", "Dev")
    same(names, "जय सिया राम", "ओम साईं राम", "राधे कृष्णा", "श्री राम जय राम जय जय राम", "राम नवमी की छुट्टी",
         "गणेश चतुर्थी कब है", "दुर्गा पूजा में मिलेंगे", "जय सीता राम", "हरि ओम", "राधे राधे", "राधे श्याम", "लक्ष्मी पूजा",
         "भगवान शंकर", "हनुमान जयंती", "राम मंदिर", "जय सियाराम", "राम लीला", "जय परशुराम", "विश्वकर्मा पूजा",
         "महावीर जयंती", "जय शिव शंभू", "जय भवानी जय शिवाजी", "हर हर महादेव", "ओम नमः शिवाय", "राम जन्मभूमि",
         "शिव रात्रि", "गोवर्धन पूजा", "सरस्वती वंदना", "जय शनि देव")


@pytest.mark.parametrize("words, text, written", [
    (["Jay Shah"], "जय शाह आए थे", "Jay Shah आए थे"), (["Shah"], "जय शाह आए थे", "जय Shah आए थे"),
    (["Jay Patel"], "जय पटेल को बुलाओ", "Jay Patel को बुलाओ"), (["Meera"], "हे मीरा, फाइल भेज दो", "हे Meera, फाइल भेज दो"),
    (["Neha"], "हे नेहा, सुनो", "हे Neha, सुनो"), (["Sagar"], "सागर सागर सुनो", "Sagar Sagar सुनो"),
    (["Sitaram"], "सीता राम को बुलाओ", "Sitaram को बुलाओ"), (["Ram"], "राम ने पूजा की", "Ram ने पूजा की"),
    (["Ram Kapoor"], "जय राम कपूर", "जय Ram Kapoor")])
def test_a_person_may_be_greeted(dictionary, words, text, written):
    assert dictionary(*words).correct(text)[0] == written


def test_short_words_in_capitals_are_letters(dictionary):
    """AI is said a, i: ऐ only reads like it, and ईद is no ID. The converter knows एआई."""
    names = dictionary("AI", "ID", "PAN", "RAM", "GATE", "US", "AM", "QA", "IT", "IIT", "GST", "sim")
    same(names, "ऐ जी सुनते हो", "ईद मुबारक", "पान खाओ", "राम ने कहा", "राम जी आए", "गेट खोलो",
         "उस जी", "अम्म कल आना", "क ख ग", "आई जी साहब")
    assert (names.correct("एआई और आईटी, आईआईटी में जीएसटी, नई सिम, आईडी दो")
            == ("AI और IT, IIT में GST, नई sim, ID दो", 6))
    assert dictionary("id", "Gst").correct("ईद पर आईडी और जीएसटी") == ("ईद पर id और Gst", 2)
    assert dictionary("SAGAR", "AI Team").correct("सागर, एआई टीम") == ("SAGAR, AI Team", 2)


def test_a_sound_or_one_letter_is_never_a_name(dictionary):
    names = dictionary("Ai", "Am", "Um", "Ham", "Ka", "Kha", "An", "Kamal")
    same(names, "ऐ जी सुनते हो", "अम्म जी", "उम्म कल आना", "हम्म, ठीक है", "क जी", "क मल", "अं जी")


@pytest.mark.parametrize("word, text", [
    ("Star", "पानी का स्तर"), ("lock", "लोक सभा"), ("mall", "माल भेज दो"), ("Dad", "दाद देनी पड़ेगी"),
    ("fans", "ट्रैफिक में फँस गया"), ("fans", "गाड़ी फंसी है"), ("fail", "आग फैल गई")])
def test_an_everyday_word_is_no_english_word_either(dictionary, word, text):
    same(dictionary(word), text)


def test_a_full_name_of_everyday_words_is_a_name(dictionary):
    names = dictionary("Asha Rani", "subah shaam", "Kal Tak", "Moti Lal")
    assert names.correct("आशा रानी और मोती लाल") == ("Asha Rani और Moti Lal", 2)
    same(names, "आशा है", "रानी आई", "सुबह शाम", "कल तक नहीं आया")    # no capitals; a small word


@pytest.mark.parametrize("text, written", [
    ("खुशी जी आईं", "Khushi ji आईं"),
    ("खुशीजी आईं", "Khushi ji आईं"),
    ("सागर जी, आइए", "Sagar ji, आइए"),
    ("सागरजी आए", "Sagar ji आए"),
    ("सागर ji आए", "Sagar ji आए"),
    ("सागर जी जान से लगा है", "Sagar जी जान से लगा है"),     # an idiom: with all his heart
    ("सागर जी-जान से लगा है", "Sagar जी-जान से लगा है"),
    ("सागरजी जान से लगा है", "सागरजी जान से लगा है"),
    ("खुशी जी भर के मनाई", "खुशी जी भर के मनाई"),
    ("खुशी, जी, हुई", "खुशी, जी, हुई"),
    ("जी सागर", "जी Sagar"),
])
def test_ji_after_a_name(dictionary, text, written):
    assert dictionary("Sagar", "Khushi").correct(text)[0] == written


def test_words_that_end_in_ji_are_not_a_name_with_ji(dictionary):
    same(dictionary("Sab", "Bha", "Maj", "Ener", "Shiva", "Sambha", "Bala", "Neta", "Pun", "Mar"),
         "सब्जी लाओ", "भाजी बनाओ", "एनर्जी कम है", "शिवाजी नगर", "संभाजी आए", "बालाजी का मंदिर",
         "नेताजी आए", "पूंजी लगाओ", "मर्जी तुम्हारी")


@pytest.mark.parametrize("name, word", [
    ("Nana", "नाना"), ("Dada", "दादा"), ("Mama", "मामा"), ("Kaka", "काका"), ("Baba", "बाबा"), ("Babu", "बाबू"),
    ("Pandit", "पंडित"), ("Guru", "गुरु"), ("Mata", "माता")])
def test_ji_makes_no_name_of_the_family(dictionary, name, word):
    same(dictionary(name), f"{word} जी कल आ रहे हैं", f"{word}जी कल आ रहे हैं")


def test_names_that_are_no_everyday_words(dictionary):
    names = dictionary("Rajkumar", "Shivaji", "Kalyan")
    assert names.correct("राजकुमार और शिवाजी कल्याण गए") == ("Rajkumar और Shivaji Kalyan गए", 3)


def test_the_verb_and_word_forms_are_on_the_list():
    for word in ("थाना थाने थानों अनजाना अनजानी बधाई बधाइयाँ बधाइयों योजनाएँ योजनाओं किताबों शर्तें चोटियाँ चोटियों "
                 "मिल मिला मिली मिले मिलना मिलता मिलती मिलकर मिलूँगा मिलेगा मिलेंगे करना करता किया रही रहे रखी रखे बता बताया "
                 "बताऊँगा जाना जाता गई खाती पीता सोना अच्छे अच्छी बड़ी पुराने पहली नौ ग्यारह निन्यानवे सोमवार").split():
        assert sound.is_everyday(word), word
    # Spelled with or without a nukta, ं or ँ.
    for word in ("ज़ोर जोर सब्ज़ी सब्जी पढ़ा पढ़ना हाँ हां पाँच पांच साढ़े").split():
        assert sound.is_everyday(word), word
    # Names nearly every time, though a rule or an old meaning would have them.
    for word in ("सागर किरण ज्योति दीपक दीप प्रकाश विजय कमल राज राम हरि रवि दास गीता सीता रेखा वर्षा संध्या उषा निशा "
                 "पवन आकाश चंदन कोमल गौरव संतोष प्रतिभा स्मृति निधि साधना रचना अंश वंश उदय अमर ममता विद्या सोनी सिया बंटी "
                 "करण मलिक राही अंधेरी मुंबई हिंदी भंडारी हार्दिक विशाल सुहानी तलवार").split():
        assert not sound.is_everyday(word), word


def test_the_everyday_words_of_the_roman_step_are_covered(dictionary):
    """The list the Roman script step is tested with, written before this one and for another reason."""
    words = (FIXTURES / "hindi_script" / "hindi_words.txt").read_text(encoding="utf-8")
    words = [line.split()[0] for line in words.splitlines() if line.strip() and line[0] != "#"]
    names = dictionary(*NAMES)
    assert len(words) > 1000 and {w for w in words if names.correct(w)[1]} == {"पायल", "वैद्य"}   # Payal, Vaidya


# ---- ordinary text ----------------------------------------------------------------------------

def test_ten_names_change_nothing_in_ordinary_text(dictionary):
    names = dictionary("Sagar", "Neeraj", "Priyanka", "Rampur", "Harpreet", "Jyoti", "Farhan", "Gurugram",
                       "Khushi", "Sunita Sharma")
    same(names, *EVERYDAY)


def test_a_thousand_names_change_only_names_in_ordinary_text(dictionary):
    """Each of the sentences has the words of a day. A few of them are names in the Dictionary too,
    and hardly anybody says them for anything else. One name for each sound: of two with the same
    one (Geeta, Gita) neither would change anything."""
    one = {}
    for name in NAMES:
        one.setdefault(sound.of_name(name), name)
    names = dictionary(*one.values())
    changed = {}
    for sentence in EVERYDAY:
        text, count = names.correct(sentence)
        before, after = sentence.split(), text.split()
        assert len(before) == len(after)
        now = {a: b for a, b in zip(before, after) if a != b}
        assert len(now) == count
        changed.update(now)
    assert len(one) > 1000 and len(EVERYDAY) > 300
    assert changed == {"शर्मा": "Sharma", "वर्षा": "Varsha", "विजय": "Vijay", "मुंबई": "Mumbai"}


def test_names_come_back_from_the_spelling_the_model_writes(dictionary):
    rows = [line.split("\t") for line in
            (FIXTURES / "both_scripts" / "heard.tsv").read_text(encoding="utf-8").splitlines()]
    kept = {name for name, heard in rows if dictionary(name).correct(f"कल {heard} से मिला") != (f"कल {name} से मिला", 1)}
    assert len(rows) > 100 and kept == {
        "Pooja", "Chhaya",                                                 # everyday words
        "Banerjee", "Mukherjee", "Chatterjee", "Iyer", "Verma", "Shrivastava", "Ayesha", "Qureshi",
        "Rutuja", "Goregaon", "Powai", "Whitefield"}                       # spelled for another sound


# ---- what the Dictionary says itself -----------------------------------------------------------

def test_a_line_with_a_right_side_comes_first_and_stays_as_it_was(dictionary):
    names = dictionary("@Meera = Meira, मीरा", "Mira", "Gyan = ज्ञान", "@Sagarika = सागर !before(को)", "Sagar", "Asha = Aasha")
    assert names.correct("मीरा और Meira") == ("Meera और Meera", 2)      # not the plain Mira
    same(names, "ज्ञान बाँटो", "आशा जी आईं")                             # no @: only before जी, and by its own line
    assert names.correct("ज्ञान जी आए") == ("Gyan ji आए", 1)
    assert names.correct("सागर को बोलो") == ("Sagarika को बोलो", 1)
    same(names, "सागर से बोलो", "सागरिका आई")                            # that line says which spelling
    assert names.correct("मीरा सागर जी") == ("Meera सागर जी", 1)


def test_a_word_an_alias_line_has_changed_is_no_piece_of_a_name(dictionary):
    assert dictionary("@Raam = राम", "Rampur").correct("राम पुर चलो") == ("Raam पुर चलो", 1)


def test_a_line_for_ji_itself_keeps_its_word(dictionary):
    assert dictionary("Sagar", "@Jee = जी").correct("सागर जी आए") == ("Sagar Jee आए", 2)


def test_an_alias_line_takes_no_spelling_away(dictionary):
    assert dictionary("@Neeraj = Niraj").correct("नीरज और Niraj") == ("Neeraj और Neeraj", 2)
    assert dictionary("@Sagar = सागार").correct("सागर और सागार") == ("Sagar और Sagar", 2)
    assert dictionary("Sagar", "@Sagar = सागार").correct("सागर और सागार") == ("Sagar और Sagar", 2)
    same(dictionary("@Sagar = sager !before(को)", "@Neeraj = niraj !after(कल)"), "सागर को बोलो", "कल नीरज आया")   # there only


def test_a_word_the_dictionary_has_in_hindi_letters_stays(dictionary):
    names = dictionary("Sagar", "सागर", "Mohan", "मोहन नगर", "Khushi", "@Khushi = खुशी")
    same(names, "सागर को बोलो", "मोहन नगर चलो", "सागर जी आए")
    assert names.correct("मोहन को खुशी से मिलाओ") == ("Mohan को Khushi से मिलाओ", 2)
    same(dictionary("Sagar", "सागर = सागार"), "सागर आया")                    # with spellings of its own
    same(dictionary("Sagar", "Saagar = सागर"), "सागर आया")                   # an ordinary word, says the line
    assert dictionary("Sagar", "जी हुज़ूर").correct("सागर जी हुज़ूर") == ("Sagar जी हुज़ूर", 1)


def test_the_words_the_settings_page_names_do_what_it_says(dictionary):
    page = (Path(__file__).parent.parent / "docs" / "settings.md").read_text(encoding="utf-8")
    stay = ("गेट/GATE ईद/ID रही/Rahi खुशी/Khushi आशा/Asha पूजा/Pooja सीमा/Seema विकास/Vikas बनर्जी/Banerjee "
            "वर्मा/Verma कृष्ण/Krishna शिव/Shiva टेम्पलेट/template सागरको/Sagar").split()
    change = "सागर/Sagar ज्योति/Jyoti विजय/Vijay जीएसटी/GST केपीआई/KPI आशा_शर्मा/Asha_Sharma".split()
    for pair in stay + change:
        word, name = pair.replace("_", " ").split("/")
        assert word in page
        assert dictionary(name).correct(word) == ((name, 1) if pair in change else (word, 0))
    for name, phrase in (("Hardik", "हार्दिक शुभकामनाएँ"), ("Archana", "पूजा अर्चना"), ("Nidhi", "भविष्य निधि"),
                         ("Vishal", "विशाल रैली"), ("Ram", "जय श्री राम"), ("Ram", "राम नवमी")):
        assert phrase in page
        same(dictionary(name), phrase)
    same(dictionary("Nana", "Dada", "RAVI"), "नाना जी", "दादा जी", "रवि आया")
    assert dictionary("Asha Sharma").correct("आशा आई") == ("आशा आई", 0)
    same(dictionary("Vishal", "विशाल"), "विशाल आया")
    assert dictionary("Khushi").correct("खुशी जी")[0] == "Khushi ji"


def test_a_new_dictionary_file_says_that_a_plain_line_is_enough():
    assert "A name in English letters comes out in them, also when the model hears it in Hindi ones." in SEED_HEADER


def test_an_untouched_dictionary_changes_nothing(dictionary):
    names = dictionary(*SEED_ENTRIES)
    assert not names
    same(names, "पेमेंट का invoice भेज दो", "मीटिंग और डेडलाइन", "रिप्लाई करो", *EVERYDAY)


def test_words_that_have_no_sound_of_their_own_are_left_out(dictionary):
    assert not dictionary("5G", "H&M", "C++", "R2D2")


# ---- what must come out letter for letter -------------------------------------------------------

@pytest.mark.parametrize("text", [
    "सागरको बोलो", "सागरवाला घर", "सागर-तट पर", "सागर_1", "राम-सागर", "`सागर` और `x = सागर`", "सागर@example.com",
    "www.सागर.com", "https://example.com/सागर", "@सागर को", "```\nसागर\n```", "sagar को", "सागर२", "महासागर में",
    "सागर/नीरज"])
def test_pieces_addresses_and_code_stay(dictionary, text):
    same(dictionary("Sagar", "Neeraj"), text)


@pytest.mark.parametrize("text, written", [
    ("  सागर  को\n\nसागर।सागर", "  Sagar  को\n\nSagar।Sagar"),
    ("सागर\tऔर\u00a0सागर?!", "Sagar\tऔर\u00a0Sagar?!"),
    ("(सागर) \"सागर\", 10:30 पर ₹1,200", "(Sagar) \"Sagar\", 10:30 पर ₹1,200"),
    ("सा\u200dगर को", "Sagar को"),
    ("राम, पुर और राम\nपुर", "राम, पुर और राम\nपुर"),              # a mark or a new line: two words
    ("राम. पुर", "राम. पुर"),                                      # only a title goes on after its full stop
])
def test_spaces_and_marks_stay(dictionary, text, written):
    assert dictionary("Sagar", "Rampur").correct(text)[0] == written


# ---- every path --------------------------------------------------------------------------------

HEARD, WANTED = "सागर को call करो और खुशी से मिलो", "Sagar को call करो और खुशी से मिलो"


@pytest.mark.parametrize("cfg, refiner", [
    (RefineCfg(backend="none"), NoneRefiner()),
    (RefineCfg(backend="basic"), BasicRefiner()),
    (RefineCfg(backend="openai", skip_short_words=0), FakeRefiner(out=HEARD)),
    (RefineCfg(backend="openai", skip_short_words=0), FakeRefiner(fallback=True)),
    (RefineCfg(backend="openai", skip_short_words=20), FakeRefiner(out="SHOULD NOT BE USED"))])
def test_every_clean_up_writes_the_name(dictionary, cfg, refiner):
    done = finalize(HEARD, cfg, refiner, names=dictionary("Sagar", "Khushi"))
    assert done.text.rstrip("।.") == WANTED and done.names_corrected == 1
    assert (done.skipped == SKIP_SHORT_CLEAN) == (cfg.skip_short_words == 20 and cfg.backend == "openai")


def test_roman_script_has_the_dictionarys_own_spelling(dictionary):
    cfg = RefineCfg(backend="none", hindi_script="roman")
    done = finalize("नीरज को खुशी हुई", cfg, NoneRefiner(), names=dictionary("Neeraj", "Khushi"))
    assert done.text == "Neeraj ko khushi hui"


def test_the_hindi_style_keeps_every_word_in_devanagari(dictionary):
    names = dictionary("Sagar", "@Meera = मीरा")
    for script in ("devanagari", "roman"):
        cfg = RefineCfg(backend="none", mode="hindi", hindi_script=script)
        done = finalize("सागर और मीरा आए", cfg, NoneRefiner(), names=names)
        assert done.text == "सागर और Meera आए" and done.names_corrected == 1


class ServerText:
    name, last_reason = "remote", ""

    def transcribe(self, audio, sr, language):
        return Transcript(HEARD, "hi", 2.0, "remote", final_text=HEARD, refine_backend="x")

    def warmup(self):
        return 0.0


@pytest.mark.parametrize("transcriber", [FakeTranscriber(text=HEARD), ServerText()])
def test_the_session_pastes_the_name_and_counts_it(dictionary, transcriber):
    session, parts = build(transcriber=transcriber, names=dictionary("Sagar"))
    session.toggle()
    session.toggle()
    assert parts["injector"].texts[0].rstrip("।.") == WANTED
    assert parts["history"].records[0]["names_corrected"] == 1


def test_a_server_text_in_the_hindi_style_stays(dictionary):
    cfg = config.Config(refine=RefineCfg(mode="hindi"))
    session, parts = build(cfg=cfg, transcriber=ServerText(), names=dictionary("Sagar"))
    session.toggle()
    session.toggle()
    assert parts["injector"].texts[0].rstrip("।.") == HEARD


def test_the_program_loads_the_dictionary_with_this_rule(tmp_path, capsys):
    path = tmp_path / "vocabulary.txt"
    path.write_text("Sagar\n", encoding="utf-8")
    cfg = config.load_config(tmp_path / "none.toml", {"stt.vocabulary_path": str(path)})
    session = cli.build_session(cfg, injector=object(), sounds=object())
    assert session.names.correct("सागर को") == ("Sagar को", 1)
    assert cli.main(["vocab", "--config", str(tmp_path / "none.toml"), "--set", f"stt.vocabulary_path={path}"]) == 0
    assert "aliases" not in capsys.readouterr().out


def test_a_word_works_as_soon_as_it_is_added_and_stops_when_it_is_removed(tmp_path):
    path = tmp_path / "vocabulary.txt"
    cfg = config.Config(stt=config.SttCfg(vocabulary_path=path))
    session = type("Session", (), {"transcriber": FakeTranscriber(), "names": None})()
    for change, written in ((lambda: dic.add_word(path, "Sagar", today=date(2026, 1, 2)), "Sagar और नीरज"),
                            (lambda: dic.add_word(path, "Neeraj", today=date(2026, 1, 2)), "Sagar और Neeraj"),
                            (lambda: dic.remove_word(path, "Sagar"), "सागर और Neeraj")):
        change()
        dic.apply_to_session(session, cfg)
        assert session.names.correct("सागर और नीरज")[0] == written


@pytest.fixture
def note(tmp_path, dictionary):
    """The line of the History page about clean-up, with the Dictionary of today."""
    def of(names, heard, pasted):
        path = tmp_path / "history.jsonl"
        path.write_text(json.dumps({"status": "ok", "ts": "2026-01-02T10:00:00", "raw": heard, "refined": pasted,
                                    "names_corrected": 1}, ensure_ascii=False) + "\n", encoding="utf-8")
        return [d.note for d in read_dictations(path, dictionary(*names))][0]
    return of


@pytest.mark.parametrize("names, heard, pasted", [
    (["Rampur"], "राम पुर जाना है", "Rampur जाना है"),
    (["GST"], "जी एस टी भरो", "GST भरो।"),
    (["Hardik"], "हार्दिक अम्म शुभकामनाएँ", "हार्दिक शुभकामनाएँ।"),
    # The Hindi style leaves a name as it was heard, and so did a dictation from before it was listed.
    (["Rampur", "@Meera = मीरा"], "मीरा राम पुर गई", "Meera राम पुर गई।"),
    (["Reddy", "Chaudhary"], "रेड्डी और चौधरी आए", "Reddy और चौधरी आए।"),
    # Taken out of the Dictionary since then.
    ([], "मीरा आई", "Mira आई।"), (["Mira"], "मीरा और नीरज आए", "Mira और Niraj आए।"),
    ([], "कार्तिक और रहमान आए", "Karthik और Rahman आए।"), ([], "श्रीनिवास, सोनिया और राव", "Srinivas, Sonia और Rao"),
    ([], "जयदीप और सौरभ आए", "Jaideep और Sourabh आए।"), ([], "कोरमंगला में मिलो", "Koramangala में मिलो।"),
    ([], "हर प्रीत राम पुर गई", "Harpreet Rampur गई।"), ([], "केपीआई भेजो", "KPI भेजो।"),
    # Of two names that sound different from their Hindi spelling, one is listed since then.
    (["@Banerjee = बनर्जी", "@Verma = वर्मा"], "बनर्जी और वर्मा आए", "Banerjee और वर्मा आए।"),
    # Spelled in another way since then.
    (["Meera"], "मीरा आई", "Mira आई।"), (["@Meera = मीरा"], "मीरा आई", "Mira आई।"), (["Neeraj"], "नीरज जी आए", "Niraj ji आए।"),
])
def test_history_calls_no_name_put_right_a_change(note, names, heard, pasted):
    """Whatever the Dictionary says today."""
    assert note(names, heard, pasted).replace(CLEAN_UP_REMOVED.format(words="अम्म"), "") == ""


@pytest.mark.parametrize("names, heard, pasted", [
    ([], "मीरा आई", "Mira गई।"), ([], "मीरा आई", "Neha आई।"), (["Mira"], "मीरा कल आई", "Mira आज आई।"),
    (["Sagar"], "सागर ने बोला", "Sagar ने भेजा।"), (["Rampur", "@Meera = मीरा"], "मीरा राम पुर गई", "Meera Rampur आई।"),
    ([], "I got it off him", "I got it of him."), ([], "Mira came", "Meera came."),      # English words: as written
])
def test_history_still_tells_a_real_change(note, names, heard, pasted):
    assert note(names, heard, pasted) == CLEAN_UP_CHANGED


def test_history_still_names_a_word_taken_out_beside_a_name(note):
    for names in ([], ["Mira"], ["Meera"], ["@Mira = मीरा"]):
        assert note(names, "अम्म मीरा आई", "Mira आई।") == CLEAN_UP_REMOVED.format(words="अम्म")


# ---- a fault, and a long Dictionary --------------------------------------------------------------

def test_a_fault_here_never_costs_the_text_or_the_alias_lines(dictionary, monkeypatch):
    names = dictionary("Sagar", "@Meera = मीरा")

    def broken(*_):
        raise RuntimeError
    monkeypatch.setattr(sound.Heard, "__init__", broken)
    assert names.correct("सागर और मीरा") == ("सागर और Meera", 1)


def test_a_fault_in_the_sounds_of_the_names_does_not_keep_sayso_from_starting(dictionary, monkeypatch):
    def broken(*_):
        raise RuntimeError
    for part in ("of_name", "also", "bare", "load"):
        with monkeypatch.context() as patched:
            patched.setattr(sound, part, broken)
            names = dictionary("Sagar", "@Meera = मीरा")
        assert names.correct("सागर और मीरा") == ("सागर और Meera", 1)


def test_a_word_no_sound_is_known_for_is_never_lost(dictionary):
    """ऴ is a letter of another language: no name is made of the word, nor of its neighbour and it."""
    assert dictionary("Sagar").correct("सागर ऴकत बोला") == ("Sagar ऴकत बोला", 1)
    same(dictionary("Sagar"), "ऴ जी", "ऴकत")


def test_five_thousand_names_cost_a_dictation_a_few_milliseconds(dictionary):
    parts = [c + v for c in ("k", "g", "ch", "j", "t", "d", "n", "p", "b", "m", "r", "l", "v", "s", "h")
             for v in ("a", "i", "u", "e", "o")]
    many = [f"{a}{b}{c}".capitalize() for a in parts for b in parts for c in ("n", "r")][:4999]
    names = dictionary("Sagar", *many)
    text = " ".join(EVERYDAY)[:600] + " सागर को बुलाओ"

    def took(**how):
        best = 1.0
        for _ in range(7):
            started = time.perf_counter()
            assert names.correct(text, **how)[1] == how.get("either_script", True)
            best = min(best, time.perf_counter() - started)
        return best
    assert len(many) == 4999
    assert took() - took(either_script=False) < 0.02   # about 2 ms on a laptop; room for a slow test machine


def test_the_lists_are_ready_before_the_first_dictation(dictionary):
    lists = (sound._lists, sound._phrases, convert._tables)
    for made_once in lists:
        made_once.cache_clear()
    dictionary("Sagar")
    assert [made_once.cache_info().currsize for made_once in lists] == [1, 1, 1]


def test_nothing_of_a_dictation_is_kept(dictionary):
    names = dictionary("Sagar")
    before = {key: repr(value) for key, value in vars(names).items()}
    names.correct("सागर को गोपनीय बात बताओ")
    assert {key: repr(value) for key, value in vars(names).items()} == before
    for value in vars(sound).values():
        info = getattr(value, "cache_info", None)
        assert info is None or info().maxsize == 1   # the lists, not the words of a dictation
