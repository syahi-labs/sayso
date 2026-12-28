"""A Dictionary word in English letters is the same word in Hindi ones: with "Sagar" listed, सागर
comes out as Sagar (names.py, roman/sound.py), and an everyday word that sounds like a name stays
(roman/everyday.py). Every person, place and sentence here is made up.

The fixtures in tests/fixtures/both_scripts: `names.txt` has about 1,100 names, `everyday.txt` more
than 300 everyday sentences, `heard.tsv` names with a spelling the speech model may write."""
import time
from datetime import date, datetime
from pathlib import Path

import pytest
from fakes import FakeRefiner, FakeTranscriber, build

from sayso import cli, config
from sayso.app.home import dictionary as dic
from sayso.app.home.history_view import Dictation, read_dictations
from sayso.app.home.text import CLEAN_UP_CHANGED, CLEAN_UP_REMOVED
from sayso.config import RefineCfg
from sayso.names import NameCorrector
from sayso.pipeline import SKIP_SHORT_CLEAN, finalize
from sayso.refine.basic import BasicRefiner
from sayso.refine.none import NoneRefiner
from sayso.roman import convert, sound
from sayso.stt.base import Transcript
from sayso.vocabulary import SEED_ENTRIES, parse_vocabulary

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


def test_the_longest_name_wins(dictionary):
    names = dictionary("Sagar", "Sagar Gupta", "Ram", "Rampur")
    assert names.correct("सागर गुप्ता और सागर") == ("Sagar Gupta और Sagar", 2)
    assert names.correct("राम पुर में राम") == ("Rampur में Ram", 2)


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


# ---- the guard --------------------------------------------------------------------------------

@pytest.mark.parametrize("name, sentence", [
    ("Rahi", "वो आ रही है"), ("Rakha", "फाइल वहाँ रखा था"), ("Bacche", "बच्चे सो गए"), ("Phool", "फूल खिले हैं"),
    ("Khushi", "मुझे बहुत खुशी हुई"), ("Asha", "आशा है सब ठीक होगा"), ("Pooja", "घर में पूजा है"),
    ("Shanti", "शांति से बैठो"), ("Sapna", "यह मेरा सपना है"), ("Seema", "सीमा पार मत करो"), ("Vikas", "गाँव का विकास"),
    ("Karan", "इस कारण देर हुई"), ("Das", "दस लोग आए"), ("Khanna", "खाना खा लो"), ("Jay", "जय हो"),
    ("Suraj", "सूरज निकला"), ("Bill", "बिल भर दो"), ("Ruchi", "मेरी रुचि नहीं है"), ("Kadam", "अगला कदम"), ("Rakhi", "राखी कब है")])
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
    ("Haan", "हाँ जी आता हूँ"), ("Na", "ना जी ना")])
def test_ordinary_words_are_not_the_pieces_of_a_name(dictionary, name, sentence):
    same(dictionary(name), sentence)


def test_a_greeting_names_no_person(dictionary):
    names = dictionary("Ram", "Krishna", "Bhim")
    same(names, "जय श्री राम", "राम राम जी", "हे राम", "जय राम जी की", "हरे कृष्णा", "सब को जय भीम")
    assert names.correct("श्री राम आए, राम, राम कहाँ है") == ("श्री Ram आए, Ram, Ram कहाँ है", 3)
    assert names.correct("जय और राम") == ("जय और Ram", 1)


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
    ("खुशी जी भर के मनाई", "खुशी जी भर के मनाई"),
    ("खुशी, जी, हुई", "खुशी, जी, हुई"),
    ("जी सागर", "जी Sagar"),
])
def test_ji_after_a_name(dictionary, text, written):
    assert dictionary("Sagar", "Khushi").correct(text)[0] == written


def test_words_that_end_in_ji_are_not_a_name_with_ji(dictionary):
    same(dictionary("Sab", "Bha", "Maj", "Ener", "Shiva", "Neta", "Pun", "Mar"),
         "सब्जी लाओ", "भाजी बनाओ", "एनर्जी कम है", "शिवाजी नगर", "नेताजी आए", "पूंजी लगाओ", "मर्जी तुम्हारी")


def test_the_verb_and_word_forms_are_on_the_list():
    for word in ("मिल मिला मिली मिले मिलना मिलता मिलती मिलकर मिलूँगा मिलेगा मिलेंगे करना करता किया रही रहे रखी रखे बता बताया "
                 "बताऊँगा जाना जाता गई खाती पीता सोना अच्छे अच्छी बड़ी पुराने पहली नौ ग्यारह निन्यानवे सोमवार").split():
        assert sound.is_everyday(word), word
    # Spelled with or without a nukta, ं or ँ.
    for word in ("ज़ोर जोर सब्ज़ी सब्जी पढ़ा पढ़ना हाँ हां पाँच पांच साढ़े").split():
        assert sound.is_everyday(word), word
    # Names nearly every time, though a rule or an old meaning would have them.
    for word in ("सागर किरण ज्योति दीपक दीप प्रकाश विजय कमल राज राम हरि रवि दास गीता सीता रेखा वर्षा संध्या उषा निशा "
                 "पवन आकाश चंदन कोमल गौरव संतोष प्रतिभा स्मृति निधि साधना रचना अंश वंश उदय अमर ममता विद्या सोनी सिया बंटी "
                 "करण मलिक राही अंधेरी मुंबई हिंदी").split():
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
    """Each of the sentences has the words of a day. Seven of them are names in the Dictionary too,
    and hardly anybody says them for anything else; the list in docs/settings.md names them."""
    names = dictionary(*NAMES)
    changed = {}
    for sentence in EVERYDAY:
        text, count = names.correct(sentence)
        before, after = sentence.split(), text.split()
        assert len(before) == len(after)
        now = {a: b for a, b in zip(before, after) if a != b}
        assert len(now) == count
        changed.update(now)
    assert len(NAMES) > 1000 and len(EVERYDAY) > 300
    assert changed == {"शर्मा": "Sharma", "कमल": "Kamal", "किरण": "Kiran", "दीपक": "Deepak", "वर्षा": "Varsha",
                       "विजय": "Vijay", "मुंबई": "Mumbai"}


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


def test_a_name_with_latin_spellings_only_is_the_same_word_too(dictionary):
    assert dictionary("@Neeraj = Niraj").correct("नीरज और Niraj") == ("Neeraj और Neeraj", 2)


def test_a_word_the_dictionary_has_in_hindi_letters_stays(dictionary):
    names = dictionary("Sagar", "सागर", "Mohan", "मोहन नगर", "Khushi", "@Khushi = खुशी")
    same(names, "सागर को बोलो", "मोहन नगर चलो", "सागर जी आए")
    assert names.correct("मोहन को खुशी से मिलाओ") == ("Mohan को Khushi से मिलाओ", 2)


def test_the_words_the_settings_page_names_do_what_it_says(dictionary):
    page = (Path(__file__).parent.parent / "docs" / "settings.md").read_text(encoding="utf-8")
    stay, change = "गेट/GATE ईद/ID रही/Rahi खुशी/Khushi आशा/Asha पूजा/Pooja सीमा/Seema विकास/Vikas बनर्जी/Banerjee वर्मा/Verma", \
        "सागर/Sagar किरण/Kiran ज्योति/Jyoti विजय/Vijay आईडी/ID एआई/AI जीएसटी/GST"
    for pair in (stay + " " + change).split():
        word, name = pair.split("/")
        assert word in page
        assert dictionary(name).correct(word) == ((name, 1) if pair in change else (word, 0))


def test_an_untouched_dictionary_changes_nothing(dictionary):
    names = dictionary(*SEED_ENTRIES)
    assert not names
    same(names, "पेमेंट का invoice भेज दो", "मीटिंग और डेडलाइन", "रिप्लाई करो", *EVERYDAY)


def test_words_that_have_no_sound_of_their_own_are_left_out(dictionary):
    assert not dictionary("5G", "H&M", "C++", "R2D2")


# ---- what must come out letter for letter -------------------------------------------------------

@pytest.mark.parametrize("text", [
    "सागरको बोलो", "सागरवाला घर", "सागर-तट पर", "सागर_1", "राम-सागर", "`सागर` और `x = सागर`", "सागर@example.com",
    "www.सागर.com", "https://example.com/सागर", "@सागर को", "```\nसागर\n```", "sagar को", "सागर२", "महासागर में"])
def test_pieces_addresses_and_code_stay(dictionary, text):
    same(dictionary("Sagar"), text)


@pytest.mark.parametrize("text, written", [
    ("  सागर  को\n\nसागर।सागर", "  Sagar  को\n\nSagar।Sagar"),
    ("सागर\tऔर\u00a0सागर?!", "Sagar\tऔर\u00a0Sagar?!"),
    ("(सागर) \"सागर\", 10:30 पर ₹1,200", "(Sagar) \"Sagar\", 10:30 पर ₹1,200"),
    ("सा\u200dगर को", "Sagar को"),
    ("राम, पुर और राम\nपुर", "राम, पुर और राम\nपुर"),              # a mark or a new line: two words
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


def test_history_does_not_call_a_name_left_in_hindi_a_change_of_clean_up(dictionary):
    """The Hindi style leaves राम पुर, and so did every dictation before Rampur was listed."""
    names = dictionary("Rampur", "@Meera = मीरा")

    def note(text, original):
        return Dictation("", datetime(2026, 1, 2), text, original, 1.0, names=names).note

    removed = CLEAN_UP_REMOVED.format(words="अम्म")
    assert note("Meera राम पुर गई।", "मीरा राम पुर गई") == ""
    assert note("Meera राम पुर गई।", "अम्म मीरा राम पुर गई") == removed
    assert note("Meera Rampur गई।", "मीरा राम पुर गई") == ""
    assert note("Meera Rampur गई।", "अम्म मीरा राम पुर गई") == removed
    assert note("Meera Rampur आई।", "मीरा राम पुर गई") == CLEAN_UP_CHANGED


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


def test_the_history_page_does_not_call_a_name_put_right_a_change(tmp_path, dictionary):
    path = tmp_path / "history.jsonl"
    path.write_text('{"status": "ok", "ts": "2026-01-02T10:00:00", "raw": "राम पुर जाना है", '
                    '"refined": "Rampur जाना है", "names_corrected": 1}\n', encoding="utf-8")
    assert [d.note for d in read_dictations(path, dictionary("Rampur"))] == [""]


# ---- a fault, and a long Dictionary --------------------------------------------------------------

def test_a_fault_here_never_costs_the_text_or_the_alias_lines(dictionary, monkeypatch):
    names = dictionary("Sagar", "@Meera = मीरा")

    def broken(*_):
        raise RuntimeError
    monkeypatch.setattr(sound.Heard, "__init__", broken)
    assert names.correct("सागर और मीरा") == ("सागर और Meera", 1)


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
    for made_once in (sound._lists, convert._tables):
        made_once.cache_clear()
    dictionary("Sagar")
    assert sound._lists.cache_info().currsize == convert._tables.cache_info().currsize == 1


def test_nothing_of_a_dictation_is_kept(dictionary):
    names = dictionary("Sagar")
    before = {key: repr(value) for key, value in vars(names).items()}
    names.correct("सागर को गोपनीय बात बताओ")
    assert {key: repr(value) for key, value in vars(names).items()} == before
    for value in vars(sound).values():
        info = getattr(value, "cache_info", None)
        assert info is None or info().maxsize == 1   # the lists, not the words of a dictation
