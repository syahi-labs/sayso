"""The Basic clean-up tier: every rule, idempotence, the word guard, config and the fallback chain.
All lines are made up."""
import dataclasses
import random
import unicodedata

import pytest
from fakes import FakeInjector, FakeRefiner, FakeTranscriber, YieldingRefiner, build

from sayso.config import RefineCfg, load_config
from sayso.factories import make_refiner
from sayso.pipeline import finalize
from sayso.refine.basic import BasicRefiner
from sayso.refine.none import NoneRefiner
from sayso.textstats import _tokenize

B = BasicRefiner()


def clean(text, refiner=B):
    res = refiner.refine(text, "clean")
    assert res.used_fallback is False, (text, res.reason)
    return res.text


# ---- step 1: fillers -------------------------------------------------------------------------

@pytest.mark.parametrize("raw,want", [
    ("um we ship on Monday.", "We ship on Monday."),
    ("we ship umm on Monday.", "We ship on Monday."),
    ("we ship uh, on Monday.", "We ship on Monday."),
    ("Uhh we ship on Monday.", "We ship on Monday."),
    ("we ship erm on Monday.", "We ship on Monday."),
    ("ah we ship on Monday.", "We ship on Monday."),
    ("hmm, we ship on Monday.", "We ship on Monday."),
    ("we ship ummm on Monday.", "We ship on Monday."),
    ("अं कल की meeting है।", "कल की meeting है।"),
    ("कल अम्म की meeting है।", "कल की meeting है।"),
    ("उम्म कल की meeting है।", "कल की meeting है।"),
    ("हम्म, कल की meeting है।", "कल की meeting है।"),
])
def test_standalone_fillers_are_removed(raw, want):
    assert clean(raw) == want


@pytest.mark.parametrize("line", [
    "I like it so basically you know it works.",
    "मतलब यह toh सही है na।",
    "Actually we ship on Monday.",
    "It was err on the side of caution.",
    "Huh, that is odd.",
    "The umbrella is here.",
    "अंग्रेज़ी में बात करो।",
    "She said uh-huh and left.",
])
def test_lexical_and_lookalike_words_are_kept(line):
    assert clean(line) == line


def test_a_filler_that_carried_the_full_stop_hands_it_back():
    assert clean("we ship on Monday, um.") == "We ship on Monday."
    assert clean("क्या तुम आओगे, हम्म?") == "क्या तुम आओगे?"


@pytest.mark.parametrize("raw,want", [
    ("um .env file", ".env file."),
    ("um ../src is here", "../src is here."),
    ("um , .5 mg", ".5 mg."),
    ("um ... .5 mg", ".5 mg."),
    ("(um , .5 mg)", "(.5 mg)."),
    ("हम उम्म , .5 गोली लेते हैं", "हम .5 गोली लेते हैं।"),
    ("खोलो um .env फ़ाइल", "खोलो .env फ़ाइल।"),
    ("Take this. .Um , :30 mg now.", "Take this. :30 mg now."),   # nor gives one: 30 is not .30
    ("यह लो। .उम्म , :३० गोली", "यह लो। :३० गोली।"),
    ("um , :30 we go", ":30 we go."),
    ("हम चले\nउम्म , :३० पर मिले", "हम चले\n:३० पर मिले।"),
    ("ok (um , :30 mg)", "Ok (:30 mg)."),
    ('say "um , :30" now', 'Say ":30" now.'),
    ("um , ,500 rupees", "500 rupees."),                         # no number starts with a comma
    ("um , : hello", "Hello."),
])
def test_a_removed_filler_never_takes_the_full_stop_of_a_number_or_a_name(raw, want):
    assert clean(raw) == want


@pytest.mark.parametrize("raw,want", [
    ("um .Then we go", "Then we go."),
    ("um ...then we go", "Then we go."),   # the last full stop of an ellipsis starts no name
    ("(um ...then we go)", "(Then we go)."),
    ("हम उम्म . फिर चलेंगे", "हम। फिर चलेंगे।"),
])
def test_a_removed_filler_still_takes_a_full_stop_of_its_own(raw, want):
    assert clean(raw) == want


def test_filler_heavy_input_is_judged_without_the_fillers():
    assert clean("um um um um um भाई") == "भाई।"


@pytest.mark.parametrize("raw,want", [
    ("(um, ok)", "(Ok)."),
    ("we said (um, ok) and left", "We said (ok) and left."),
    ("(um, ok.)", "(Ok.)"),
    ("((um, ok))", "((Ok))."),
    ("[uh, fine]", "[Fine]."),
    ("(um, uh, ok)", "(Ok)."),
    ("(um ok)", "(Ok)."),
    ("(ok, um)", "(Ok)."),
    ('"um, ok"', '"Ok."'),
    ("(उम्म, ठीक है)", "(ठीक है)।"),
    ("(um) ok", "Ok."),
    ("He said (um) then (uh, fine).", "He said then (fine)."),
])
def test_a_bracket_around_a_filler_stays_balanced(raw, want):
    out = clean(raw)
    assert out == want
    for a, b in ("()", "[]", "{}", "“”", "‘’"):
        assert out.count(a) == out.count(b)
    for q in "\"'":
        assert out.count(q) % 2 == 0


@pytest.mark.parametrize("raw,want", [
    ("he said (um), then left", "He said then left."),
    ('he said "um", then left', "He said then left."),
    ("(um), ok", "Ok."),
    ("(um); ok", "Ok."),
    ("(um): ok", "Ok."),
    ("(um)... ok", "Ok."),
    ("(um)! ok", "Ok."),
    ("[um]. ok", "Ok."),
    ('she said "um". Then left', "She said. Then left."),
    ("ok 'um', fine", "Ok fine."),
    ("ठीक है (उम्म), फिर चलो", "ठीक है फिर चलो।"),
    ("ठीक है (उम्म)। फिर", "ठीक है। फिर।"),
    ("[um], ok", "Ok."),
    ("{um}, ok", "Ok."),
    ("“um”, ok", "Ok."),
])
def test_a_filler_closed_by_its_own_bracket_goes_whole_with_punctuation_after(raw, want):
    assert clean(raw) == want


@pytest.mark.parametrize("raw,want", [
    ("(um ,, ok)", "(Ok)."),
    ("(um ,ok)", "(Ok)."),
    ("(um ;) ok", "Ok."),  # the pair holds only a filler and a semicolon: it goes whole
    ("(um,\nok)", "(Ok)."),
    ("(um,\num\nok)", "(Ok)."),
    ("ok (um,\nNew para here)", "Ok (New para here)."),
    ("([\nuh] [ok].)", "([Ok].)"),
])
def test_marks_and_brackets_around_fillers_are_kept_unless_the_pair_is_empty(raw, want):
    assert clean(raw) == want


@pytest.mark.parametrize("raw,want", [
    ("(See (um))", "(See)."),
    ("(he said \"um\")", "(He said)."),
    ("(he said “um”)", "(He said)."),
    ("[x (um)]", "[X]."),
    ("“ok (um)”", "“Ok.”"),
    ("(ok “um.”)", "(Ok)."),
    ("(ठीक है (उम्म))", "(ठीक है)।"),
    ("(ok um.). fine", "(Ok.). Fine."),
    ("“ok um,”. fine", "“Ok,”. Fine."),
    ("(ok (uh,)?)। (uh: है,): ok! {है!}", "(Ok?)। (है,): ok! {है!}"),
    ("ok (um, ) fine", "Ok fine."),
    ("[हम्म;]? [uh है। “um?”!]: haan!", "[है!]: haan!"),
])
def test_an_enclosing_bracket_survives_a_filler_that_ends_it(raw, want):
    out = clean(raw)
    assert out == want
    for a, b in ("()", "[]", "{}", "“”", "‘’"):
        assert out.count(a) == out.count(b)


@pytest.mark.parametrize("raw,want", [
    ("(um, um) ok", "Ok."),
    ("(um, um), ok", "Ok."),
    ("{uh! uh.}. fine", "Fine."),
    ("“um? uh?” हम्म. haan", "Haan."),
    ("((um, um), um) ok", "Ok."),
])
def test_a_bracket_opened_on_one_filler_and_closed_on_another_goes_whole(raw, want):
    assert clean(raw) == want


@pytest.mark.parametrize("raw,want", [
    ('"Well, um," he said.', '"Well," he said.'),
    ('"Yes, um," he said, "ok."', '"Yes," he said, "ok."'),
    ('she said, "ok, um," and left', 'She said, "ok," and left.'),
    ("‘Well, um,’ he said", "‘Well,’ he said."),
    ("'ok, um' fine", "'Ok,' fine."),
    ("(Well, um,) ok", "(Well,) ok."),
    ('"चलो, उम्म," उसने कहा।', '"चलो," उसने कहा।'),
])
def test_a_comma_before_a_closing_mark_is_kept_as_it_was_on_main(raw, want):
    assert clean(raw) == want


@pytest.mark.parametrize("raw,want", [
    ("(um. ok)", "(Ok)."),
    ("(um, ,ok)", "(Ok)."),
    ("(um,\nfine)", "(Fine)."),
])
def test_marks_that_follow_an_opener_and_a_hole_go_with_the_hole(raw, want):
    assert clean(raw) == want


@pytest.mark.parametrize("raw,want", [
    ("ok (um,", "Ok."),
    ("ok (um", "Ok."),
    ('ok "um', "Ok."),
    ("ok “um", "Ok."),
    ('"um', ""),
])
def test_an_opener_with_no_closer_goes_with_its_filler(raw, want):
    assert clean(raw) == want


def test_text_that_already_holds_control_or_private_use_characters_is_still_cleaned():
    assert clean("a\x00b um c") == "a\x00b c."
    assert clean("x\ue000 um \ue001y") == "X\ue000 \ue001y."
    assert clean("(\x00 um) ok \x02") == "(\x00) ok \x02."


def test_a_bracket_holding_only_a_filler_goes_with_it():
    assert clean("(um)") == ""
    assert B.refine("(um)", "clean").used_fallback is False
    assert clean("ship it (uh) today") == "Ship it today."


@pytest.mark.parametrize("raw,want", [
    ("उम्म, ठीक है", "ठीक है।"),
    ("उम्म। ठीक है", "ठीक है।"),
    ("ठीक है उम्म।", "ठीक है।"),
    ("ठीक है, उम्म,", "ठीक है।"),
    ("उम्म उम्म ठीक है", "ठीक है।"),
])
def test_umm_with_a_danda_or_comma_is_dropped(raw, want):
    assert clean(raw) == want


@pytest.mark.parametrize("line", [
    "उम्मीद है कि कल आएगा।",
    "कउम्मख।",
    "उम्मत की बात है।",
])
def test_umm_inside_a_real_word_is_untouched(line):
    assert clean(line) == line


def test_the_guard_accepts_dropping_umm_but_not_a_word_that_contains_it():
    assert B.refine("उम्म कल आना", "clean").used_fallback is False


def test_only_fillers_leaves_nothing():
    res = B.refine("um uh hmm", "clean")
    assert res.text == "" and res.used_fallback is False


def test_filler_extra_and_keep_are_configurable():
    extra = BasicRefiner(fillers_extra=["Arre", "ehh"])
    assert clean("arre we ship ehh, on Monday.", extra) == "We ship on Monday."
    keep = BasicRefiner(keep=["ah", "हं"])
    assert clean("ah we ship um on Monday.", keep) == "Ah we ship on Monday."
    assert clean("कल हं ठीक है।", keep) == "कल हं ठीक है।"
    # keep wins over extra
    both = BasicRefiner(fillers_extra=["arre"], keep=["arre"])
    assert clean("arre we ship.", both) == "Arre we ship."


# ---- step 2: whitespace and punctuation ------------------------------------------------------

def test_no_space_before_marks_and_one_space_after():
    assert clean("we ship , on Monday .Then we rest ?Sure") == "We ship, on Monday. Then we rest? Sure."
    assert clean("कल मिलते हैं ,ठीक है ।फिर मिलेंगे") == "कल मिलते हैं, ठीक है। फिर मिलेंगे।"
    assert clean("  we   ship \t on   Monday.  ") == "We ship on Monday."


def test_doubled_punctuation_collapses_but_numbers_and_ellipsis_survive():
    assert clean("we ship,, on Monday..") == "We ship, on Monday."
    assert clean("really?? yes!! ok।।") == "Really? Yes! Ok।"
    assert clean("wait... what happened") == "Wait... what happened."
    assert clean("the total is 1,000 and 3.5 percent.") == "The total is 1,000 and 3.5 percent."
    assert clean("see example.com or v1.2 now.") == "See example.com or v1.2 now."


@pytest.mark.parametrize("raw,want", [
    ("दवाई छोटी है। .5 mg लेना", "दवाई छोटी है। .5 mg लेना।"),
    ("दवाई छोटी है । .५ गोली लेना", "दवाई छोटी है। .५ गोली लेना।"),
    ("take .5 mg twice a day", "Take .5 mg twice a day."),
    ("open .env and .gitignore", "Open .env and .gitignore."),
    ("यह .env में है", "यह .env में है।"),
    ("open the .MD file", "Open the .MD file."),
    ("run ./build.sh in ../src", "Run ./build.sh in ../src."),
    ("take .5 mg .", "Take .5 mg."),
    ("room 5 .6, room 5 ,600", "Room 5 .6, room 5 ,600."),   # closed up, two numbers would read as one
])
def test_a_mark_that_is_part_of_a_number_or_a_name_keeps_the_space_before_it(raw, want):
    assert clean(raw) == want


@pytest.mark.parametrize("raw,want", [
    ("दवाई छोटी है।.5 mg लेना", "दवाई छोटी है। .5 mg लेना।"),
    ("um take this ।.5 mg now", "Take this। .5 mg now."),
    ("is it small?.5 mg is", "Is it small? .5 mg is."),
    ("yes!.5 mg is fine", "Yes! .5 mg is fine."),
    ("दवाई छोटी है।।.5 mg लेना", "दवाई छोटी है। .5 mg लेना।"),   # a doubled mark is a slip here too
    ("really?!.5 mg is fine", "Really?! .5 mg is fine."),
    ("really??.5 mg is fine", "Really? .5 mg is fine."),
    ("stop!!.5 mg is fine", "Stop! .5 mg is fine."),
    ("take this,.5 mg", "Take this,.5 mg."),
    ("take this..5 mg", "Take this..5 mg."),
    ("take this.,5 mg", "Take this.,5 mg."),   # nor does it give a number one: 5 is not .5
    ("फ़ाइल यहाँ है।.env खोलो", "फ़ाइल यहाँ है। .env खोलो।"),
    ("open this,.env first", "Open this,.env first."),
    ("../src is the folder", "../src is the folder."),
])
def test_a_mark_run_never_takes_the_full_stop_of_a_number_or_a_name(raw, want):
    assert clean(raw) == want


@pytest.mark.parametrize("raw,want", [
    ("ok .", "Ok."),
    ("है ।", "है।"),
    ("the total is 5 .", "The total is 5."),
    ("wait ... what", "Wait... what."),
    ("we ship .Then we rest", "We ship. Then we rest."),
    ("है।. फिर", "है। फिर।"),
    ("हम ।।5 लोग हैं", "हम। 5 लोग हैं।"),   # a danda is never part of a number
    ("wait..what happened", "wait.what happened."),   # a doubled full stop is a slip, not a name
])
def test_a_mark_that_ends_a_sentence_is_tidied_as_before(raw, want):
    assert clean(raw) == want


def test_the_word_i_is_capitalised_only_as_a_word():
    assert clean("i think i'll go and i've seen it.") == "I think I'll go and I've seen it."
    assert clean("the i-beam and wifi stay.") == "The i-beam and wifi stay."
    assert clean("main आज i will come।") == "Main आज I will come।"


# ---- step 3: sentence starts -----------------------------------------------------------------

def test_sentence_starts_are_capitalised_and_devanagari_is_left_alone():
    assert clean("we ship. then we rest! ok? fine") == "We ship. Then we rest! Ok? Fine."
    assert clean('"we ship," he said.') == '"We ship," he said.'
    assert clean("कल की meeting है। client आएगा। we ship") == "कल की meeting है। Client आएगा। We ship."
    assert clean("client ने कहा।") == "Client ने कहा।"


def test_brands_abbreviations_and_ellipsis_are_not_misread_as_sentence_starts():
    assert clean("iPhone is here. eBay too.") == "iPhone is here. eBay too."
    assert clean("ask Dr. rao e.g. tomorrow.") == "Ask Dr. rao e.g. tomorrow."
    assert clean("well... maybe later") == "Well... maybe later."
    assert clean("first line\nsecond line") == "First line\nSecond line."


# ---- step 4: end mark ------------------------------------------------------------------------

def test_end_mark_follows_the_script_of_the_last_sentence():
    assert clean("we ship on Monday") == "We ship on Monday."
    assert clean("कल की meeting में सब आएँगे") == "कल की meeting में सब आएँगे।"
    assert clean("हम कल मिलेंगे ठीक है") == "हम कल मिलेंगे ठीक है।"
    assert clean("it is done. कल सुबह मिलते हैं") == "It is done. कल सुबह मिलते हैं।"
    assert clean("बहुत देर हो गई. we leave now") == "बहुत देर हो गई. We leave now."


def test_existing_marks_are_respected():
    for line in ("Is it done?", "It is done!", "कब मिलोगे?", "ठीक है।", "Wait...", "He said \"ok.\""):
        assert clean(line) == line


def test_a_trailing_comma_becomes_the_end_mark_and_empty_or_markless_text_is_left():
    assert clean("we ship, um") == "We ship."
    assert clean("12345") == "12345"
    assert B.refine("   ", "clean").text == "   "
    assert B.refine("", "clean").text == ""


# ---- guards and protocol ---------------------------------------------------------------------

def test_the_guard_rejects_a_word_change_and_returns_the_input(monkeypatch):
    monkeypatch.setattr(BasicRefiner, "clean", lambda self, t: ("We ship on Tuesday.", []))
    res = B.refine("we ship on monday", "clean")
    assert res.used_fallback is True and res.reason == "word_drift"
    assert res.text == "we ship on monday" and res.backend == "basic"


def test_the_guard_rejects_a_dropped_word_even_if_it_looks_like_a_filler(monkeypatch):
    monkeypatch.setattr(BasicRefiner, "clean", lambda self, t: ("We ship Monday.", []))
    assert B.refine("we ship on monday", "clean").reason == "word_drift"


def test_the_guard_rejects_a_script_flip(monkeypatch):
    monkeypatch.setattr(BasicRefiner, "clean", lambda self, t: ("कल की meeting है।", []))
    res = B.refine("kal ki meeting hai", "clean")
    assert res.used_fallback is True


def test_unknown_mode_raises_and_warmup_is_free():
    with pytest.raises(ValueError):
        B.refine("hello", "shout")
    assert B.warmup() == 0.0 and B.last_warmup_error == "" and B.name == "basic"


def test_devanagari_is_untouched_except_fillers_and_the_end_mark():
    raw = "अं आज हम्म आढ़त की बात ज़रूर करनी है"
    out = clean(raw)
    assert unicodedata.normalize("NFC", out) == "आज आढ़त की बात ज़रूर करनी है।"
    decomposed = unicodedata.normalize("NFD", raw)
    assert clean(decomposed) == unicodedata.normalize("NFD", "आज आढ़त की बात ज़रूर करनी है।")


# ---- idempotence and the never-add-or-drop property ------------------------------------------

LINES = [
    "um so we ship on Monday uh",
    "i think i'll call you ,ok.then we go",
    "अं कल की meeting में client ने uh budget approve कर दिया",
    "hmm, कैसा चल रहा है how is it going",
    "okay so we ship, um.",
    "wait... what??  no,, really",
    "Dr. rao said e.g. this",
    "मैं ठीक हूँ I am fine thanks",
    "first\nsecond um line",
]


@pytest.mark.parametrize("line", LINES)
def test_basic_is_idempotent_on_known_lines(line):
    once = clean(line)
    assert clean(once) == once


EN = ["we", "ship", "the", "build", "today", "Meera", "Kavya", "Labs", "client", "budget", "i",
      "i'm", "ok", "so", "like", "matlab", "toh", "basically", "na", "on", "Monday", "uhhuh", "umbrella", "huh", "er", "mm", "ER", "HM"]
HI = ["कल", "की", "मीटिंग", "आढ़त", "ज़रूर", "पंजाब", "ठीक", "है", "हाँ", "मतलब", "अंग्रेज़ी", "बात", "हं"]
PUNCT = ["", "", "", ",", ".", "?", "!", "।", ",,", " ,", " .", "..", "...", "।।", "?!"]
FILLERS = ["um", "Uh", "umm", "hmm", "erm", "ah", "अं", "हम्म", "उम्म", "अम्म"]


def _noisy_line(rng):
    units, content = [], []
    for _ in range(rng.randint(1, 14)):
        if rng.random() < 0.25:
            f = rng.choice(FILLERS)
            units.append(f + rng.choice(["", "", ","]))
            continue
        w = rng.choice(EN if rng.random() < 0.55 else HI)
        content.append(w)
        units.append(w + rng.choice(PUNCT))
    sep = lambda: rng.choice([" ", " ", "  ", "\t", " \n"])  # noqa: E731
    text = units[0]
    for u in units[1:]:
        text += sep() + u
    return text, content


def test_never_drops_or_adds_a_content_word_over_500_noisy_lines():
    rng = random.Random(20261219)
    for _ in range(500):
        text, content = _noisy_line(rng)
        res = B.refine(text, "clean")
        want = [t for w in content for t in _tokenize(w)]
        assert res.used_fallback is False, (text, res.reason)
        assert _tokenize(res.text) == want, (text, res.text)
        # same script per word, same order: tokens compare equal casefolded and NFC
        assert clean(res.text) == res.text, (text, res.text)
        assert res.text == res.text.strip()


# ---- config, factory, finalize ---------------------------------------------------------------

def test_config_defaults_and_overrides(tmp_path):
    cfg = load_config(tmp_path / "none.toml")
    assert cfg.refine.backend == "basic" and cfg.refine.fallback == "basic"
    p = tmp_path / "c.toml"
    p.write_text('[refine]\nbasic_fillers_extra = ["arre", "ehh"]\nbasic_keep = ["ah"]\n'
                 'fallback = "raw"\n', encoding="utf-8")
    cfg = load_config(p)
    assert cfg.refine.basic_fillers_extra == ("arre", "ehh")
    assert cfg.refine.basic_keep == ("ah",) and cfg.refine.fallback == "raw"
    cfg = load_config(None, {"refine.basic_fillers_extra": "arre, ehh"})
    assert cfg.refine.basic_fillers_extra == ("arre", "ehh")


@pytest.mark.parametrize("key,value", [("refine.fallback", "smart"),
                                       ("refine.basic_keep", ["two words"]),
                                       ("refine.basic_fillers_extra", [3])])
def test_config_rejects_bad_values(key, value):
    with pytest.raises(ValueError):
        load_config(None, {key: value})


def test_factory_builds_basic_with_the_configured_lists():
    r = make_refiner(load_config(None, {"refine.basic_fillers_extra": ["arre"],
                                        "refine.basic_keep": ["hmm"]}))
    assert r.name == "basic"
    assert clean("arre hmm we ship.", r) == "Hmm we ship."
    assert make_refiner(load_config(None, {"refine.backend": "none"})).name == NoneRefiner.name


def test_finalize_runs_basic_where_the_model_would_and_never_skips_short_lines():
    cfg = RefineCfg()
    assert cfg.backend == "basic"
    fin = finalize("um we ship on Monday", cfg, BasicRefiner())
    assert fin.text == "We ship on Monday." and fin.skipped == ""
    assert fin.refine_backend == "basic" and fin.used_fallback is False
    assert finalize("ok done", cfg, BasicRefiner()).text == "Ok done."


def test_finalize_keeps_the_loop_trim_and_normalize_with_basic():
    loop = "ship it " + "ha " * 12
    fin = finalize("um " + loop, RefineCfg(), BasicRefiner())
    assert fin.loop_trimmed is True
    assert fin.text.count("ha") < 12


LONG = "um hello there client is asking about the budget again today"
CLEANED = "Hello there client is asking about the budget again today."


def test_power_tier_falls_back_to_basic_by_default():
    ref = FakeRefiner(fallback=True, reason="word_drift")
    fin = finalize(LONG, RefineCfg(backend="ollama"), ref)
    assert fin.text == CLEANED
    assert fin.used_fallback is True and fin.reason == "word_drift" and fin.fallback_basic is True
    assert fin.refine_backend == "fake-ref"


def test_power_tier_fallback_can_be_raw():
    fin = finalize(LONG, RefineCfg(backend="ollama", fallback="raw"),
                   FakeRefiner(fallback=True, reason="word_drift"))
    assert fin.text == LONG and fin.used_fallback is True and fin.fallback_basic is False


def test_a_good_power_tier_answer_is_left_alone():
    fin = finalize(LONG, RefineCfg(backend="ollama"), FakeRefiner(out="Hello there, client."))
    assert fin.text == "Hello there, client." and fin.fallback_basic is False


def test_when_basic_itself_trips_its_guard_the_chain_ends_at_raw(monkeypatch):
    monkeypatch.setattr(BasicRefiner, "clean", lambda self, t: ("Something else.", []))
    fin = finalize(LONG, RefineCfg(backend="ollama"), FakeRefiner(fallback=True))
    assert fin.text == LONG and fin.used_fallback is True and fin.fallback_basic is False


def test_a_basic_guard_rejection_is_reported_not_silent(monkeypatch):
    monkeypatch.setattr(BasicRefiner, "clean", lambda self, t: ("Something else.", []))
    fin = finalize(LONG, RefineCfg(), BasicRefiner())
    assert fin.text == LONG and fin.used_fallback is True and fin.reason == "word_drift"
    assert fin.fallback_basic is False


def test_fallback_flag_is_frozen_dataclass_field():
    assert "fallback_basic" in {f.name for f in dataclasses.fields(finalize(LONG, RefineCfg(), B))}


# ---- review round 1 ----------------------------------------------------------------------------

def test_c1_a_digit_range_keeps_its_dots_and_the_guard_sees_a_changed_number(monkeypatch):
    assert clean("pages 1..10 and 3..4 are due") == "Pages 1..10 and 3..4 are due."
    assert clean("we ship on Monday.. then rest") == "We ship on Monday. Then rest."
    # a collapse that did change the number is caught even though the word tokenizer cannot see it
    monkeypatch.setattr(BasicRefiner, "clean", lambda self, t: ("Pages 1.10 are due.", []))
    res = B.refine("pages 1..10 are due", "clean")
    assert res.used_fallback is True and res.reason == "word_drift"


def test_c1_the_guard_catches_a_merged_or_wrongly_split_token(monkeypatch):
    monkeypatch.setattr(BasicRefiner, "clean", lambda self, t: ("We shipthe build.", []))
    assert B.refine("we ship the build", "clean").reason == "word_drift"
    monkeypatch.setattr(BasicRefiner, "clean", lambda self, t: ("We sh ip the build.", []))
    assert B.refine("we ship the build", "clean").reason == "word_drift"


def test_c2_i_in_abbreviations_and_paths_is_not_capitalised():
    assert clean("use it, i.e. now and i/o too") == "Use it, i.e. now and i/o too."
    assert clean("so did i. then we left") == "So did I. Then we left."
    assert clean("ping me at i@home or i:a") == "Ping me at i@home or i:a."


@pytest.mark.parametrize("line", ["5 mm of rain fell.", "The ER visit was short.", "HM Revenue wrote.",
                                  "The er is open.", "कल हं ठीक है।"])
def test_m1_short_ambiguous_tokens_are_content(line):
    assert clean(line) == line


def test_m1_fillers_next_to_a_digit_and_all_caps_are_kept_and_capitalised_ones_go():
    assert clean("we have um 5 left") == "We have um 5 left."
    assert clean("we have 5 um left") == "We have 5 um left."
    assert clean("UM we ship") == "UM we ship."
    assert clean("Um we ship") == "We ship."


def test_m2_devanagari_ellipsis_is_not_mangled_with_basic_or_none():
    for raw in ("मैं...", "मैं…", "ठीक है... कल मिलते हैं..."):
        assert "..।" not in clean(raw) and clean(clean(raw)) == clean(raw)
        for cfg in (RefineCfg(), RefineCfg(backend="none")):
            ref = BasicRefiner() if cfg.backend == "basic" else NoneRefiner()
            assert finalize(raw, cfg, ref).text.count("।") == raw.count("।")
    assert clean("मैं...") == "मैं..."
    assert finalize("मैं...", RefineCfg(backend="none"), NoneRefiner()).text == "मैं..."


def test_m2_finalize_is_idempotent_over_devanagari_lines_ending_in_an_ellipsis():
    rng = random.Random(7)
    ends = ["...", "…", ".. ", "....", "...।", " ..."]
    for backend, refiner in (("basic", BasicRefiner()), ("none", NoneRefiner())):
        cfg = RefineCfg(backend=backend)
        for _ in range(300):
            words = [rng.choice(HI + ["client", "ok"]) + rng.choice(["", "", ",", "।", "?"])
                     for _ in range(rng.randint(1, 8))]
            line = " ".join(words).rstrip(",।?") + rng.choice(ends)
            once = finalize(line, cfg, refiner).text
            assert finalize(once, cfg, refiner).text == once, (line, once)


def test_s1_dotted_names_calls_and_code_arguments_are_not_split():
    for line in ("Open www.Example.com now.", "We use Node.JS daily.", "Call obj.Method() now.",
                 "Run os.Path.join here.", "Call f(a,b) now."):
        assert clean(line) == line
    assert clean("ok.Then we go") == "Ok. Then we go."


def test_s2_end_mark_placement_with_closers():
    assert clean('he said "ok"') == 'He said "ok."'
    assert clean("he said (ok)") == "He said (ok)."
    assert clean("the dogs'") == "The dogs'."
    assert clean("run foo(1, 2)") == "Run foo(1, 2)"
    assert clean("see list[0]") == "See list[0]."


def test_s3_dotted_abbreviations_do_not_end_a_sentence():
    assert clean("meet at 5 p.m. tomorrow") == "Meet at 5 p.m. tomorrow."
    assert clean("ask prof. rao or acme inc. today") == "Ask prof. rao or acme inc. today."
    assert clean("the u.s. team won") == "The u.s. team won."
    assert clean("visit example.com. then go") == "Visit example.com. Then go."
    assert clean("it costs 3.5. then we go") == "It costs 3.5. Then we go."
    assert clean("कुल 500 रु. and then go") == "कुल 500 रु. and then go."
    assert clean("कुल (रु. and tax) दो") == "कुल (रु. and tax) दो।"
    assert clean("डॉ. mehta से मिलना है") == "डॉ. Mehta से मिलना है।"      # a name follows a title
    assert clean("कुल 500 रु., फिर 200") == "कुल 500 रु. फिर 200।"
    assert clean("कुल 500 रु.। फिर चलो") == "कुल 500 रु। फिर चलो।"  # the danda heard there stays
    assert clean("कुल (रु.। फिर) चलो") == "कुल (रु। फिर) चलो।"
    assert clean("डॉ.। मीरा आई") == "डॉ. मीरा आई।"                  # after a title it is a slip
    assert clean("कुल 500रु. and then go") == "कुल 500रु. and then go."
    assert clean("कुल 500रु.। फिर चलो") == "कुल 500रु। फिर चलो।"


def test_a_hindi_abbreviation_without_its_last_full_stop_is_not_split():
    assert clean("घर 5 कि.मी दूर है") == "घर 5 कि.मी दूर है।"
    assert clean("घर 5 कि.मी, दुकान 2 कि.मी") == "घर 5 कि.मी, दुकान 2 कि.मी।"
    assert clean("घर 5कि.मी दूर है") == "घर 5कि.मी दूर है।"
    assert clean("डॉ.मीरा आई") == "डॉ. मीरा आई।"
    assert clean("ठीक है.चलो") == "ठीक है. चलो।"                       # two sentences
    assert clean("ठीक है.कुल500रु हुए") == "ठीक है. कुल500रु हुए।"
    assert clean("घर 5कि.मी,500रु लगेंगे") == "घर 5कि.मी,500रु लगेंगे।"
    assert clean("घर 5कि.मी,500 रुपये लगेंगे") == "घर 5कि.मी,500 रुपये लगेंगे।"
    assert clean("कमरा नं.A में है") == "कमरा नं. A में है।"       # its last full stop is there


def test_s4_the_end_mark_follows_the_last_word_like_normalize():
    assert clean("कल की meeting में सब आएँगे") == "कल की meeting में सब आएँगे।"
    assert clean("it is 3.5 कल मिलते हैं") == "It is 3.5 कल मिलते हैं।"
    assert clean("कल की meeting है see you") == "कल की meeting है see you."
    for line in ("कल की meeting है see you", "it is done. कल सुबह मिलते हैं", "उसने कहा example.com"):
        assert finalize(line, RefineCfg(), B).text == clean(line)


def test_s5_a_removed_filler_leaves_the_closing_quote_and_bracket_behind():
    assert clean('"ठीक है um."') == '"ठीक है।"'
    assert clean('(we ship um)') == '(We ship).'
    assert clean('he said "ok um" and left') == 'He said "ok" and left.'


def test_s6_a_filler_with_an_ellipsis_is_removed_not_rejected():
    assert clean("Umm… we ship") == "We ship."
    assert clean("we ship um… on Monday") == "We ship on Monday."


def test_s7_a_yielding_refiner_still_gets_the_basic_rules_unless_raw():
    ref = YieldingRefiner(out="UNUSED")
    fin = finalize("um hello there client", RefineCfg(backend="ollama"), ref)
    assert fin.skipped == "yield:gpu_busy" and fin.text == "Hello there client."
    assert fin.fallback_basic is True and fin.used_fallback is False
    fin = finalize("um hello there client", RefineCfg(backend="ollama", fallback="raw"), ref)
    assert fin.text == "um hello there client"


def test_s8_other_modes_are_treated_as_clean():
    for mode in ("hindi", "english", "formal"):
        assert B.refine("um we ship", mode).text == "We ship."


def test_n1_an_all_filler_dictation_gives_nothing_and_the_session_stays_quiet():
    assert B.refine("um uh hmm", "clean").text == ""
    from sayso.config import Config
    s, p = build(cfg=Config(), transcriber=FakeTranscriber(text="um uh hmm"), refiner=BasicRefiner())
    s.toggle(); s.toggle()
    rec = p["history"].records[0]
    assert rec["status"] == "ok" and rec["injected"] is False
    assert p["injector"].texts == []
    assert "error" not in p["sounds"].events and p["sounds"].events[-1] == "done"


def test_n2_a_removed_filler_hands_its_mark_to_the_word_before_it():
    assert clean("we ship, um.") == "We ship."
    assert clean("we ship; um?") == "We ship?"
    assert clean("we ship: um!") == "We ship!"
    assert clean("ठीक है, हम्म।") == "ठीक है।"
    assert clean("We ship. Um.") == "We ship."


# ---- review round 2 ----------------------------------------------------------------------------

def test_r2_a_parenthesised_filler_takes_its_own_brackets_with_it():
    assert clean("hello (um) world") == "Hello world."
    assert clean('say "um" now') == "Say now."
    assert clean('"ठीक है um."') == '"ठीक है।"'


def test_r2_a_carried_mark_follows_the_script_of_the_word_before():
    assert clean('he said, "ठीक है um."') == 'He said, "ठीक है।"'
    assert clean("we ship um.") == "We ship."
    assert clean("क्या हुआ um?") == "क्या हुआ?"


def test_r2_a_line_that_was_only_fillers_leaves_no_blank_line():
    assert clean("5 mm\num\nER") == "5 mm\nER."
    assert clean("first\n\nsecond") == "First\n\nSecond."


def test_property_balanced_input_stays_balanced_and_no_real_word_is_dropped():
    rng = random.Random(20261219)
    pairs = [("(", ")"), ("[", "]"), ("{", "}"), ("\"", "\""), ("“", "”"), ("‘", "’")]
    fillers = ["um", "uh", "hmm", "उम्म", "हम्म"]
    words = ["ok", "fine", "haan", "उम्मीद", "है", "ठीक", "then", "left"]
    marks = [",", ";", ":", ".", "?", "!", "।", "...", "…", "", "", ""]

    def item(depth):
        r = rng.random()
        if r < 0.35 and depth < 3:
            o, c = rng.choice(pairs)
            return o + build(depth + 1) + c + rng.choice(marks)
        if r < 0.65:  # a bracketed filler, often last inside its parent
            o, c = rng.choice(pairs)
            return o + rng.choice(fillers) + rng.choice(marks) + c + rng.choice(marks)
        return rng.choice(fillers + words) + rng.choice(marks)

    def build(depth):
        seps = [" ", " ", " ", "\n", "  "]
        out = item(depth)
        for _ in range(rng.randint(0, 3)):
            out += rng.choice(seps) + item(depth)
        return out

    def counts(t):
        return [t.count(o) - t.count(c) for o, c in pairs if o != c], t.count('"') % 2, t.count("'") % 2

    zero = ([0, 0, 0, 0, 0], 0, 0)
    gone = {"um", "uh", "hmm", "उम्म", "हम्म"}
    for _ in range(5000):
        raw = build(0)
        assert counts(raw) == zero, raw
        res = B.refine(raw, "clean")
        assert res.used_fallback is False, (raw, res.reason)
        assert counts(res.text) == zero, (raw, res.text)
        words_in = [w for w in _tokenize(raw.replace("…", " ")) if w not in gone]
        assert _tokenize(res.text.replace("…", " ")) == words_in, (raw, res.text)
