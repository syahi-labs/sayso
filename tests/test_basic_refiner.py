"""The Basic clean-up tier: every rule, idempotence, the word guard, config and the fallback chain.
All lines are made up."""
import dataclasses
import random
import unicodedata

import pytest
from fakes import FakeRefiner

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
    ("we er ship erm on Monday.", "We ship on Monday."),
    ("ah we ship on Monday.", "We ship on Monday."),
    ("hmm, we ship on Monday.", "We ship on Monday."),
    ("we mm ship on Monday.", "We ship on Monday."),
    ("we ship ummm on Monday.", "We ship on Monday."),
    ("अं कल की meeting है।", "कल की meeting है।"),
    ("कल अम्म की meeting है।", "कल की meeting है।"),
    ("उम्म कल की meeting है।", "कल की meeting है।"),
    ("हम्म, कल की meeting है।", "कल की meeting है।"),
    ("कल की हं meeting है।", "कल की meeting है।"),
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


def test_filler_heavy_input_is_judged_without_the_fillers():
    assert clean("um um um um um भाई") == "भाई।"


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
    assert clean("see example.com or a@b.in now.") == "See example.com or a@b.in now."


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
      "i'm", "ok", "so", "like", "matlab", "toh", "basically", "na", "on", "Monday", "3.5", "1,000",
      "a@b.in", "uhhuh", "umbrella", "huh"]
HI = ["कल", "की", "मीटिंग", "आढ़त", "ज़रूर", "पंजाब", "ठीक", "है", "हाँ", "मतलब", "अंग्रेज़ी", "बात"]
PUNCT = ["", "", "", ",", ".", "?", "!", "।", ",,", " ,", " .", "..", "...", "।।", "?!"]
FILLERS = ["um", "Uh", "umm", "hmm", "mm", "er", "erm", "ah", "अं", "हम्म", "हं", "उम्म", "अम्म"]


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
