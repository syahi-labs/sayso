"""`refine.hindi_script`, wired in: Hindi words in Roman script in every clean-up tier, the `hindi`
mode, names the vocabulary file writes in Latin letters, the Dictionary's own Devanagari words, a
remote server's finished text, and what the record and the terminal line say. Fakes only: no
model, no microphone, no network."""
import dataclasses
from datetime import date

import pytest
from fakes import FakeRefiner, FakeTranscriber, build, with_own_server

from sayso import cli
from sayso.app.home import dictionary as dic, text as t
from sayso.config import HINDI_SCRIPT_DEVANAGARI, HINDI_SCRIPT_ROMAN, Config, RefineCfg
from sayso.names import NameCorrector
from sayso.pipeline import SKIP_SHORT_CLEAN, finalize, wants_roman
from sayso.roman import convert
from sayso.refine.basic import BasicRefiner
from sayso.refine.none import NoneRefiner
from sayso.stt.base import Transcript
from sayso.styles import StyleResolver
from sayso.vocabulary import SEED_ENTRIES, markers, parse_vocabulary, seed_vocabulary

RAW = "um कल की मीटिंग कैंसिल हो गई, client को बता दो और नया time भेज दो"
REPLY = "कल की मीटिंग कैंसिल हो गई, client को बता दो और नया time भेज दो।"
CLEANED = "Kal ki meeting cancel ho gayi, client ko bata do aur naya time bhej do."
BARE = "um kal ki meeting cancel ho gayi, client ko bata do aur naya time bhej do"
ROMAN = dict(hindi_script=HINDI_SCRIPT_ROMAN, skip_short_words=0)


def named(name):
    class Named(FakeRefiner):
        pass

    Named.name = name
    return Named(out=REPLY)


def roman_cfg(**kw):
    cfg = with_own_server(Config())
    return dataclasses.replace(cfg, refine=dataclasses.replace(
        cfg.refine, hindi_script=HINDI_SCRIPT_ROMAN, **kw))


# ---- finalize: every tier ---------------------------------------------------------------------

def test_devanagari_stays_the_default_and_changes_nothing():
    assert RefineCfg().hindi_script == HINDI_SCRIPT_DEVANAGARI
    cfg = RefineCfg(backend="basic", skip_short_words=0)
    fin = finalize(RAW, cfg, BasicRefiner.from_cfg(cfg))
    assert fin.text == "कल की मीटिंग कैंसिल हो गई, client को बता दो और नया time भेज दो।"
    assert fin.romanized == 0 and fin.roman_reason == ""


@pytest.mark.parametrize("heard, pasted", [
    ("हलो.", "Hello."), ("हैलो", "Hello."), ("हलो, हलो?", "Hello, hello?"),
    ("ओके", "ओके।"), ("स्कूल", "स्कूल।"), ("हलो, कैसे हो?", "हलो, कैसे हो?"),
    ("हलो १२३", "Hello 123."),
])
def test_in_devanagari_a_hello_on_its_own_is_pasted_in_english(heard, pasted):
    """The setting is about Hindi words. Any other loan word stays as Hindi text writes it."""
    cfg = RefineCfg(backend="basic", skip_short_words=0)
    fin = finalize(heard, cfg, BasicRefiner.from_cfg(cfg))
    assert fin.text == pasted and fin.raw == heard
    assert fin.romanized == 0 and fin.roman_reason == ""


def test_with_clean_up_off_a_hello_gets_no_capital():
    cfg = RefineCfg(backend="none")
    assert finalize("हलो.", cfg, NoneRefiner()).text == "hello."


def test_the_hindi_mode_keeps_a_hello_in_devanagari():
    cfg = RefineCfg(backend="openai", mode="hindi", skip_short_words=0)
    assert finalize("हलो.", cfg, FakeRefiner(out="हलो।")).text == "हलो।"


@pytest.mark.parametrize("line, heard, pasted", [
    ("हलो", "हलो.", "हलो।"),
    ("हैलो", "हलो.", "हलो।"),                      # a hint in another spelling
    ("सत्संग\nहैलो", "हलो.", "हलो।"),               # on any line
    ("@हैलो = हलो, हालो, अलो", "हलो.", "हैलो।"),     # the spelling the person wants
    ("@Meera = हलो", "हलो.", "Meera."),           # names come first ...
    ("@Meera = हलो", "हैलो.", "Hello."),          # ... (what counts is what a line writes) ...
    ("@Meera = मीरा", "हलो मीरा.", "Hello Meera."),  # ... and are Latin words by then
])
def test_the_dictionary_goes_before_a_hello(tmp_path, line, heard, pasted):
    cfg = RefineCfg(backend="basic", skip_short_words=0)
    names = NameCorrector.from_path(vocab_file(tmp_path, line + "\n"))
    assert finalize(heard, cfg, BasicRefiner.from_cfg(cfg), names=names).text == pasted


def test_a_hello_is_written_in_english_after_a_refused_clean_up_too():
    cfg = RefineCfg(backend="openai", skip_short_words=0)
    fin = finalize("हलो.", cfg, FakeRefiner(fallback=True))
    assert fin.used_fallback and fin.text == "Hello."


@pytest.mark.parametrize("sent, kw, pasted", [
    ("हलो।", {}, "Hello."),
    ("हलो।", {"used_fallback": True}, "hello."),     # capitals as in Roman script, see below
    ("हलो, कैसे हो.", {}, "हलो, कैसे हो."),             # any other text as the server finished it
])
def test_a_hello_from_a_speech_server_is_written_in_english_too(sent, kw, pasted):
    s, p = build(transcriber=RemoteFinal(sent, **kw))
    s.toggle()
    s.toggle()
    assert p["injector"].texts == [pasted]
    assert "romanized" not in p["history"].records[0]


def test_a_hello_from_a_speech_server_stays_in_an_app_with_the_hindi_style():
    styles = StyleResolver((("com.example.notes", "hindi"),), default=Config().refine.mode,
                           provider=lambda: "com.example.notes")
    s, p = build(styles=styles, transcriber=RemoteFinal("हलो।"))
    s.toggle()
    s.toggle()
    assert p["injector"].texts == ["हलो।"]


@pytest.mark.parametrize("backend", ["basic", "smart", "openai"])
def test_every_clean_up_tier_writes_hindi_words_in_roman_script(backend):
    cfg = RefineCfg(backend=backend, **ROMAN)
    refiner = BasicRefiner.from_cfg(cfg) if backend == "basic" else named(backend)
    fin = finalize(RAW, cfg, refiner)
    assert fin.text == CLEANED      # the danda became a full stop: the last word is Latin now
    assert fin.romanized == 13 and fin.roman_reason == ""
    assert fin.raw == RAW                      # the audit trail keeps what whisper wrote


def test_with_clean_up_off_the_words_change_script_and_nothing_else():
    fin = finalize(RAW, RefineCfg(backend="none", **ROMAN), NoneRefiner())
    assert fin.text == BARE and fin.romanized == 13    # no capital: no clean-up ran


def test_a_rejected_reply_falls_back_to_basic_and_still_comes_out_in_roman_script():
    fin = finalize(RAW, RefineCfg(backend="openai", fallback="basic", **ROMAN),
                   FakeRefiner(fallback=True))
    assert fin.used_fallback and fin.fallback_basic and fin.text == CLEANED


def test_a_raw_fallback_changes_the_script_only():
    fin = finalize(RAW, RefineCfg(backend="openai", fallback="raw", **ROMAN),
                   FakeRefiner(fallback=True))
    assert fin.used_fallback and not fin.fallback_basic and fin.text == BARE


def test_a_short_clean_line_skips_the_refiner_and_still_comes_out_in_roman_script():
    """The tier judged the line clean as it is, so it gets the capital the tier would give a
    Latin word at the start, as on Basic."""
    cfg = RefineCfg(backend="openai", hindi_script=HINDI_SCRIPT_ROMAN, skip_short_words=8)
    fin = finalize("कल की मीटिंग कैंसिल हो गई", cfg, FakeRefiner(out="SHOULD NOT BE USED"))
    assert fin.skipped == SKIP_SHORT_CLEAN
    assert fin.text == "Kal ki meeting cancel ho gayi" and fin.romanized == 6


LINE = "कल मिलते हैं"


@pytest.mark.parametrize("backend, fallback, refiner, text", [
    ("none", "raw", NoneRefiner, "kal milte hain"),                     # Off: the script only
    ("openai", "raw", lambda: FakeRefiner(fallback=True), "kal milte hain"),
    ("openai", "basic", lambda: FakeRefiner(fallback=True), "Kal milte hain."),
    ("openai", "raw", lambda: FakeRefiner(out=LINE + "।"), "Kal milte hain."),
])
def test_a_hindi_word_at_the_start_gets_a_capital_only_where_a_clean_up_ran(
        backend, fallback, refiner, text):
    cfg = RefineCfg(backend=backend, fallback=fallback, **ROMAN)
    assert finalize(LINE, cfg, refiner()).text == text


@pytest.mark.parametrize("backend", ["smart", "openai"])
def test_with_clean_up_off_a_short_line_gets_no_capital_whatever_tier_is_kept(backend):
    """Off runs the none refiner and keeps the tier for when clean-up comes back, so a short
    line still takes the short-clean skip, and like the rest of Off it changes no case."""
    cfg = RefineCfg(backend=backend, hindi_script=HINDI_SCRIPT_ROMAN, skip_short_words=8)
    fin = finalize(LINE, cfg, NoneRefiner())
    assert fin.skipped == SKIP_SHORT_CLEAN and fin.refine_backend == "none"
    assert fin.text == "kal milte hain"


def test_on_basic_an_abbreviation_and_a_double_danda_read_as_written():
    cfg = RefineCfg(backend="basic", **ROMAN)
    basic = BasicRefiner.from_cfg(cfg)
    assert finalize("डॉ. मीरा से मिलना है", cfg, basic).text == "Dr. meera se milna hai."
    assert finalize("कल पाँच बजे मिलेंगे॥", cfg, basic).text == "Kal paanch baje milenge."
    assert finalize("कल ५ बजे मिलेंगे", cfg, basic).text == "Kal 5 baje milenge."


@pytest.mark.parametrize("line, off, basic", [
    ("दवाई है।५ गोली लेना", "dawai hai. 5 goli lena", "Dawai hai. 5 goli lena."),
    # Not 4.5. Basic's own check takes 4।5 for one number and gives up: no capital, no end mark.
    ("कल 4।5 बजे आना", "kal 4. 5 baje aana", "kal 4. 5 baje aana"),
    # A sentence that is only a number: no danda is left in it, heard or added by Basic.
    ("कुल रु. 500", "kul ru. 500", "Kul ru. 500."),
    ("कमरा नं. 5", "kamra nan. 5", "Kamra nan. 5."),
    ("ठीक है. 500", "theek hai. 500", "Theek hai. 500."),
    ("ठीक है। 500।", "theek hai. 500.", "Theek hai. 500."),
    ("ठीक है। 500। चलो।", "theek hai. 500. chalo.", "Theek hai. 500. Chalo."),
    ("ठीक है. 500. चलो", "theek hai. 500. chalo", "Theek hai. 500. Chalo."),
    ("५००। ठीक है।", "500. theek hai.", "500. Theek hai."),
    ("1 ½। चलो।", "1 ½. chalo.", "1 ½. Chalo."),
])
def test_a_danda_next_to_a_number_becomes_a_full_stop_but_no_decimal_point(line, off, basic):
    """The danda becomes a full stop after a Latin word, and "hai.5" would read as .5. The original
    for Use Original takes the same step, so it could not put such a number right."""
    from sayso.pipeline import roman_original

    assert finalize(line, RefineCfg(backend="none", **ROMAN), NoneRefiner()).text == off
    cfg = RefineCfg(backend="basic", **ROMAN)
    assert finalize(line, cfg, BasicRefiner.from_cfg(cfg)).text == basic
    assert roman_original(line) == off


@pytest.mark.parametrize("line, basic", [
    ("ड\u093e\u0945क्टर से मिलना है", "Doctor se milna hai."),
    ("ड\u093e\u0945. मीरा से मिलना है", "Dr. meera se milna hai."),
    ("मुझे क\u093e\u0945फी चाहिए", "Mujhe coffee chahiye."),
    ("कल \u0906\u0945फिस जाना है और शाम को meeting है",
     "Kal office jana hai aur shaam ko meeting hai."),
    ("\u0905\u093eज बारिश है", "Aaj barish hai."),
    ("चाय \u0905\u094cर क\u0947\u093eई फल", "Chai aur koi phal."),
    ("भा\u0930\u094d\u0907 \u090f\u0947सा नह\u0902\u0940 है", "Bhai aisa nahi hai."),
    ("बड\u093e\u093c घर", "Bada ghar."),
    # The nasal mark as two signs. After ा they make no ॉ: these are हाँ and पाँच, not हॉं and पॉंच.
    ("ह\u093e\u0945\u0902, मैं प\u093e\u0945\u0902च बजे आऊँगा", "Haan, main paanch baje aaunga."),
    ("यह\u093e\u0945\u0902 आ जाओ", "Yahan aa jao."),
    ("कल ल\u093e\u0945\u0902च है", "Kal launch hai."),
    ("ह\u0945\u0902सी आ गई", "Hansi aa gayi."),
])
def test_a_sign_typed_as_two_does_not_keep_a_dictation_in_devanagari(line, basic):
    """With Hindi words in Devanagari the two signs stay, as the speech model wrote them."""
    cfg = RefineCfg(backend="basic", **ROMAN)
    fin = finalize(line, cfg, BasicRefiner.from_cfg(cfg))
    assert fin.text == basic and fin.roman_reason == ""
    cfg = dataclasses.replace(cfg, hindi_script=HINDI_SCRIPT_DEVANAGARI)
    assert finalize(line, cfg, BasicRefiner.from_cfg(cfg)).text == line + "।"


@pytest.mark.parametrize("word, spelled", [
    ("हाँ", "haan"), ("हाँजी", "haanji"), ("यहाँ", "yahan"), ("वहाँ", "wahan"), ("कहाँ", "kahan"),
    ("जहाँ", "jahan"), ("माँ", "maa"), ("गाँव", "gaon"), ("पाँच", "paanch"), ("चाँद", "chaand"),
    ("खाँसी", "khaansi"), ("आँखें", "aankhein"), ("छुट्टियाँ", "chhuttiyan"),
])
def test_a_word_with_a_nasal_after_an_a_reads_the_same_when_the_mark_is_two_signs(word, spelled):
    """Every word with ाँ or आँ in the Hindi list and in the test sets."""
    cfg = RefineCfg(backend="basic", **ROMAN)
    for heard in (word, word.replace("\u0901", "\u0945\u0902")):
        fin = finalize(f"फिर {heard} लिखो", cfg, BasicRefiner.from_cfg(cfg))
        assert fin.text == f"Phir {spelled} likho."


def test_on_basic_a_name_right_after_a_danda_leaves_no_word_in_devanagari():
    """With no space between them the Roman script step takes "है।.OTP" for a web address."""
    cfg = RefineCfg(backend="basic", **ROMAN)
    line = "यह API ठीक है।.OTP आ गया"
    assert finalize(line, cfg, BasicRefiner.from_cfg(cfg)).text == "Yeh API theek hai. .OTP aa gaya."


def test_the_refiner_is_asked_about_the_devanagari_text_and_its_guards_see_devanagari():
    """The step runs after the clean-up, so a model's word and script checks compare what it
    was given with what it wrote, both in Devanagari, exactly as before."""
    seen = []

    class Seeing(FakeRefiner):
        def refine(self, text, mode):
            seen.append(text)
            return super().refine(text, mode)

    fin = finalize(RAW, RefineCfg(backend="openai", **ROMAN), Seeing(out=REPLY))
    assert seen == [RAW] and fin.text == CLEANED


def test_the_hindi_mode_asks_for_devanagari_and_wins():
    cfg = RefineCfg(backend="openai", mode="hindi", **ROMAN)
    assert not wants_roman(cfg) and wants_roman(dataclasses.replace(cfg, mode="formal"))
    reply = "कल की मीटिंग कैंसिल हो गई, क्लाइंट को बता दो और नया टाइम भेज दो।"
    fin = finalize(RAW, cfg, FakeRefiner(out=reply))
    assert fin.text == reply and fin.romanized == 0 and fin.roman_reason == ""


def test_a_word_it_cannot_spell_leaves_the_dictation_in_devanagari_with_a_reason():
    cfg = RefineCfg(backend="basic", **ROMAN)
    fin = finalize("कल ॻप खोलो", cfg, BasicRefiner.from_cfg(cfg))
    assert fin.text == "कल ॻप खोलो।" and fin.romanized == 0
    assert fin.roman_reason == "unknown_letter"


# ---- names and the Dictionary -----------------------------------------------------------------

def vocab_file(tmp_path, body):
    path = tmp_path / "vocabulary.txt"
    path.write_text(body, encoding="utf-8")
    return path


def test_a_name_the_vocabulary_writes_in_latin_letters_is_kept_byte_for_byte(tmp_path):
    names = NameCorrector.from_path(vocab_file(tmp_path, "@Meera Iyer = मीरा अय्यर\n"))
    cfg = RefineCfg(backend="basic", **ROMAN)
    fin = finalize("मीरा अय्यर से कल बात करो", cfg, BasicRefiner.from_cfg(cfg), names=names)
    assert fin.text == "Meera Iyer se kal baat karo." and fin.names_corrected == 1
    assert fin.romanized == 4


def test_a_dictionary_word_kept_in_devanagari_stays_as_listed(tmp_path):
    path = vocab_file(tmp_path, "# sayso: added by you 2026-12-21\nसत्संग\n")
    names = NameCorrector.from_path(path)
    assert names.kept_words == ("सत्संग",) and not names   # no alias: nothing to correct
    cfg = RefineCfg(backend="basic", **ROMAN)
    fin = finalize("कल सत्संग में चलेंगे", cfg, BasicRefiner.from_cfg(cfg), names=names)
    assert fin.text == "Kal सत्संग mein chalenge." and fin.romanized == 3


def test_a_devanagari_word_with_a_heard_as_spelling_is_not_kept_and_comes_out_in_roman(
        tmp_path):
    """An entry with a heard-as spelling is a correction, not a word to keep in Devanagari."""
    path = vocab_file(tmp_path, "सत्संग = सतसंग\n")
    assert parse_vocabulary(path).kept_in_devanagari() == ()
    names = NameCorrector.from_path(path)
    assert names.kept_words == ()
    cfg = RefineCfg(backend="basic", **ROMAN)
    fin = finalize("कल सत्संग में चलेंगे", cfg, BasicRefiner.from_cfg(cfg), names=names)
    assert fin.text == "Kal satsang mein chalenge."


def test_a_starter_word_given_a_heard_as_spelling_is_listed_on_the_dictionary_page(tmp_path):
    path = tmp_path / "vocabulary.txt"
    seed_vocabulary(path)
    assert dic.read_words(path) == []
    with path.open("a", encoding="utf-8") as f:
        f.write("भेज दो = भेजदो\n")
    assert [w.word for w in dic.read_words(path)] == ["भेज दो"]
    assert parse_vocabulary(path).kept_in_devanagari() == ()   # it has a heard-as spelling


def test_a_dictionary_word_with_a_hyphen_or_a_dot_is_kept_as_listed(tmp_path):
    path = tmp_path / "vocabulary.txt"
    for word in ("ई-मेल", "डॉ.मीरा"):
        dic.add_word(path, word, today=date(2026, 12, 21))
    names = NameCorrector.from_path(path)
    assert names.kept_words == ("ई-मेल", "डॉ.मीरा")
    cfg = RefineCfg(backend="basic", **ROMAN)
    fin = finalize("ई-मेल से डॉ.मीरा को भेज दो", RefineCfg(backend="none", **ROMAN),
                   NoneRefiner(), names=names)
    assert fin.text == "ई-मेल se डॉ.मीरा ko bhej do"
    # Basic puts a space after that dot, as it does with Devanagari on; the letters of the word
    # stay exactly as listed.
    devanagari = finalize("ई-मेल से डॉ.मीरा को भेज दो", RefineCfg(backend="basic"),
                          BasicRefiner.from_cfg(cfg), names=names)
    fin = finalize("ई-मेल से डॉ.मीरा को भेज दो", cfg, BasicRefiner.from_cfg(cfg), names=names)
    assert devanagari.text == "ई-मेल से डॉ. मीरा को भेज दो।"
    assert fin.text == "ई-मेल se डॉ. मीरा ko bhej do."


def test_a_bug_reading_the_kept_words_pastes_the_devanagari_text(tmp_path, monkeypatch):
    names = NameCorrector.from_path(vocab_file(tmp_path, "सत्संग\n"))

    def broken(words):
        raise RuntimeError("bug")

    monkeypatch.setattr(convert, "_kept_index", broken)
    cfg = RefineCfg(backend="basic", **ROMAN)
    fin = finalize("कल सत्संग में चलेंगे", cfg, BasicRefiner.from_cfg(cfg), names=names)
    assert fin.text == "कल सत्संग में चलेंगे।" and fin.roman_reason == "error"
    assert fin.romanized == 0


def test_an_unclaimed_starter_word_is_not_kept_but_a_claimed_one_is(tmp_path):
    path = tmp_path / "vocabulary.txt"
    seed_vocabulary(path)
    assert NameCorrector.from_path(path).kept_words == ()   # the starter words are hints only
    dic.add_word(path, "भेज दो", today=date(2026, 12, 21))   # now the person's own word
    assert NameCorrector.from_path(path).kept_words == ("भेज दो",)
    assert "भेज दिए" in SEED_ENTRIES and "भेज दिए" not in NameCorrector.from_path(path).kept_words


def test_kept_in_devanagari_is_what_the_dictionary_page_shows_as_kept(tmp_path):
    path = tmp_path / "vocabulary.txt"
    seed_vocabulary(path)
    for word in ("सत्संग", "Kavya Labs", "भेज दिए"):
        dic.add_word(path, word, today=date(2026, 12, 21))
    with path.open("a", encoding="utf-8") as f:
        f.write("@Meera Iyer = मीरा अय्यर\nशुक्रिया\n")
    shown = [w.word for w in dic.read_words(path) if w.heard == t.KEPT_IN_DEVANAGARI]
    assert shown == ["सत्संग", "भेज दिए", "शुक्रिया"]   # file order: a claimed seed moves to the end
    assert list(parse_vocabulary(path).kept_in_devanagari()) == shown


def test_the_marker_reader_moved_to_vocabulary_and_reads_as_before(tmp_path):
    lines = ["# sayso: added from your fix 2026-12-18", "# a note", "@Meera = Mira",
             "# sayso: added by you", "", "Kavya Labs", "# sayso: added by you 2026-12-20",
             "सत्संग"]
    assert markers(lines) == {"meera": ("fix", date(2026, 12, 18)),
                              "सत्संग": ("you", date(2026, 12, 20))}
    assert dic.MARKER == "# sayso: " and dic.SOURCE_YOU == "you" and dic.SOURCE_FIX == "fix"


# ---- the session ------------------------------------------------------------------------------

def test_the_session_pastes_roman_script_and_records_a_count(tmp_path):
    s, p = build(cfg=roman_cfg(), transcriber=FakeTranscriber(text=RAW),
                 refiner=FakeRefiner(out=REPLY))
    s.toggle()
    s.toggle()
    assert p["injector"].texts == [CLEANED]
    rec = p["history"].records[0]
    assert rec["refined"] == CLEANED and rec["raw"] == RAW     # Show Original stays Devanagari
    assert rec["romanized"] == 13 and rec["roman_reason"] == ""
    assert cli.format_record(rec).endswith(f"roman:13] {CLEANED}")


def test_with_the_default_the_record_carries_no_roman_fields():
    s, p = build(transcriber=FakeTranscriber(text=RAW), refiner=FakeRefiner(out=REPLY))
    s.toggle()
    s.toggle()
    assert p["injector"].texts == [REPLY]
    assert "romanized" not in p["history"].records[0]


def test_a_hello_keeps_what_was_heard_and_offers_it_back():
    from sayso import original as o

    s, p, state = app_session(with_own_server(Config()), FakeTranscriber(text="हलो।"),
                              NoneRefiner())
    rec = p["history"].records[0]
    assert p["injector"].texts == ["hello."]
    assert rec["raw"] == "हलो।" and "romanized" not in rec     # Show Original: the words heard
    assert state.outcome().original is True                    # and Use Original brings them back
    assert s.use_original().outcome == o.COPIED and p["injector"].copied == ["हलो।"]


def test_an_app_with_the_hindi_style_keeps_devanagari():
    cfg = roman_cfg()
    front = lambda: "com.example.notes"   # noqa: E731
    resolver = StyleResolver((("com.example.notes", "hindi"),), cfg.refine.mode, provider=front)
    s, p = build(cfg=cfg, styles=resolver, transcriber=FakeTranscriber(text=RAW),
                 refiner=FakeRefiner(out=REPLY))
    s.toggle()
    s.toggle()
    assert p["refiner"].modes == ["hindi"] and p["injector"].texts == [REPLY]
    assert "romanized" not in p["history"].records[0]


def test_a_failed_conversion_pastes_devanagari_and_says_why_without_the_words():
    raw = "कल ॻप खोलो और देखो कि उसमें क्या हुआ है"
    s, p = build(cfg=roman_cfg(), transcriber=FakeTranscriber(text=raw),
                 refiner=FakeRefiner(out=raw + "।"))
    s.toggle()
    s.toggle()
    assert p["injector"].texts == [raw + "।"]
    rec = p["history"].records[0]
    assert rec["romanized"] == 0 and rec["roman_reason"] == "unknown_letter"
    assert "devanagari:unknown_letter]" in cli.format_record(rec)


class RemoteFinal:
    """A server that finished the text itself: it writes Hindi in Devanagari."""
    name = "remote"
    last_reason = ""

    def __init__(self, final, **kw):
        self.final, self.kw = final, kw

    def transcribe(self, audio, sr, language):
        return Transcript(RAW, "hi", 2.0, "remote", final_text=self.final,
                          refine_backend="ollama", **self.kw)

    def warmup(self):
        return 0.0


def test_a_remote_servers_finished_text_is_written_in_roman_script_on_the_mac():
    s, p = build(cfg=roman_cfg(), transcriber=RemoteFinal(REPLY))
    s.toggle()
    s.toggle()
    assert p["injector"].texts == [CLEANED]
    rec = p["history"].records[0]
    assert rec["romanized"] == 13 and rec["roman_reason"] == ""


@pytest.mark.parametrize("kw, text", [
    ({}, "Kal ki meeting cancel ho gayi"),                                # the server cleaned it
    ({"refine_skipped": SKIP_SHORT_CLEAN}, "Kal ki meeting cancel ho gayi"),   # judged clean
    ({"used_fallback": True}, "kal ki meeting cancel ho gayi"),           # its fallback
    ({"refine_skipped": "yield:gpu_busy"}, "kal ki meeting cancel ho gayi"),  # it gave way
])
def test_a_remote_text_gets_capitals_where_the_servers_clean_up_had_it(kw, text):
    s, p = build(cfg=roman_cfg(), transcriber=RemoteFinal("कल की मीटिंग कैंसिल हो गई", **kw))
    s.toggle()
    s.toggle()
    assert p["injector"].texts == [text]


@pytest.mark.parametrize("sent, pasted", [
    ("500।", "500."), ("12 34 56।", "12 34 56."), ("५००।", "500."), ("500", "500"),
    ("Thank you.", "Thank you."),
])
def test_a_remote_text_that_is_only_a_number_ends_in_a_full_stop_too(sent, pasted):
    s, p = build(cfg=roman_cfg(), transcriber=RemoteFinal(sent))
    s.toggle()
    s.toggle()
    assert p["injector"].texts == [pasted]


def test_a_remote_text_gets_the_macs_names_first_then_roman_script(tmp_path):
    names = NameCorrector.from_path(vocab_file(tmp_path, "@Meera Iyer = मीरा अय्यर\nसत्संग\n"))
    assert names.kept_words == ("सत्संग",)
    s, p = build(cfg=roman_cfg(), transcriber=RemoteFinal("मीरा अय्यर से कल सत्संग में बात करो।"),
                 names=names)
    s.toggle()
    s.toggle()
    assert p["injector"].texts == ["Meera Iyer se kal सत्संग mein baat karo."]
    rec = p["history"].records[0]
    assert rec["names_corrected"] == 1 and rec["romanized"] == 5


# ---- Use Original -----------------------------------------------------------------------------

def app_session(cfg, transcriber, refiner=None, **kw):
    """A session as the menu bar app leaves it, with a Use Original that sees no field (it only
    copies), and the bar's state reading each record."""
    from fakes import FakeLater
    from sayso.app.state import AppState
    from sayso.original import UseOriginal

    state = AppState("Fn")
    state.ready()
    s, p = build(cfg=cfg, transcriber=transcriber, refiner=refiner or FakeRefiner(),
                 originals=UseOriginal(None, later=FakeLater()), on_record=state.observe_record,
                 **kw)
    s.toggle()
    s.toggle()
    return s, p, state


def test_use_original_puts_back_the_words_before_clean_up_in_roman_script_with_no_capital():
    from sayso import original as o

    s, p, state = app_session(roman_cfg(), FakeTranscriber(text=RAW), FakeRefiner(out=REPLY))
    assert p["injector"].texts == [CLEANED]
    rec = p["history"].records[0]
    assert rec["raw"] == RAW and "original_same" not in rec   # Show Original stays Devanagari
    assert s.originals.original_of(CLEANED) == BARE and state.outcome().original is True
    assert s.use_original().outcome == o.COPIED and p["injector"].copied == [BARE]


def test_the_original_gets_no_capital_where_the_clean_up_gave_the_paste_one():
    """The clean-up changed nothing but the capital: the original is the words as heard, so it
    differs from the paste only there. The bar does not offer it for that alone, and the shortcut
    still puts it back."""
    from sayso import original as o

    s, p, state = app_session(roman_cfg(), FakeTranscriber(text=LINE + "।"),
                              FakeRefiner(out=LINE + "।"))
    assert p["injector"].texts == ["Kal milte hain."]
    assert s.originals.original_of("Kal milte hain.") == "kal milte hain."
    assert state.outcome().original is False and p["history"].records[0]["original_same"] is True
    assert s.use_original().outcome == o.COPIED and p["injector"].copied == ["kal milte hain."]


def test_the_bar_offers_no_original_for_an_end_mark_the_clean_up_added():
    s, p, state = app_session(roman_cfg(skip_short_words=0), FakeTranscriber(text=LINE),
                              FakeRefiner(out=LINE + "।"))
    assert p["injector"].texts == ["Kal milte hain."]
    assert s.originals.original_of("Kal milte hain.") == "kal milte hain"
    assert state.outcome().original is False


def test_the_bar_offers_the_original_when_a_statement_became_a_question():
    said = "मैंने रिपोर्ट देख ली है, सब ठीक लग रहा है। क्या कमाल का मैच था।"
    s, p, state = app_session(roman_cfg(), FakeTranscriber(text=said),
                              FakeRefiner(out=said[:-1] + "?"))
    assert p["injector"].texts[0].endswith("match tha?")
    assert s.originals.original_of(p["injector"].texts[0]).endswith("match tha.")
    assert state.outcome().original is True and "original_same" not in p["history"].records[0]


@pytest.mark.parametrize("line, hindi_script, pasted, original", [
    ("ek .Md file chahiye", HINDI_SCRIPT_DEVANAGARI,
     "Ek. Md file chahiye.", "ek .Md file chahiye"),
    ("ek .Md file chahiye", HINDI_SCRIPT_ROMAN,
     "Ek. Md file chahiye.", "ek .Md file chahiye"),
    ("फाइल देखो .पीडीएफ में", HINDI_SCRIPT_DEVANAGARI,
     "फाइल देखो। पीडीएफ में।", "फाइल देखो .पीडीएफ में"),
    ("फाइल देखो .पीडीएफ में", HINDI_SCRIPT_ROMAN,
     "File dekho. PDF mein.", "file dekho .PDF mein"),
])
def test_the_bar_offers_the_original_when_basic_took_a_names_full_stop(
        line, hindi_script, pasted, original):
    """Nothing in the text tells .Md from a slipped full stop (" .Then"), so Basic ends a sentence
    there, and the bar offers the original."""
    from sayso import original as o

    cfg = dataclasses.replace(Config(), refine=dataclasses.replace(
        Config().refine, hindi_script=hindi_script))
    s, p, state = app_session(cfg, FakeTranscriber(text=line), BasicRefiner.from_cfg(cfg.refine))
    assert p["injector"].texts == [pasted]
    assert state.outcome().original is True
    assert s.use_original().outcome == o.COPIED and p["injector"].copied == [original]


def test_with_clean_up_off_the_original_in_roman_script_is_the_paste_so_none_is_offered():
    """The same check as in Devanagari, after the step: Off changed nothing but the script, and
    the danda after the last word is a full stop in both."""
    from sayso import original as o

    s, p, state = app_session(roman_cfg(), FakeTranscriber(text=LINE + "।"), NoneRefiner())
    assert p["injector"].texts == ["kal milte hain."]
    rec = p["history"].records[0]
    assert rec["raw"] == LINE + "।" and rec["original_same"] is True
    assert state.outcome().original is False   # the bar offers no Use Original
    assert s.use_original().outcome == o.SAME and p["injector"].copied == []


def test_with_clean_up_off_an_english_line_ending_in_a_danda_has_nothing_to_put_back():
    """No Hindi word to write, but the danda after the last word is a full stop in the paste,
    and so in the original too."""
    from sayso import original as o

    s, p, state = app_session(roman_cfg(), FakeTranscriber(text="meeting at five।"),
                              NoneRefiner())
    assert p["injector"].texts == ["meeting at five."]
    assert p["history"].records[0]["original_same"] is True and state.outcome().original is False
    assert s.use_original().outcome == o.SAME


def test_the_original_is_compared_with_the_paste_as_use_original_compares_them():
    """Spaces at the ends aside: whisper starts its text with one, and with clean-up Off that
    space is all that tells the original from the paste."""
    s, p, state = app_session(roman_cfg(), FakeTranscriber(text=" " + LINE + "।"),
                              NoneRefiner())
    assert p["injector"].texts == ["kal milte hain."]
    assert p["history"].records[0]["original_same"] is True and state.outcome().original is False


def test_a_dictation_in_devanagari_keeps_the_record_it_had():
    """The default writes no new field: the bar compares a Devanagari dictation's original from
    its record (app/state.py)."""
    s, p, state = app_session(with_own_server(Config()), FakeTranscriber(text=LINE + "।"),
                              NoneRefiner())
    rec = p["history"].records[0]
    assert p["injector"].texts == [LINE + "।"] and state.outcome().original is False
    assert not {"romanized", "roman_reason", "original_same"} & rec.keys()


def test_the_original_changes_only_in_script_and_in_the_marks_that_follow_it():
    from sayso.pipeline import roman_original

    unknown = "कल ॻप खोलो. ठीक है."   # a letter the step does not know: it fails closed
    assert roman_original(unknown) == unknown
    assert roman_original("Okay, thank you।") == "Okay, thank you."   # no Hindi word to write
    assert roman_original("कल  मिलते हैं , ठीक है ।") == "kal  milte hain , theek hai ."


@pytest.mark.parametrize("reason", ["guard", "error"])
def test_when_the_step_stops_on_its_guard_or_a_bug_the_original_is_as_heard(monkeypatch, reason):
    """Marks included: no full stop after a Devanagari word becomes a danda."""
    from sayso.pipeline import roman_original

    def broken(*args, **kwargs):
        raise RuntimeError("bug")

    if reason == "guard":
        monkeypatch.setattr(convert, "_convert", lambda segment: ("two words", False))
    else:
        monkeypatch.setattr(convert, "_pieces", broken)
    heard = "कल मिलते हैं. ठीक है."
    assert convert.to_roman(heard).reason == reason
    assert roman_original(heard) == heard


def test_the_sessions_original_corrects_no_name_and_uses_the_dictionary_it_holds_now(tmp_path):
    """The original is the words as heard, so no name is corrected in it, and the Dictionary is
    the one the session holds when it writes one: the window gives it a new one on every save
    (app/home/dictionary.py, apply_to_session)."""
    names = NameCorrector.from_path(vocab_file(tmp_path, "@Meera Iyer = मीरा अय्यर\nसत्संग\n"))
    s, _ = build(cfg=roman_cfg(), names=names)
    assert s.roman_original("um मीरा अय्यर को call करो") == "um meera ayyar ko call karo"
    assert s.roman_original("कल सत्संग में चलेंगे।") == "kal सत्संग mein chalenge."
    s.names = NameCorrector.from_path(vocab_file(tmp_path, "@Meera Iyer = मीरा अय्यर\n"))
    assert s.roman_original("कल सत्संग में चलेंगे।") == "kal satsang mein chalenge."


def test_an_app_with_the_hindi_style_keeps_its_original_in_devanagari_too():
    cfg = roman_cfg()
    front = lambda: "com.example.notes"   # noqa: E731
    resolver = StyleResolver((("com.example.notes", "hindi"),), cfg.refine.mode, provider=front)
    s, p, _ = app_session(cfg, FakeTranscriber(text=RAW), FakeRefiner(out=REPLY),
                          styles=resolver)
    assert p["injector"].texts == [REPLY] and s.originals.original_of(REPLY) == RAW


def test_a_bug_writing_the_original_keeps_it_as_heard_and_never_costs_the_paste(monkeypatch):
    from sayso import session as session_module

    def broken(original, kept=()):
        raise RuntimeError("bug")

    monkeypatch.setattr(session_module, "roman_original", broken)
    s, p, _ = app_session(roman_cfg(), FakeTranscriber(text=RAW), FakeRefiner(out=REPLY))
    rec = p["history"].records[0]
    assert rec["status"] == "ok" and p["injector"].texts == [CLEANED]
    assert s.originals.original_of(CLEANED) == RAW


def test_a_remote_dictations_original_is_written_in_roman_script_too(tmp_path):
    names = NameCorrector.from_path(vocab_file(tmp_path, "सत्संग\n"))
    s, p, _ = app_session(roman_cfg(), RemoteFinal(REPLY), names=names)
    assert p["injector"].texts == [CLEANED] and s.originals.original_of(CLEANED) == BARE
    assert s.roman_original("कल सत्संग में चलेंगे।") == "kal सत्संग mein chalenge."


# ---- the terminal line ------------------------------------------------------------------------

def test_the_terminal_line_tags_a_count_or_a_reason_and_never_a_word():
    base = {"status": "ok", "refined": "Kal milte hain.", "latency_ms": {"total": 1300}}
    assert cli.format_record({**base, "romanized": 3, "roman_reason": ""}) == \
        "[ok 1.3s roman:3] Kal milte hain."
    assert cli.format_record({**base, "romanized": 0, "roman_reason": "guard"}) == \
        "[ok 1.3s devanagari:guard] Kal milte hain."
    assert cli.format_record({**base, "romanized": 0, "roman_reason": ""}) == \
        "[ok 1.3s] Kal milte hain."
    assert cli.format_record(base) == "[ok 1.3s] Kal milte hain."   # the setting off
