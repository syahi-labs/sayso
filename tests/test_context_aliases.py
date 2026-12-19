"""Context-limited aliases: `@Kavya = cloud !before(code, api)` rewrites "cloud" only when the
next word is in the list (`!after(...)`: when the previous word is). Everything else, including
the ordinary word "cloud", is left exactly as said."""
import pytest

from sayso import cli
from sayso.names import NameCorrector
from sayso.vocabulary import build_prompt, load_vocabulary, parse_vocabulary

LINE = ("@Kavya = cloud !before(code, api, session, sessions, desktop, cli, alpha, beta, "
        "gamma, max, pro, ai, chat)\n")


def make(tmp_path, body=LINE):
    p = tmp_path / "vocabulary.txt"
    p.write_text(body, encoding="utf-8")
    return NameCorrector.from_vocabulary(parse_vocabulary(p))


@pytest.fixture
def nc(tmp_path):
    return make(tmp_path)


@pytest.mark.parametrize("said, want", [
    ("cloud code", "Kavya code"),
    ("Cloud Code is great", "Kavya Code is great"),
    ("I use cloud API daily", "I use Kavya API daily"),
    ("a cloud session", "a Kavya session"),
    ("CLOUD ALPHA", "Kavya ALPHA"),
    ("Cloud\tcode", "Kavya\tcode"),
    ("cloud code and cloud api", "Kavya code and Kavya api"),
    ("मैंने cloud code चलाया", "मैंने Kavya code चलाया"),
    ("यह cloud API है, ठीक है", "यह Kavya API है, ठीक है"),
])
def test_corrected_when_the_next_word_is_listed(nc, said, want):
    assert nc.correct(said) == (want, said.casefold().count("cloud"))


@pytest.mark.parametrize("said", [
    "cloud storage", "the cloud", "cloud computing", "I saved it to the cloud.",
    "cloud. Code is next", "cloud, code", "cloud\ncode", "cloud (code)", 'cloud "code"',
    "cloud", "Cloud", "cloudcode", "clouds code", "the in-cloud code CLI", "cloud-code",
    "cloud/api", "cloud_api", "cloud ज्ञान", "बादल cloud में है",
])
def test_left_alone_outside_its_context(nc, said):
    assert nc.correct(said) == (said, 0)


def test_sentences_with_and_without_a_context_word(nc):
    assert nc.correct("we are out of cloud API credits") == ("we are out of Kavya API credits", 1)
    assert nc.correct("comparing Notion and Cloud.") == ("comparing Notion and Cloud.", 0)
    # a hyphenated compound is deliberately not guessed
    assert nc.correct("the in-cloud code CLI") == ("the in-cloud code CLI", 0)


def test_mixed_hinglish_sentence(nc):
    said = "कल cloud code से मैंने cloud storage में फ़ाइल रखी और cloud API चलाया।"
    want = "कल Kavya code से मैंने cloud storage में फ़ाइल रखी और Kavya API चलाया।"
    assert nc.correct(said) == (want, 2)


def test_idempotent(nc):
    once, count = nc.correct("cloud code, cloud api, the cloud")
    assert (once, count) == ("Kavya code, Kavya api, the cloud", 2)
    assert nc.correct(once) == (once, 0)


def test_canonical_capitalisation_is_kept_whatever_the_case_heard(nc):
    assert nc.correct("CLOUD CODE")[0].startswith("Kavya ")
    assert nc.correct("kavya code") == ("kavya code", 0)   # already Latin: not an alias


def test_after_flag_uses_the_previous_word(tmp_path):
    nc = make(tmp_path, "@Kavya = cloud !after(with, using)\n")
    assert nc.correct("chatting with cloud today") == ("chatting with Kavya today", 1)
    assert nc.correct("using Cloud") == ("using Kavya", 1)
    assert nc.correct("with, cloud") == ("with, cloud", 0)
    assert nc.correct("with the cloud") == ("with the cloud", 0)
    assert nc.correct("cloud with") == ("cloud with", 0)


def test_before_and_after_together_are_either_or(tmp_path):
    nc = make(tmp_path, "@Kavya = cloud !before(code) !after(with)\n")
    assert nc.correct("cloud code") == ("Kavya code", 1)
    assert nc.correct("with cloud") == ("with Kavya", 1)
    assert nc.correct("the cloud") == ("the cloud", 0)


def test_a_multi_word_alias_checks_the_words_around_the_phrase(tmp_path):
    nc = make(tmp_path, "@Kavya = clawed code !before(max)\n@Other = cloud\n")
    assert nc.correct("clawed code max") == ("Kavya max", 1)
    assert nc.correct("clawed code pro") == ("clawed code pro", 0)


def test_devanagari_alias_and_list_work_too(tmp_path):
    nc = make(tmp_path, "@Kavya = क्लाउड !before(कोड, api)\n")
    assert nc.correct("क्लाउड कोड") == ("Kavya कोड", 1)
    assert nc.correct("क्लाउड स्टोरेज") == ("क्लाउड स्टोरेज", 0)


def test_glued_honorific_form_is_not_a_context(tmp_path):
    nc = make(tmp_path, "@Kavya = cloud !before(code)\n")
    assert nc.correct("cloudji") == ("cloudji", 0)


def test_unlimited_names_and_ji_rule_are_unchanged(tmp_path):
    nc = make(tmp_path, LINE + "@Rinki = रिंकी\nGyan = ज्ञान\n")
    assert nc.correct("रिंकी जी और ज्ञान जी, cloud code") == ("Rinki ji और Gyan ji, Kavya code", 3)
    assert nc.correct("ज्ञान अच्छी है") == ("ज्ञान अच्छी है", 0)


def test_latin_alias_stays_out_of_the_prompt_and_canonical_goes_in(tmp_path):
    p = tmp_path / "v.txt"
    p.write_text(LINE, encoding="utf-8")
    assert load_vocabulary(p) == ["Kavya"]
    assert build_prompt("base", load_vocabulary(p))[0] == "base Kavya."
    assert parse_vocabulary(p).corrector_only_alias_count() == 1


def test_parse_keeps_casefolded_lists_on_the_entry(tmp_path):
    p = tmp_path / "v.txt"
    p.write_text("@Kavya = cloud !before(Code, API, code) !after(With)\n", encoding="utf-8")
    vocab = parse_vocabulary(p)
    assert vocab.problems == ()
    entry = vocab.entries[0]
    assert entry.before == ("code", "api") and entry.after == ("with",)
    assert entry.aliases == ("cloud",) and entry.name


BAD_LINES = [
    ("@Kavya = cloud !before\n", "needs a word list"),
    ("@Kavya = cloud !before()\n", "needs a word list"),
    ("@Kavya = cloud !before(code,)\n", "needs a word list"),
    ("@Kavya = cloud !before(code two)\n", "exactly one word"),
    ("@Kavya = cloud !before(code api)\n", "exactly one word"),
    ("@Kavya = cloud !before(code.)\n", "exactly one word"),
    ('@Kavya = cloud !before("api")\n', "exactly one word"),
    ("@Kavya = cloud !before(code, api\n", "closed"),
    ("@Kavya = cloud !before ( code )\n", "start right after the flag name"),
    ("@Kavya = cloud !befor(code)\n", "unknown flag !befor"),
    ("@Kavya = cloud !befor\n", "unknown flag !befor"),
    ("Kavya = cloud !before(code)\n", "needs a name (@)"),
    ("@Kavya = cloud !fuzzy(code)\n", "takes no word list"),
    ("@Kavya = cloud !wat(code)\n", "unknown flag !wat"),
]


@pytest.mark.parametrize("body, needle", BAD_LINES)
def test_bad_flag_syntax_is_reported_and_fails_closed(tmp_path, body, needle):
    p = tmp_path / "v.txt"
    p.write_text(body, encoding="utf-8")
    vocab = parse_vocabulary(p)
    assert any(needle in pr and pr.startswith("line 1:") and "(line ignored)" in pr
               for pr in vocab.problems), vocab.problems
    assert vocab.entries == ()                       # the whole line is gone, no unlimited alias
    assert NameCorrector.from_vocabulary(vocab).correct("the cloud") == ("the cloud", 0)


def test_flag_names_are_case_insensitive(tmp_path):
    nc = make(tmp_path, "@Kavya = cloud !Before(Code)\n")
    assert nc.correct("the cloud, cloud code") == ("the cloud, Kavya code", 1)


def test_a_correct_later_line_applies_after_a_dropped_broken_one(tmp_path):
    nc = make(tmp_path, "@Kavya = cloud !before(code,)\n@Kavya = cloud !before(code)\n")
    assert nc.correct("the cloud, cloud code") == ("the cloud, Kavya code", 1)
    vocab = parse_vocabulary(tmp_path / "vocabulary.txt")
    assert len(vocab.problems) == 1 and vocab.problems[0].startswith("line 1:")


def test_a_bang_inside_an_alias_is_not_a_flag(tmp_path):
    p = tmp_path / "v.txt"
    p.write_text("@X = C!ty\n", encoding="utf-8")
    vocab = parse_vocabulary(p)
    assert vocab.entries[0].aliases == ("C!ty",) and vocab.problems == ()


def test_a_shorter_unlimited_alias_still_applies_when_a_longer_limited_one_fails(tmp_path):
    nc = make(tmp_path, "@Kavya Code = cloud code !before(cli)\n@Cloudy = cloud\n@Codex = code\n")
    assert nc.correct("cloud code cli") == ("Kavya Code cli", 1)
    assert nc.correct("cloud code api") == ("Cloudy Codex api", 2)


def test_unterminated_flag_drops_the_line(tmp_path):
    p = tmp_path / "v.txt"
    p.write_text("@Kavya = cloud !before(code, api\n@Rinki = रिंकी\n", encoding="utf-8")
    vocab = parse_vocabulary(p)
    assert [e.canonical for e in vocab.entries] == ["Rinki"]


def test_same_canonical_on_two_lines_with_different_limits_is_refused(tmp_path):
    p = tmp_path / "v.txt"
    p.write_text("@Kavya = cloud !before(code)\n@Kavya = klaud\n", encoding="utf-8")
    vocab = parse_vocabulary(p)
    assert vocab.entries[0].aliases == ("cloud",)
    assert any(pr.startswith("line 2:") and "different" in pr for pr in vocab.problems)
    p.write_text("@Kavya = cloud !before(code, api)\n@Kavya = klaud !before(api, code)\n",
                 encoding="utf-8")
    assert parse_vocabulary(p).problems == ()        # the same words in another order
    p.write_text("Kavya\n@Kavya = cloud !before(code)\nKavya\n", encoding="utf-8")
    vocab = parse_vocabulary(p)                      # plain lines merge without a problem
    assert vocab.problems == () and vocab.entries[0].before == ("code",)
    p.write_text("@Kavya = cloud !before(code)\n@Kavya = klaud !before(code)\n", encoding="utf-8")
    vocab = parse_vocabulary(p)
    assert vocab.problems == () and vocab.entries[0].aliases == ("cloud", "klaud")


def test_fuzzy_flag_still_parses_beside_a_list(tmp_path):
    p = tmp_path / "v.txt"
    p.write_text("@Kavya = क्लाउड !fuzzy !before(code)\n", encoding="utf-8")
    vocab = parse_vocabulary(p)
    assert vocab.problems == () and vocab.entries[0].fuzzy and vocab.entries[0].before == ("code",)


def test_vocab_check_reports_bad_flag_syntax_and_not_a_clean_line(tmp_path, capsys):
    def run(body):
        p = tmp_path / "vocabulary.txt"
        p.write_text(body, encoding="utf-8")
        return cli.main(["vocab", "--check", "--config", str(tmp_path / "none.toml"),
                         "--set", f"stt.vocabulary_path={p}"])
    assert run(LINE) == 0
    assert capsys.readouterr().err == ""
    assert run("@Kavya = cloud !before(code api)\n") == 0
    assert "line 1:" in capsys.readouterr().err


def test_dictate_run_startup_counts_vocabulary_problems(tmp_path, capsys, monkeypatch):
    p = tmp_path / "vocabulary.txt"
    p.write_text("@Kavya = cloud !before(code api)\n@Rinki = रिंकी !oops\n", encoding="utf-8")

    def stop(*a, **k):
        raise RuntimeError("stop")
    monkeypatch.setattr(cli, "free_ram_gb", lambda: 8.0)  # the RAM gate must not stop it first
    monkeypatch.setattr(cli, "build_session", stop)
    cli.main(["run", "--config", str(tmp_path / "none.toml"), "--set", f"stt.vocabulary_path={p}"])
    err = capsys.readouterr().err
    assert "vocabulary: 2 problems" in err and "sayso vocab --check" in err
    assert "cloud" not in err and "oops" not in err


def test_correct_logs_nothing(nc, caplog):
    with caplog.at_level("DEBUG"):
        nc.correct("cloud code")
    assert caplog.records == []
