"""One name for each clean-up level. A person reads Off, Light and Polished, in the app, in the
terminal and on every page. "basic" and "smart" are what the settings file calls two of them
(refine.backend), and they stay there."""
import ast
import dataclasses
import re

import pytest

from sayso import cli, doctor, fixcounts
from sayso.app import menu_model as mm, settings, smart
from sayso.app.home import model as m, text as t
from sayso.app.state import AppState
from sayso.config import Config, load_config
from sayso.refine import smart_model
from test_docs import PAGES, ROOT, read

OLD_NAME = re.compile(r"\b(Basic|Smart)\b")
ANY_CASE = re.compile(r"\b(basic|smart)\b", re.I)
# How a sentence may still say them: as a value of the settings file, or as the name of the part
# that `uv sync` installs.
AS_A_VALUE = re.compile(r'"(basic|smart)"|--extra smart')
# Pages, and what GitHub shows: the forms for an issue and the steps of a run.
SHOWN = [*PAGES, *(str(p.relative_to(ROOT)) for p in sorted((ROOT / ".github").rglob("*.yml")))]
# The word list that writes Hindi in Roman script. Its words are what people dictate.
WORD_LIST = ROOT / "src" / "sayso" / "roman" / "english.py"


def refine(**kw) -> Config:
    return dataclasses.replace(Config(), refine=dataclasses.replace(Config().refine, **kw))


def level_in_the_window(cfg: Config) -> str:
    return t.STRENGTH_TITLES[m.styles_page(cfg).strength]


def ticked_in_the_menu(cfg: Config) -> list[str]:
    items = mm.build_menu(AppState("Fn").snapshot(), cfg, smart_present=True,
                          login_status=mm.LOGIN_OFF, setup_complete=True)
    return [i.title for i in items if i.action.startswith(mm.ACT_TIER) and i.checked]


@pytest.mark.parametrize("backend, name", [("basic", "Light"), ("smart", "Polished")])
def test_the_menu_ticks_the_name_that_the_window_shows(backend, name):
    cfg = refine(backend=backend)
    assert ticked_in_the_menu(cfg) == [level_in_the_window(cfg)] == [name]


def test_the_menu_offers_the_names_of_the_window():
    assert [settings.tier_title(tier, True) for tier in settings.TIERS] == ["Light", "Polished"]
    assert list(t.STRENGTH_TITLES.values()) == ["Off", "Light", "Polished"]
    assert settings.tier_title(settings.TIER_SMART, False) == "Polished (397 MB Download)…"


@pytest.mark.parametrize("file, level, ticked", [
    ('[refine]\nbackend = "basic"\n', "Light", ["Light"]),
    ('[refine]\nbackend = "smart"\n', "Polished", ["Polished"]),
    ('[refine]\nbackend = "smart"\nstrength = "off"\n', "Off", []),
    ('[refine]\nbackend = "none"\n', "Off", []),
    ('[refine]\nbackend = "smart"\nstrength = "polished"\n', "Polished", ["Polished"]),
    # The strength alone does not say what cleans up: docs/clean-up.md, under Off.
    ('[refine]\nstrength = "polished"\n', "Light", ["Light"]),
])
def test_an_old_settings_file_means_what_it_meant(tmp_path, file, level, ticked):
    path = tmp_path / "config.toml"
    path.write_text(file, encoding="utf-8")
    cfg = load_config(path)
    assert level_in_the_window(cfg) == level and ticked_in_the_menu(cfg) == ticked


def texts(path) -> list[tuple[int, str]]:
    """Every string in a file of the code, but not the ones that only explain it."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    notes = {id(node.value) for node in ast.walk(tree)
             if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)}
    return [(node.lineno, node.value) for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in notes]


def old_name_in(text: str) -> bool:
    """A sentence may say the values. A string without a space is a value, a key or a file name."""
    return bool(OLD_NAME.search(text)
                or " " in text and ANY_CASE.search(AS_A_VALUE.sub(" ", text)))


@pytest.mark.parametrize("text, old", [
    ("Smart", True), ("Downloading Smart… ", True), ("the Basic clean-up", True),
    ("smart clean-up unavailable (", True), ("Basic (Light)", True),
    ("smart", False), ("settings.smart", False), ("sayso-smart-v3-q4_k_m.gguf", False),
    ("uv sync --extra whispercpp --extra smart", False), ('Set refine.backend to "basic"', False),
    ("Polished", False), ("a smartphone", False),
])
def test_what_counts_as_an_old_name(text, old):
    assert old_name_in(text) is old


def test_no_text_in_the_code_uses_an_old_name():
    files = [p for folder in ("src", "scripts", "packaging") for p in (ROOT / folder).rglob("*.py")]
    assert len(files) > 80 and WORD_LIST in files
    found = [f"{p.relative_to(ROOT)}:{line}: {text[:80]}" for p in files if p != WORD_LIST
             for line, text in texts(p) if old_name_in(text)]
    assert not found, "\n".join(found)


def as_read(page: str) -> str:
    """A page without its code, and without where its links lead."""
    page = re.sub(r"(?ms)^```.*?^```", " ", page)
    page = re.sub(r"(?m)^ {4,}.*$", " ", page)
    page = re.sub(r"`[^`\n]*`", " ", page)
    page = re.sub(r"\]\([^)\s]*\)", "]", page)
    return re.sub(r'<a name="[^"]*"></a>', " ", page)


@pytest.mark.parametrize("name", SHOWN)
def test_no_page_uses_an_old_name(name):
    page = read(name)
    if name.endswith(".md"):   # the rest is YAML with commands in it
        assert not ANY_CASE.search(as_read(page)), ANY_CASE.search(as_read(page))
    assert not OLD_NAME.search(page), OLD_NAME.search(page)


# The anchors GitHub made of the headings that had an old name, and the headings of today. A link
# from an issue, or from a page of somebody else, still leads to the right place.
HEADINGS = [
    ("docs/clean-up.md", "basic-and-smart-in-short", "Off, Light and Polished in short"),
    ("docs/clean-up.md", "basic-in-detail", "Light in detail"),
    ("docs/clean-up.md", "smart-in-detail", "Polished in detail"),
    ("docs/clean-up.md", "what-every-tier-does", "What every level does"),
    ("PRIVACY.md", "smart-clean-up-optional", "Polished clean-up (optional)"),
    ("THIRD_PARTY_NOTICES.md", "the-smart-clean-up-model", "The Polished clean-up model"),
    ("packaging/README.md", "llamacpp-is-in-the-app-smart-clean-up",
     "llama.cpp is in the app (Polished clean-up)"),
]


@pytest.mark.parametrize("name, old, title", HEADINGS)
def test_a_link_to_a_heading_with_a_new_name_still_works(name, old, title):
    page = read(name)
    assert re.search(rf'^<a name="{re.escape(old)}"></a>\n\n#+ {re.escape(title)}$', page, re.M)
    assert page.count(f'"{old}"') == 1


@pytest.mark.parametrize("name", ["docs/settings.md", "docs/clean-up.md"])
def test_a_page_about_the_settings_file_says_once_which_value_is_which_level(name):
    said = re.findall(r'`"?(\w+)"?` is (Off|Light|Polished)\b', read(name))
    assert sorted(said) == [("basic", "Light"), ("none", "Off"), ("smart", "Polished")]
    for backend, level in said:
        assert level_in_the_window(refine(backend=backend)) == level


def test_the_downloaded_file_is_the_polished_clean_up_model_and_keeps_its_name():
    assert smart.SmartSource.noun == smart_model.LABEL == "Polished clean-up model"
    assert smart_model.FILENAME == "sayso-smart-v3-q4_k_m.gguf"
    for name in ("docs/install.md", "PRIVACY.md", "THIRD_PARTY_NOTICES.md"):
        assert "Polished clean-up model" in read(name) and smart_model.FILENAME in read(name), name


def test_doctor_names_its_two_lines_after_the_level():
    names = [c.name for c in doctor._smart_checks(refine(backend="smart"), {
        "smart_model": lambda folder: None, "smart_runtime": lambda: {"installed": False}})]
    assert names == ["polished_model", "polished_runtime"]


def test_the_counts_keep_their_labels_in_the_file_and_show_the_names(tmp_path):
    """`sayso stats`. An old file of counts goes on as it is."""
    counts = fixcounts.FixCounts(tmp_path / fixcounts.FILE_NAME)
    for backend in ("basic", "smart", "openai", "server:x", "none", "new"):
        counts.observe({"status": "ok", "injected": True, "refine_backend": backend,
                        "stt_backend": "whispercpp"})
    assert set(counts.load()["weeks"][counts.current_week()]["tiers"]) == {
        "basic", "smart", "power", "server", "none", "other"}
    line = next(x for x in fixcounts.report(counts) if x.startswith("by clean-up level this week: "))
    shown = [re.sub(r" \d+ of 1 \(\d+%\)$", "", part) for part in line.partition(": ")[2].split(", ")]
    assert sorted(shown) == ["Light", "Off", "Polished", "other", "speech server", "your own server"]


def test_a_fallback_line_in_the_terminal_says_light(capsys):
    cli.say_ollama_removed(dataclasses.replace(Config(), ollama_removed=True))
    said = capsys.readouterr().err
    assert "so Light runs" in said and '"basic" (Light)' in said and '"smart" (Polished)' in said
