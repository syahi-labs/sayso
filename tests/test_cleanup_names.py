"""One name for each clean-up level. A person reads Off, Light and Polished, in the app, in the
terminal and on every page. "basic" and "smart" are what the settings file calls two of them
(refine.backend), and they stay there."""
import ast
import dataclasses
import os
import re

import pytest

from sayso import cli, doctor, fixcounts
from sayso.app import menu_model as mm, settings, smart
from sayso.app.home import model as m, text as t
from sayso.app.state import AppState
from sayso.config import Config, load_config
from sayso.factories import make_refiner
from sayso.refine import smart_model
from test_docs import PAGES, ROOT, read

OLD_NAME = re.compile(r"\b(Basic|Smart)\b")
ANY_CASE = re.compile(r"\b(basic|smart)\b", re.I)
# How a text may still say them: as a value, if it names the setting too, and as the name of the
# part that `uv sync` installs.
AS_A_VALUE = re.compile(r'"(basic|smart)"|(?<=refine\.backend=)(basic|smart)\b')
AS_A_PART = "--extra smart"
# A value, a key or a file name by itself.
CODE = re.compile(r"[a-z0-9_.-]+")


def every_page() -> list[str]:
    """Every .md file of the repository. None is left out, only folders that do not belong to it:
    the hidden ones of git and other tools, and what a build makes."""
    found = []
    for folder, inside, files in os.walk(ROOT):
        inside[:] = [name for name in inside if name == ".github"
                     or not name.startswith(".") and name not in ("build", "dist")]
        found += [os.path.relpath(os.path.join(folder, name), ROOT) for name in files
                  if name.endswith(".md")]
    return sorted(found)


# The pages, what GitHub shows (the forms for an issue and the steps of a run), and the file of the
# code to which docs/settings.md sends people for every setting.
SHOWN = [*every_page(), *(str(p.relative_to(ROOT)) for p in sorted((ROOT / ".github").rglob("*.yml"))),
         "src/sayso/config.py"]
# The word list that writes Hindi in Roman script. Its words are what people dictate.
WORD_LIST = ROOT / "src" / "sayso" / "roman" / "english.py"


def refine(**kw) -> Config:
    return dataclasses.replace(Config(), refine=dataclasses.replace(Config().refine, **kw))


def from_file(folder, *lines) -> Config:
    path = folder / "config.toml"
    path.write_text("\n".join(["[refine]", *lines]) + "\n", encoding="utf-8")
    return load_config(path)


def level_in_the_window(cfg: Config) -> str:
    return t.STRENGTH_TITLES[m.styles_page(cfg).strength]


def levels_in_the_menu(cfg: Config) -> list[mm.MenuItem]:
    items = mm.build_menu(AppState("Fn").snapshot(), cfg, smart_present=True,
                          login_status=mm.LOGIN_OFF, setup_complete=True)
    return [i for i in items if i.action.startswith(mm.ACT_TIER)]


def ticked_in_the_menu(cfg: Config) -> list[str]:
    return [i.title for i in levels_in_the_menu(cfg) if i.checked]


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
    """Every string in a file of the code, one with values in it as a whole ({} for each of them),
    but not the ones that only explain the code."""
    nodes = list(ast.walk(ast.parse(path.read_text(encoding="utf-8"))))
    filled = [node for node in nodes if isinstance(node, ast.JoinedStr)]
    skip = {id(part) for node in filled for part in node.values}
    skip |= {id(node.value) for node in nodes if isinstance(node, ast.Expr)}
    return [(node.lineno, "".join(part.value if isinstance(part, ast.Constant) else "{}"
                                  for part in node.values)) for node in filled] + \
           [(node.lineno, node.value) for node in nodes
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in skip]


def test_a_string_with_values_in_it_is_read_as_one(tmp_path):
    code = tmp_path / "code.py"
    code.write_text('"""A note."""\nsay(f\'refine.backend is {x!r}, not "smart"\', "basic")\n',
                    encoding="utf-8")
    assert texts(code) == [(2, 'refine.backend is {}, not "smart"'), (2, "basic")]


def old_name_in(text: str) -> bool:
    """A value by itself is fine. A line that the terminal puts together from one has a test of its
    own: the ready line below, `light:timeout` in test_cli.py."""
    if CODE.fullmatch(text):
        return False
    text = text.replace(AS_A_PART, " ")
    if "refine.backend" in text:
        text = AS_A_VALUE.sub(" ", text)
    return bool(ANY_CASE.search(text))


@pytest.mark.parametrize("text, old", [
    ("Smart", True), ("Downloading Smart… ", True), ("the Basic clean-up", True),
    ("smart clean-up unavailable (", True), ("Basic (Light)", True), ("basic:timeout", True),
    ("refine=smart/clean", True), ('The "smart" clean-up needs a one-time download', True),
    ('Set refine.backend to "smart" for the smart clean-up', True),
    ("smart", False), ("settings.smart", False), ("sayso-smart-v3-q4_k_m.gguf", False),
    ("refine.backend=smart", False), ('Set refine.backend to "basic"', False),
    ("uv sync --extra whispercpp --extra smart", False), ("Polished", False), ("a smartphone", False),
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


def test_every_page_is_read():
    assert {*PAGES, "tests/fixtures/README.md", ".github/PULL_REQUEST_TEMPLATE.md"} < set(SHOWN)


@pytest.mark.parametrize("name", SHOWN)
def test_no_page_uses_an_old_name(name):
    page = read(name)
    if name.endswith(".md"):   # the rest is YAML with commands in it
        assert not ANY_CASE.search(as_read(page)), ANY_CASE.search(as_read(page))
    assert not OLD_NAME.search(page), OLD_NAME.search(page)


@pytest.mark.parametrize("change, said", [
    ({}, "light/clean"), ({"backend": "smart", "mode": "formal"}, "polished/formal"),
    ({"backend": "none"}, "off"), ({"backend": "smart", "strength": "off"}, "off"),
    ({"backend": "openai"}, "openai/clean"),   # a server has no name of its own among the levels
])
def test_the_ready_line_in_the_terminal_says_the_level(change, said):
    line = cli.format_ready_line(refine(**change), version="9.9")
    assert f" refine={said}. " in line and not ANY_CASE.search(line)


# The settings file. A person who types the name that Sayso shows gets the four values.
FOUR_VALUES = ('expected one of "basic" (Light), "smart" (Polished), "none" (Off) or "openai" '
               '(your own server)')
A_SERVER = ('base_url = "http://localhost:1234/v1"', 'model = "a-model"')


@pytest.mark.parametrize("typed", ["polished", "Light", "off", "Smart", "smart ", "Ollama", ""])
def test_a_name_typed_as_the_value_is_a_mistake_that_lists_the_values(tmp_path, typed):
    cfg = from_file(tmp_path, f'backend = "{typed}"', *A_SERVER)
    said = f"refine.backend is {typed!r}, {FOUR_VALUES}"
    assert cli.config_problem(cfg) == f"{said}."
    with pytest.raises(ValueError) as raised:   # `sayso once` and the scripts
        make_refiner(cfg)
    assert str(raised.value) == said


def test_the_list_of_values_has_the_names_of_the_window():
    named = dict(re.findall(r'"(\w+)" \((\w+)\)', FOUR_VALUES))
    assert list(named) == ["basic", "smart", "none"]
    for backend, name in named.items():
        assert level_in_the_window(refine(backend=backend)) == name


@pytest.mark.parametrize("strength", ["off", "light", "polished", None])
@pytest.mark.parametrize("backend", ["basic", "smart", "none", "openai", "ollama"])
def test_every_value_that_worked_still_works(tmp_path, backend, strength):
    cfg = from_file(tmp_path, f'backend = "{backend}"', *A_SERVER,
                    *([f'strength = "{strength}"'] if strength else []))
    runs = "none" if strength == "off" else "basic" if backend == "ollama" else backend
    assert cli.config_problem(cfg) is None and make_refiner(cfg).name == runs


@pytest.mark.parametrize("typed", ["polished", "Light", ""])
def test_with_clean_up_off_no_value_is_a_mistake(tmp_path, typed):
    """Nothing reads it then, so a file like this one has always worked."""
    cfg = from_file(tmp_path, f'backend = "{typed}"', 'strength = "off"')
    assert cli.config_problem(cfg) is None and make_refiner(cfg).name == "none"


def test_the_pages_name_the_levels_that_take_the_place_of_a_server_as_the_menu_does():
    """While the settings name a server of one's own, Polished in the menu says where it runs."""
    rows = [i.title for i in levels_in_the_menu(refine(backend="openai"))]
    assert rows == ["Light", "Polished on This Mac"]
    for name in ("PRIVACY.md", "docs/clean-up.md"):
        assert f"{' or '.join(rows)} in the menu" in read(name), name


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
    assert shown == ["Off", "Light", "Polished", "your own server", "speech server", "other"]


def test_a_fallback_line_in_the_terminal_says_light(capsys):
    cli.say_ollama_removed(dataclasses.replace(Config(), ollama_removed=True))
    said = capsys.readouterr().err
    assert "so Light runs" in said and '"basic" (Light)' in said and '"smart" (Polished)' in said
