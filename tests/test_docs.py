"""The public docs say what the code does, and stay inside house style."""
import dataclasses
import importlib.util
import json
import platform
import re
import sys
import tomllib
import unicodedata
from pathlib import Path

import pytest

from sayso import access, status
from sayso.app import settings
from sayso.config import SEED_CONFIG, Config, load_config
from sayso.original import describe_shortcut
from sayso.pipeline import finalize
from sayso.refine.basic import BasicRefiner

ROOT = Path(__file__).resolve().parents[1]
DOCS = ["README.md", "PRIVACY.md", "CONTRIBUTING.md", "THIRD_PARTY_NOTICES.md", "AGENTS.md",
        "docs/maintainers.md", "README.hi.md", "docs/install.md", "docs/guide.md",
        "docs/clean-up.md", "docs/settings.md", "docs/developers.md", "CHANGELOG.md",
        "SECURITY.md", "CODE_OF_CONDUCT.md", "packaging/README.md", "NOTICE", "LICENSE"]
PAGES = [name for name in DOCS if name.endswith(".md")]
FRONT = ["README.md", "README.hi.md"]
EM_DASH = chr(0x2014)


def read(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def test_no_doc_has_an_em_dash():
    for name in DOCS:
        assert EM_DASH not in read(name), name


def test_the_licence_is_apache_2_with_the_right_owner():
    text = read("LICENSE")
    assert "Apache License" in text and "Version 2.0, January 2004" in text
    assert "Copyright 2026 Syahi Technologies LLP" in text
    assert "Syahi Technologies LLP" in read("NOTICE")


def test_pyproject_says_apache_2_and_names_the_command():
    text = read("pyproject.toml")
    assert 'license = "Apache-2.0"' in text
    assert 'name = "syahi-sayso"' in text
    assert 'sayso = "sayso.cli:main"' in text


def test_privacy_md_names_the_real_settings_commands_and_paths():
    text = read("PRIVACY.md")
    for needle in ("history.jsonl", "recordings", "0600", "recordings_days", "history_days",
                   "keep_audio_days", "sayso wipe", "sayso init", "sayso doctor",
                   "stt.remote_url", "refine.base_url", "Hugging Face", ".config/sayso",
                   ".local/share/sayso", "no analytics"):
        assert needle in text, needle


def test_the_docs_give_the_address_of_the_default_speech_model():
    from sayso.stt import models

    url = models.get_model(models.DEFAULT_MODEL).url
    for name in ("PRIVACY.md", "THIRD_PARTY_NOTICES.md", "packaging/README.md", "docs/maintainers.md"):
        assert url in read(name), name


def test_privacy_md_does_not_promise_what_the_code_does_not_do():
    text = read("PRIVACY.md").lower()
    for claim in ("end-to-end encrypt", "anonymous", "gdpr", "dpdp", "100% private", "military"):
        assert claim not in text, claim


def test_the_front_page_covers_the_basics():
    for name in FRONT:
        text = read(name)
        for needle in ("PRIVACY.md", "Open Anyway", "Sayso.dmg", "Sayso-offline.dmg", "Fn", "Esc",
                       "Control-Command-Z", "Check Setup", "Hinglish", "docs/install.md",
                       "docs/guide.md", "docs/developers.md", "Apache", "releases/latest"):
            assert needle in text, (name, needle)
    assert "Devanagari" in read("README.md")


NOT_OUT_YET = {"README.md": "**The first download is not out yet.**",
               "README.hi.md": "**पहला download अभी आया नहीं है।**"}


@pytest.mark.parametrize("name", FRONT)
def test_the_version_line_stays_when_the_first_release_takes_out_the_note(name):
    """docs/maintainers.md, "Version bump": the version has a line of its own in the box, and the
    note about the first download is the two lines under it, there only until 0.1.0."""
    version = re.search(r'^version = "([^"]+)"', read("pyproject.toml"), re.M)[1]
    text = read(name)
    block, = (p for p in text.split("\n\n") if f"version {version}" in p)
    lines = block.splitlines()
    if version == "0.1.0.dev0":
        comment, line, empty, note = lines
        assert comment.startswith("<!-- At v0.1.0: take out this comment and the last two lines")
        assert empty == ">" and note.startswith("> " + NOT_OUT_YET[name])
    else:
        line, = lines
        assert "At v0.1.0" not in text and NOT_OUT_YET[name] not in text
    assert line.startswith("> ") and "download" not in line


def test_the_front_page_says_the_sizes_of_the_other_pages():
    for name in FRONT:
        for size in ("68 MB", "609 MB", "574 MB"):
            assert size in read(name) and size in read("docs/install.md"), (name, size)
    builder = read("packaging/README.md")
    assert "`dist/Sayso.dmg` (about 68 MB)" in builder
    assert "`dist/Sayso-offline.dmg` (about 609 MB)" in builder


def test_github_runs_the_tests_with_every_python_the_page_offers():
    offered, = re.findall(r"Python (3\.\d+) or (3\.\d+)", read("docs/developers.md"))
    workflow = read(".github/workflows/tests.yml")
    assert re.findall(r"uv sync --locked --python (\S+)", workflow) == list(offered)
    assert re.findall(r"uv run(?: --python (\S+))? pytest", workflow) == ["", offered[1]]


def test_the_notices_name_the_versions_of_the_lock_file():
    """In the headings and in the table of packages. An update changes the lock file, and nobody
    thinks of this page."""
    locked: dict[str, set[str]] = {}
    for package in tomllib.loads(read("uv.lock"))["package"]:
        locked.setdefault(package["name"], set()).add(package["version"])
    notices = read("THIRD_PARTY_NOTICES.md")
    number = r"\d+(?:\.\d+)+"
    named = re.findall(rf"^### .*?\(?([A-Za-z-]+)\)? ({number})\b", notices, re.M)
    table = notices.split("\n## Python packages (runtime)\n")[1].split("\n## ")[0]
    for names, versions in re.findall(r"^\| (?!Package|-)([^|]+) \| ([^|]+) \|", table, re.M):
        for name in re.sub(r"\(.*?\)", "", names).split(","):
            named += [(name.strip(), v) for v in re.findall(number, re.sub(r"\(.*?\)", "", versions))]
    named = [(name.lower(), version) for name, version in named if name != "Python"]
    said: dict[str, set[str]] = {}
    for name, version in named:
        said.setdefault(name, set()).add(version)
    assert {"pynput", "av", "pywhispercpp", "llama-cpp-python", "pyinstaller", "sounddevice", "numpy",
            "pyobjc-core", "tqdm"} <= set(said) and len(said) >= 50
    assert {name: versions for name, versions in said.items() if versions != locked.get(name)} == {}


def test_the_code_inside_compiled_packages_is_the_one_that_the_wheels_name():
    """The wheels of tokenizers and hf-xet bring a list of what is compiled into them. An update
    changes it, and nobody thinks of this page."""
    from importlib import metadata

    page, texts = read("licenses/compiled-parts.md"), read("licenses/compiled-parts-notices.txt")
    locked = {(p["name"], p["version"]) for p in tomllib.loads(read("uv.lock"))["package"]}
    headings = re.findall(r"^## (.+)", page, re.M)
    named = [m for line in headings for m in re.findall(r"([a-z][a-z0-9-]+) (\d+(?:\.\d+)+)", line)]
    assert len(named) == 6 and set(named) <= locked
    assert "`licenses/compiled-parts.md` names what we found in them" in read("THIRD_PARTY_NOTICES.md")

    rust = page.split("\n## ")[1].split("\n### C and C++ ")[0]
    apache, rest = rust.split("\n### MIT\n")
    mit, others = rest.split("\n### Others\n")
    said: dict[str, dict[str, str]] = {"tokenizers": {}, "hf-xet": {}}

    def say(where, parts, licence):
        for package in said if where == "both" else [where]:
            for part in parts.split(", "):
                assert part not in said[package], (package, part)
                said[package][part] = licence

    for where, parts in re.findall(r"^\*\*In (.+?):\*\* (.+)\.$", apache, re.M):
        say(where, parts, "Apache-2.0")
    row = r"^\| (?!Library|-)(.+?) \| (.+?) \| (.+) \|$"
    for parts, where, copyright_lines in re.findall(row, mit, re.M):
        say(where, parts, "MIT")
        for line in copyright_lines.split("; "):
            assert re.match("Copyright|©|no line in its licence file|written by", line), (parts, line)
    for parts, where, licence in re.findall(row, others, re.M):
        say(where, parts, licence)
        for part in parts.split(", "):
            assert part in (page.split("used unmodified")[-1].replace("/", " ")
                            if licence == "MPL-2.0" else texts), part
    files = page.split("\n### Files with a licence of their own\n")[1].split("\n## ")[0]
    rows = re.findall(r"^\| (?!Library|-)(.+?) \| (.+?) \| (.+?) \| (.+?) \| .+ \|$", files, re.M)
    assert len(rows) == 10
    for part, where, names, licence in rows:   # a new version of a library: look at the file again
        assert all(part in said[package] for package in (said if where == "both" else [where])), part
        titles = " ".join(re.findall(rf"^{re.escape(part)}: (.+)$", texts, re.M))
        assert licence in ("MIT", "Apache-2.0") or all(n in titles for n in re.findall("`(.+?)`", names)), part

    if (sys.platform, platform.machine()) != ("darwin", "arm64"):
        return   # the wheels for other computers hold other parts
    itself = page.split("\n### Rust itself\n")[1].split("\n### ")[0]
    for package, parts in said.items():
        wheel = metadata.distribution(package)
        # The lists in the wheels leave Rust's own libraries out. The compiled file names their sources.
        code, = [f for f in wheel.files if f.name.endswith(".so")]
        own = set(re.findall(rb"/rust/deps/([a-z0-9_-]+)-(\d+\.\d+\.\d+)/", code.locate().read_bytes()))
        assert own == {(n.encode(), v.encode()) for n, v in
                       re.findall(r"([a-z0-9_-]+) (\d+\.\d+\.\d+)", itself)}, package
        file, = [f for f in wheel.files if f.name.endswith(".cyclonedx.json")]
        assert f"`{file.as_posix()}`" in rust
        inside = {f"{c['name']} {c['version']}": " AND ".join(
                      x.get("expression") or x["license"].get("id") for x in c["licenses"])
                  for c in json.loads(file.read_text(encoding="utf-8"))["components"]
                  if c.get("scope") != "excluded"}
        assert set(parts) == set(inside), package
        for part, licence in parts.items():
            offered = re.sub(r"\s+", " ", inside[part])
            assert licence == offered or (licence in re.split(r" (?:OR|WITH) ", offered)
                                          and " AND " not in offered), (part, licence, offered)


def test_the_pages_name_the_steps_and_the_setting_as_the_app_does():
    """The setup guide, the Styles page of the Sayso window, and the pages that describe them."""
    from sayso.app import guide
    from sayso.app.home import text

    described = read("docs/install.md").split("\n## 5. The setup guide\n")[1].split("\n## ")[0]
    assert re.findall(r"^\d\. \*\*(.+?)\.\*\* ", described, re.M) == [guide.title(s) for s in guide.STEPS]
    name = guide.TITLES[guide.SCRIPT]
    assert name == guide.HEADINGS[guide.SCRIPT] == text.LANGUAGE_DISPLAY == "Language display"
    assert f"step 7 of 9, {name}." in described
    # Where macOS asks for an administrator again.
    third, fourth = (guide.STEPS.index(step) + 1 for step in (guide.ACCESSIBILITY, guide.INPUT_MONITORING))
    assert f"again for steps {third} and {fourth} of the setup guide.\n" in read("docs/install.md")
    assert f"\n{name}: " in read("docs/guide.md") and f"({name}: " in read("docs/clean-up.md")
    # The descriptions of the pictures, and the form for wrong words.
    assert f"The Styles page: {name}, " in read("docs/guide.md")
    assert f"at its step {name}: " in read("docs/clean-up.md")
    assert f"See {name} on the Styles page of the Sayso window." in read(
        ".github/ISSUE_TEMPLATE/2-wrong-words.yml")
    # The name does not say what it is about. The sentence below it does.
    assert "Hindi words" in guide.SCRIPT_MESSAGE and "Hindi words" in text.SCRIPT_APPLIES


def names_and_versions():
    """The three names of the permission to paste, newest first, and the versions of macOS 27 where
    the second one begins, where it ends and where the newest one begins, as the app has them."""
    (newest, override, _), (first, device_control, _), (_, accessibility, _) = access.NAMES
    major, minor = newest
    return ((override, device_control, accessibility),
            (".".join(map(str, first)), f"{major}.{minor - 1}", f"{major}.{minor}"))


def test_the_pages_give_each_name_of_the_permission_its_versions():
    """System Settings has another name for Accessibility in macOS 27, and one more from 27.3 on. Word
    for word: with a wrong number, name or button a person stands before a list without Sayso in it."""
    (override, device_control, accessibility), (first, last, newest) = names_and_versions()
    called = (f"called {device_control} in macOS {first} to {last}, and {override} from macOS "
              f"{newest} on")
    asks = ("Before pasting, Sayso asks macOS about the element that has the keyboard focus, with the "
            "permission it has for pasting.")
    terminal = (f"Under {accessibility} and Input Monitoring, add the terminal app with the plus button, then "
                "restart it.")
    new_build = (f"For {accessibility} and Input Monitoring, remove Sayso with the minus button and add it "
                 "again with the plus button.")
    for page, passage in (
            ("README.md", f'(In macOS {first} to {last}, {accessibility} is called "{device_control}". '
                          f'From macOS {newest} on, it is called "{override}".)'),
            ("README.hi.md", f'(macOS {first} से {last} में {accessibility} का नाम "{device_control}" है। '
                             f'macOS {newest} से उसका नाम "{override}" है।)'),
            ("PRIVACY.md", f"{asks} (That is {accessibility}, {called}.)"),
            ("docs/developers.md", f"{terminal} {accessibility} is {called}. There, {access.CHOOSE}."),
            ("packaging/README.md", f"{new_build} {accessibility} is {called}. There, {access.CHOOSE}.")):
        assert passage in read(page), page
    install = read("docs/install.md")
    in_brackets = (f"{accessibility} (macOS {first} to {last}: {device_control}, from {newest} on: "
                   f"{override})")
    again = install.split("\n## After an update\n")[1].split("\n## ")[0]
    assert (f"\n2. {in_brackets}: remove Sayso with the minus button and add it again with the plus "
            f"button. From macOS {newest} on, {access.CHOOSE}.\n") in again
    away = install.split("\n## Uninstall\n")[1].split("\n## ")[0]
    assert (f"\n6. Open System Settings > Privacy & Security. In {in_brackets} and in Input Monitoring, "
            "select Sayso if it is listed and click the minus button.") in away
    for page in ("README.md", "README.hi.md", "PRIVACY.md", "docs/developers.md", "docs/guide.md",
                 "docs/install.md", "packaging/README.md"):
        assert set(re.findall(r"\b27\.\d+", read(page))) <= {first, last, newest}, page


def test_the_install_page_says_for_each_macos_what_the_guide_says_there():
    """The whole step, word for word: a wrong version, name or button leaves a person stuck there."""
    from sayso.app import guide

    (override, device_control, accessibility), (first, last, newest) = names_and_versions()
    page = read("docs/install.md")
    said = page.split("\n3. **Accessibility.** ")[1].split("\n4. ")[0]
    intro, old, middle, new = said.split("\n   - ")
    assert intro == (f"So Sayso can paste your words where your cursor is. macOS {newest.split('.')[0]} "
                     f"calls this permission something else, and from {newest} on you give it in another "
                     "way. The guide uses the name that your Mac has for it.")
    turn_on = "In the list, turn on Sayso."
    assert old == f"**macOS 26 and earlier:** {accessibility}. Click Allow {accessibility}. {turn_on}"
    assert middle == (f"**macOS {first} to {last}:** {device_control}. Click Allow {device_control}. "
                      f"{turn_on}")
    assert guide.ACCESS_WAY.endswith("Turn on Sayso in the list.")
    way, chosen_apps, updated = new.split("\n\n     ")
    assert way == (
        f"**macOS {newest} and later:** {override}. Click Allow {override}, and System Settings opens. "
        "Click the plus button, choose Sayso (macOS may list it under Recently Requested), then "
        f"{access.CHOOSE}. macOS shows several warnings, because this permission covers your whole Mac. "
        "Confirm each one, then confirm that it is you. "
        # The list with the old name is another one now.
        f"macOS {newest} also has a list called {accessibility}. That one is for assistive apps, and "
        "Sayso is not in it.")
    for words in (access.CHOOSE, "several warnings, because this permission covers your whole Mac",
                  "the plus button, choose Sayso"):
        assert words in way and words in guide.OVERRIDE_WAY, words
    # The way out of each, as in the guide. Both rest on the paste, which is certain, and say nothing
    # about the shortcut.
    assert chosen_apps == (
        "With Choose Apps, Sayso cannot paste, not even in the apps you chose. If you chose that, remove "
        "Sayso with the minus button and add it again. If you chose Override System Protections and the "
        "guide does not go on, quit and reopen Sayso.")
    assert updated == (
        f"If you allowed Sayso before your Mac was updated to {newest}, there is usually nothing to do. "
        "If the setup guide opens again, remove Sayso with the minus button, add it again with the plus "
        "button and choose Override System Protections.")
    assert "quit and reopen Sayso" in guide.ALREADY_CHOSEN
    listening = page.split("\n4. **Input Monitoring.** ")[1].split("\n5. ")[0]
    assert (f"Turn on Sayso in the list. From macOS {newest} on, add it with the plus button if it is "
            "not there.") in listening


def test_the_pages_say_what_an_interrupted_microphone_does():
    page, privacy = read("docs/guide.md"), read("PRIVACY.md")
    assert f"\n- {status.INTERRUPTED_TEXT} Sayso says this when " in page
    assert f"(`{status.INTERRUPTED}`)" in privacy
    assert " has the tag `mic:interrupted`: " in read("docs/developers.md")


def test_the_pages_say_what_becomes_of_a_dictation_that_macos_does_not_let_sayso_paste():
    """Word for word too. Each code stands with its own tag, as the app and `sayso run` write them."""
    from sayso.app import errors
    from sayso.cli import COPIED_TAGS

    _, (_, _, newest) = names_and_versions()
    page, privacy = read("docs/guide.md"), read("PRIVACY.md")
    title, = {errors.record_error({"status": "ok", "code": code}).title.split(":")[0]
              for code in status.REFUSED}
    assert (f" From macOS {newest} on, macOS can also refuse the paste, when Sayso is allowed for chosen "
            "apps only or not at all. The text is on the clipboard then too, the dictation is kept like "
            f'any other, and the menu says "{title}" and leads to the '
            "[setup guide](install.md#5-the-setup-guide).\n") in page
    assert (f' "{title}" is one too: macOS did not let Sayso paste, and the dictation is on the '
            "clipboard. When macOS did not let go of the microphone, the button is "
            "[Restart Sayso](#restart-sayso).\n") in page
    assert f"\n- macOS does not let Sayso paste (from macOS {newest} on, below).\n" in privacy
    limited, not_allowed = status.COPIED_LIMITED, status.COPIED_NOT_ALLOWED
    assert (f"\nFrom macOS {newest} on, a permission can be for chosen apps only, and macOS then drops "
            "Command-V without a word. So Sayso first asks macOS whether it may paste in every app. That "
            "is a question about Sayso's own permission, and nothing shows on the screen. When the answer "
            "is no, Sayso asks nothing about the app in front and sends no Command-V. The dictation stays "
            "on the clipboard and is kept like any other, the menu bar app says why and leads to the "
            f"setup guide, and the history line records it (`code: {limited}`, or `{not_allowed}` when "
            f"Sayso is not allowed at all; `sayso run` prints `{COPIED_TAGS[limited]}` or "
            f"`{COPIED_TAGS[not_allowed]}`).\n") in privacy
    no_field = status.COPIED_NO_FIELD
    assert f"(`code: {no_field}`; `sayso run` prints `{COPIED_TAGS[no_field]}`)" in privacy


def test_the_pictures_have_the_names_that_the_words_for_them_have(macos, monkeypatch):
    """Drawn on a Mac with macOS 27, the guide and Check Setup had another name for Accessibility than
    the text beside them. Here no window is made and nothing is drawn."""
    pytest.importorskip("AppKit")
    from sayso.app import guide

    macos(27, 3)
    monkeypatch.setattr(sys, "path", list(sys.path))   # the script adds to it
    spec = importlib.util.spec_from_file_location("draw_pictures", ROOT / "scripts" / "draw_pictures.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    shown = []

    class Window:
        window = None

        def __init__(self, app):
            self.app = app

        def set_lines(self, lines):
            shown.append([line.label for line in lines])

        def reload(self):
            shown.append([row.title for row in self.app.guide.rows()])

    monkeypatch.setattr(script, "ReportWindow", Window)
    monkeypatch.setattr(script, "GuideWindow", Window)
    monkeypatch.setattr(script, "framed", lambda window, look: None)
    script.check_setup("light")
    script.guide_step("light", guide.SCRIPT)
    assert len(shown) == 2 and all("Accessibility" in names for names in shown), shown
    for page in ("docs/install.md", "docs/guide.md"):
        assert "Accessibility, Input Monitoring and Speech are fine." in read(page), page


def test_the_front_page_numbers_are_the_defaults():
    """90 days of text, 3 days of recordings, two minutes a dictation."""
    from sayso.config import SEED_CONFIG
    text = read("README.md")
    assert "text for 90 days and the recordings for 3 days" in text
    assert "history_days = 90" in SEED_CONFIG and "recordings_days = 3" in SEED_CONFIG
    assert "up to two minutes" in text and Config().audio.max_seconds == 120.0
    hindi = unicodedata.normalize("NFC", read("README.hi.md"))
    for words in ("text 90 दिन और recordings 3 दिन रखता है", "एक बार में दो मिनट तक"):
        assert unicodedata.normalize("NFC", words) in hindi, words


def test_the_settings_table_and_the_keys_in_the_guide_are_the_defaults():
    rows = re.findall(r"^\| `(\w+)\.(\w+)` \| `(.+?)` \|", read("docs/settings.md"), re.M)
    assert len(rows) == 10
    for section, key, default in rows:
        value = tomllib.loads("value = " + default.replace("\\|", "|"))["value"]
        assert getattr(getattr(Config(), section), key) == value, (section, key)
    from sayso.vocabulary import SEED_ENTRIES
    assert f"already holds {len(SEED_ENTRIES)} starter words" in read("docs/settings.md")
    assert Config().hotkey.chord == "<fn>|<alt_r>"
    guide = read("docs/guide.md")
    assert "| Hold Fn (the Globe key) |" in guide and "use the right Option key the same way" in guide
    keys = describe_shortcut(Config().hotkey.use_original)
    assert keys == "Control-Command-Z" and f"Press {keys}, or click Use Original" in guide


def examples(name: str) -> list[tuple[str, str, str]]:
    rows = [[c.strip() for c in line.strip("|").split("|")]
            for line in read(name).splitlines() if line.startswith("|")]
    return [tuple(row) for row in rows[2:] if len(row) == 3]


@pytest.mark.parametrize("name", FRONT)
def test_the_examples_on_the_front_page_are_what_the_code_writes(name):
    rows = examples(name)
    assert len(rows) == 4
    for label, heard, written in rows:
        script = "roman" if "Roman" in label else "devanagari"
        cfg = dataclasses.replace(Config().refine, hindi_script=script)
        assert finalize(heard, cfg, BasicRefiner.from_cfg(cfg)).text == written, label


def test_the_two_front_pages_show_the_same_examples():
    pairs = [{(heard, written) for _label, heard, written in examples(name)} for name in FRONT]
    assert pairs[0] == pairs[1]


def test_the_hindi_page_is_nfc():
    text = read("README.hi.md")
    assert unicodedata.normalize("NFC", text) == text


def test_docs_cover_the_commands():
    text = read("docs/developers.md")
    for needle in ("sayso doctor", "sayso run", "sayso wipe", "sayso app", "uv sync"):
        assert needle in text, needle


def test_the_docs_say_what_open_download_page_does_and_link_to_the_same_page():
    from sayso.app.menu_model import DOWNLOAD_PAGE

    privacy = read("PRIVACY.md")
    for name in ("docs/install.md", "PRIVACY.md"):
        assert "Open Download Page" in read(name) and "no update check" in read(name), name
    for name in ("docs/guide.md", "docs/install.md"):
        assert f"]({DOWNLOAD_PAGE})" in read(name), name
    assert f"`{DOWNLOAD_PAGE}`" in privacy


def test_the_docs_say_that_the_bar_names_the_app_and_that_the_name_is_not_kept():
    privacy = read("PRIVACY.md")
    assert "Pasted in Mail" in read("docs/guide.md")
    _, _, section = privacy.partition("\n### Recording bar\n")
    section = section.partition("\n### ")[0]
    assert "Pasted in Mail" in section and "not in `history.jsonl`" in section
    assert "only when Sayso is sure" in section and "inject.detect_text_field = false" in section
    assert "With the recording bar off" in section
    assert "not in the counts and not in any log, and it is not sent anywhere" in section


@pytest.mark.parametrize("name", ["AGENTS.md", "docs/developers.md", "docs/settings.md",
                                  "docs/clean-up.md"])
def test_the_install_lines_name_both_extras(name):
    """`uv sync` with one extra takes out the library of the other: whoever followed a line for
    Smart alone lost whisper.cpp."""
    lines = re.findall(r"uv sync[^`\n]*", read(name))
    assert lines and set(lines) == {"uv sync --extra whispercpp --extra smart"}


def test_the_docs_call_a_vocabulary_word_a_hint_and_not_a_promise():
    section = read("docs/settings.md").partition("\n## Your Dictionary file\n")[2].partition("\n## ")[0]
    assert "hint" in section and "always" not in section
    names, words = (line for line in read("README.md").splitlines()
                    if "Dictionary" in line and line.startswith("- "))
    assert "more often" in names and "many words" in words and "always" not in names + words


def slug(title: str) -> str:
    """The anchor GitHub makes of a heading. It keeps marks, such as the vowel signs of Hindi."""
    return "".join(c for c in title.lower() if c in "-_ " or unicodedata.category(c)[0] in "LMN"
                   ).replace(" ", "-")


def test_a_hindi_heading_keeps_its_vowel_signs_in_the_anchor():
    assert slug("आपको क्या मिलता है?") == "आपको-क्या-मिलता-है"
    assert slug("4. Release checks") == "4-release-checks"


def anchors(name: str) -> set[str]:
    """The anchors GitHub gives the headings of a page."""
    found = set()
    for line in re.sub(r"(?ms)^```.*?^```", "", read(name)).splitlines():
        if re.match(r"#{1,6} ", line):
            title = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", line.lstrip("# ").strip())
            found.add(slug(title))
    return found


@pytest.mark.parametrize("name", PAGES)
def test_every_link_and_picture_leads_somewhere(name):
    text = read(name)
    links = re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r'(?:src|srcset|href)="([^"]+)"', text)
    for link in links:
        own = "https://github.com/syahi-labs/sayso/blob/main/"
        if link.startswith(own):
            path, _, anchor = link[len(own):].partition("#")
            target = ROOT / path
        elif re.match(r"[a-z]+:", link):
            continue
        else:
            path, _, anchor = link.partition("#")
            target = (ROOT / name).parent / path if path else ROOT / name
        assert target.exists(), (name, link)
        if anchor:
            assert anchor in anchors(str(target.resolve().relative_to(ROOT))), (name, link)


def test_docs_cover_per_app_styles():
    settings, privacy = read("docs/settings.md"), read("PRIVACY.md")
    for needle in ("[refine.apps]", "com.apple.mail", "sayso styles", "--wait", "sayso once"):
        assert needle in settings, needle
    assert "bundle id" in privacy and "not written to `history.jsonl`" in privacy


def test_the_docs_name_no_built_in_server():
    text = read("docs/settings.md").lower()
    assert "no server address built in" in text or "no built-in server" in text


def test_contributing_says_no_outside_pull_requests_during_the_beta():
    text = read("CONTRIBUTING.md")
    assert "not taking outside pull requests" in text
    assert "Issues are welcome" in text


def test_no_doc_uses_a_home_folder_path():
    for name in PAGES:
        assert not re.search("/" + "Users" + "/", read(name)), name


def test_docs_cover_the_openai_compatible_refiner():
    page, privacy = read("docs/clean-up.md"), read("PRIVACY.md")
    for needle in ('refine.backend = "openai"', "LM Studio", "refine.base_url",
                   "SAYSO_REFINE_API_KEY", "sends the text you dictate"):
        assert needle in page, needle
    for needle in ("refine.base_url", "https", "SAYSO_REFINE_API_KEY", "never written to `history.jsonl`",
                   "GET /models", "no dictation text"):
        assert needle in privacy, needle


def test_agents_md_links_only_to_files_that_exist():
    text = read("AGENTS.md")
    links = re.findall(r"\]\(([^)#]+)(?:#[^)]*)?\)", text)
    local = [link for link in links if not link.startswith("http")]
    assert {"README.md", "CONTRIBUTING.md", "PRIVACY.md", "docs/maintainers.md"} <= set(local)
    for link in local:
        assert (ROOT / link).exists(), link


def test_maintainer_docs_link_only_to_files_that_exist():
    text = read("docs/maintainers.md")
    for link in re.findall(r"\]\((\.\./[^)#]+)(?:#[^)]*)?\)", text):
        assert (ROOT / "docs" / link).resolve().exists(), link


def test_the_merge_is_a_local_squash_as_syahi_labs():
    for name in ("CONTRIBUTING.md", "docs/maintainers.md"):
        text = read(name)
        assert "Syahi Labs <noreply@syahi.sh>" in text, name
        assert "check_private.py --log" in text, name
    contributing = read("CONTRIBUTING.md")
    assert "git merge --squash" in contributing
    # gh pr merge appears only in the sentence that forbids it.
    for line in contributing.splitlines():
        if "gh pr merge" in line:
            assert line.startswith("Squash merge only, done locally. Never use"), line


def test_the_process_needs_no_particular_tool_or_assistant():
    for name in ("AGENTS.md", "CONTRIBUTING.md", "docs/maintainers.md"):
        text = read(name).lower()
        for needle in ("/pr-loop", "slash command", "subagent", "plugin"):
            assert needle not in text, (name, needle)
        # Whole words, any case: "claude", and "skill" or "skills".
        for word in (r"claude", r"skills?"):
            assert not re.search(rf"\b{word}\b", text, re.IGNORECASE), (name, word)


def test_nothing_public_asks_for_private_text_or_recordings():
    """The issue forms tell people that everyone can read them."""
    forms = sorted((ROOT / ".github" / "ISSUE_TEMPLATE").glob("[0-9]*.yml"))
    assert len(forms) == 3
    for form in forms:
        text = form.read_text(encoding="utf-8")
        assert "Everyone can read this page" in text and "recording" in text, form.name


@pytest.mark.parametrize("before, typed", [
    (SEED_CONFIG, "at the very top"), ("", "at the very top"),
    (SEED_CONFIG + "\n[stt]\ntranscribe_while_talking = true\n", "right below"),
])
def test_the_steps_for_only_english_work_as_written(tmp_path, before, typed):
    """Also after a click in the Sayso window, which writes into the same file."""
    page = read("docs/settings.md")
    steps = page[page.index("## If you dictate only in English"):]
    below, top = re.search(r"`(language = .*?)` on a new line right below.*?"
                           r"`(stt\.language = .*?)` on a new line at the very top", steps).groups()
    file = tmp_path / "config.toml"
    if typed == "right below":
        file.write_text(before.replace("[stt]\n", f"[stt]\n{below}\n"), encoding="utf-8")
    else:
        file.write_text(f"{top}\n{before}", encoding="utf-8")
    assert load_config(file).stt.language == "en"
    twice = file.with_name("twice.toml")      # "Sayso cannot read a file that has two"
    twice.write_text(f"{top}\n{file.read_text(encoding='utf-8')}", encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(twice)
    settings.set_config_value(file, "stt", "transcribe_while_talking", True)
    settings.set_config_value(file, "refine", "hindi_script", "roman")
    cfg = load_config(file)
    assert cfg.stt.language == "en" and cfg.stt.transcribe_while_talking
    assert cfg.refine.hindi_script == "roman"
    assert Config().stt.language == "hi"      # so deleting the line goes back to both
