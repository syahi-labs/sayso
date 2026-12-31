"""How the app is wired into the CLI and the bundle, and that only ui.py touches AppKit.
Nothing here opens a window: `selftest --ui` and `app` are called with the AppKit module faked."""
import ast
import dataclasses
import importlib.util
import re
import subprocess
import sys
import types
from pathlib import Path
from unittest import mock

import pytest

from sayso import cli

ROOT = Path(__file__).resolve().parent.parent
APP_DIR = ROOT / "src" / "sayso" / "app"


def load_entry():
    spec = importlib.util.spec_from_file_location("sayso_entry", ROOT / "packaging" / "entry.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_launching_the_app_with_no_arguments_starts_the_menu_bar_app():
    entry = load_entry()
    assert entry.argv_for_cli(["Sayso"]) == ["app"]
    assert entry.argv_for_cli(["Sayso", "-psn_0_12345"]) == ["app"]


def test_any_argument_still_goes_to_the_cli():
    entry = load_entry()
    assert entry.argv_for_cli(["Sayso", "doctor"]) == ["doctor"]
    assert entry.argv_for_cli(["Sayso", "run", "--no-history"]) == ["run", "--no-history"]
    assert entry.argv_for_cli(["Sayso", "--help"]) == ["--help"]


def fake_ui(monkeypatch, **attrs):
    attrs.setdefault("window_server_available", lambda: True)
    attrs.setdefault("framework_problems", lambda: [])
    mod = types.ModuleType("sayso.app.ui")
    for k, v in attrs.items():
        setattr(mod, k, v)
    monkeypatch.setitem(sys.modules, "sayso.app.ui", mod)


def test_the_app_subcommand_runs_the_menu_bar_app(monkeypatch):
    calls = []
    fake_ui(monkeypatch, run_app=lambda: calls.append("run") or 0)
    assert cli.main(["app"]) == 0 and calls == ["run"]


def test_the_app_subcommand_refuses_off_a_mac(monkeypatch, capsys):
    monkeypatch.setattr(sys, "platform", "linux")
    assert cli.main(["app"]) == 2
    assert "needs macOS" in capsys.readouterr().err


def test_selftest_ui_passes_when_the_build_check_finds_nothing(monkeypatch, capsys):
    fake_ui(monkeypatch, build_for_selftest=lambda: [])
    assert cli.main(["selftest", "--ui"]) == 0
    assert "selftest ui ok" in capsys.readouterr().out


def test_selftest_ui_skips_cleanly_without_a_window_server(monkeypatch, capsys):
    fake_ui(monkeypatch, window_server_available=lambda: False, framework_problems=lambda: [],
            build_for_selftest=lambda: pytest.fail("built windows with no window server"))
    assert cli.main(["selftest", "--ui"]) == 0
    out = capsys.readouterr().out
    assert "skipped (windows)" in out and "selftest ui ok" not in out


def test_selftest_ui_without_a_window_server_still_fails_on_a_missing_framework(monkeypatch, capsys):
    fake_ui(monkeypatch, window_server_available=lambda: False,
            framework_problems=lambda: ["cannot import AVFoundation (ImportError)"],
            build_for_selftest=lambda: pytest.fail("built windows with no window server"))
    assert cli.main(["selftest", "--ui"]) == 1
    assert "AVFoundation" in capsys.readouterr().err


def test_the_ci_step_requires_the_ok_line():
    text = (ROOT / ".github" / "workflows" / "build.yml").read_text(encoding="utf-8")
    assert 'grep -q "selftest ui ok" ui.txt' in text


@pytest.mark.skipif(sys.platform != "darwin", reason="PyObjC is macOS only")
def test_the_real_framework_check_finds_nothing_missing():
    from sayso.app.ui import framework_problems
    assert framework_problems() == []


def test_selftest_ui_names_every_problem_and_fails(monkeypatch, capsys):
    fake_ui(monkeypatch, build_for_selftest=lambda: ["missing PyObjC symbol AVFoundation.AVCaptureDevice",
                                                      "the menu came out too short"])
    assert cli.main(["selftest", "--ui"]) == 1
    err = capsys.readouterr().err
    assert "selftest ui FAILED" in err and "AVCaptureDevice" in err and "too short" in err


def test_selftest_ui_loads_no_speech_model(monkeypatch):
    fake_ui(monkeypatch, build_for_selftest=lambda: [])
    monkeypatch.setattr("sayso.stt.whisper_local.WhisperLocalTranscriber",
                        lambda *a, **k: pytest.fail("selftest --ui built a transcriber"))
    assert cli.main(["selftest", "--ui"]) == 0


def test_config_problem_is_what_run_prints():
    cfg = cli.load_config(None, {"hotkey.mode": "toggle", "hotkey.hold_threshold_ms": 40})
    assert cli.config_problem(cli.load_config(None)) is None
    assert "hold_threshold_ms is 40, expected 50 to 2000" in cli.config_problem(cfg)


@pytest.mark.parametrize("overrides", [
    {"hotkey.use_original": "<alt>+z"},                     # macOS would refuse it
    {"hotkey.use_original": "ctrl-cmd-z"},                  # cannot be read
    {"hotkey.use_original": 5},                             # not even text
    {"hotkey.chord": "<ctrl>+<cmd>+z"},                     # valid before Use Original: the
    {"hotkey.chord": "<fn>|<ctrl>+<cmd>+z",                 # default now clashes with it
     "hotkey.use_original": "<cmd>+<ctrl>+z"},
])
def test_a_use_original_shortcut_that_cannot_work_never_stops_dictation(overrides):
    """Only that shortcut is off (the app's Settings say why); `sayso run` and the app start."""
    assert cli.config_problem(cli.load_config(None, overrides)) is None


def imported_modules(path: Path) -> set[str]:
    out = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            out |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            out.add(node.module.split(".")[0])
    return out


# The AppKit side: the shell and the recording bar's panel. Everything else is logic.
APPKIT_MODULES = {"ui.py", "bar.py"}


def test_only_the_shell_and_the_bar_import_appkit_and_the_logic_never_imports_them():
    appkit = {"AppKit", "Foundation", "objc", "PyObjCTools"}
    for path in APP_DIR.glob("*.py"):
        mods = imported_modules(path)
        if path.name in APPKIT_MODULES:
            assert appkit & mods
        else:
            assert not (appkit & mods), f"{path.name} imports AppKit"
            text = path.read_text(encoding="utf-8")
            assert "from .ui" not in text and "import ui" not in text, path.name
            assert "from .bar import" not in text and "from . import bar\n" not in text, path.name


# In the Sayso window's package: the window and its History list. The rest (Home, the pages, the
# Dictionary and History files) is logic, tested without AppKit.
HOME_APPKIT_MODULES = {"window.py", "history_list.py"}


def test_only_the_window_and_its_list_import_appkit_in_the_home_package():
    appkit = {"AppKit", "Foundation", "objc", "PyObjCTools"}
    found = set()
    for path in (APP_DIR / "home").glob("*.py"):
        mods = imported_modules(path)
        if path.name in HOME_APPKIT_MODULES:
            assert appkit & mods, path.name
            found.add(path.name)
        else:
            assert not (appkit & mods), f"home/{path.name} imports AppKit"
            text = path.read_text(encoding="utf-8")
            assert "from .window" not in text and "from .history_list" not in text, path.name
    assert found == HOME_APPKIT_MODULES


def test_importing_the_home_logic_does_not_import_a_pyobjc_framework():
    code = ("import sys; import sayso.app.home.home, sayso.app.home.model, "
            "sayso.app.home.dictionary, sayso.app.home.history_view, sayso.app.home.text; "
            "bad = [m for m in ('AppKit', 'objc', 'Foundation') if m in sys.modules]; print(bad)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[]"


def test_importing_the_logic_does_not_import_a_pyobjc_framework():
    code = ("import sys; import sayso.app.controller, sayso.app.guide, sayso.app.menu_model, "
            "sayso.app.permissions, sayso.app.download, sayso.app.engine, sayso.app.report, "
            "sayso.app.bar_model; "
            "bad = [m for m in ('AppKit', 'objc', 'AVFoundation', 'ServiceManagement') if m in sys.modules]; "
            "print(bad)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[]"


def test_ui_creates_nothing_at_import_time_that_shows_or_asks():
    text = (APP_DIR / "ui.py").read_text(encoding="utf-8")
    top_level = [n for n in ast.parse(text).body if isinstance(n, ast.Expr)]
    assert top_level == [] or all(isinstance(n.value, ast.Constant) for n in top_level)
    for forbidden in ("requestAccessForMediaType", "AXIsProcessTrustedWithOptions",
                      "CGRequestListenEventAccess", "registerAndReturnError"):
        assert forbidden not in text


def test_web_pages_open_through_one_door_and_the_download_page_stands_once():
    """PRIVACY.md: there is no update check. The address of the download page stands in one place,
    only its menu item uses it, and only the shell's open_link shows a web page."""
    src = ROOT / "src" / "sayso"
    texts = {p.relative_to(src).as_posix(): p.read_text(encoding="utf-8")
             for p in src.rglob("*.py")}

    def where(pattern):
        found = {name: len(re.findall(pattern, text)) for name, text in texts.items()}
        return {name: n for name, n in found.items() if n}

    assert where(r"/releases") == {"app/menu_model.py": 1}
    assert where(r"(?<!ACT_)DOWNLOAD_PAGE\b") == {"app/menu_model.py": 1, "app/controller.py": 1}
    assert where(r"openURL_\(|openURLs_|openURL_configuration") == {"app/ui.py": 2}
    assert where(r"webbrowser|osascript|open location") == {}
    calls = r"(?<!def )\bopen_link\("
    assert where(calls) == {"app/controller.py": 1, "app/ui.py": 1}    # the item, and Learn More
    guide_window = texts["app/ui.py"].split("class GuideWindow")[1].split("\nclass ")[0]
    assert len(re.findall(calls, guide_window)) == 1


def test_the_shell_opens_a_web_page_and_a_folder_through_macos(monkeypatch, tmp_path):
    pytest.importorskip("AppKit")
    from sayso.app import menu_model, ui

    opened = []

    class Workspace:
        @staticmethod
        def sharedWorkspace():
            return types.SimpleNamespace(openURL_=lambda url: opened.append(url) or True)

    monkeypatch.setattr(ui, "NSWorkspace", Workspace)
    ui.AppKitShell.open_link(None, menu_model.DOWNLOAD_PAGE)
    ui.AppKitShell.open_folder(None, tmp_path)
    assert [str(url.scheme()) for url in opened] == ["https", "file"]
    assert str(opened[0].absoluteString()) == menu_model.DOWNLOAD_PAGE


def test_the_spec_is_a_menu_bar_app_with_the_usage_strings():
    spec = (ROOT / "packaging" / "sayso.spec").read_text(encoding="utf-8")
    assert '"LSUIElement": True' in spec
    assert "NSMicrophoneUsageDescription" in spec
    assert "only while you hold" not in spec
    assert "keeps the microphone open" not in spec and "thrown away" not in spec
    assert "only while you dictate or test it" in spec   # held to PRIVACY.md in test_app_guide.py
    assert '"NSSupportsAutomaticTermination": False' in spec
    for framework in ("AppKit", "AVFoundation", "ServiceManagement", "ApplicationServices", "Quartz",
                      "CoreFoundation"):
        assert f'"{framework}"' in spec


def test_the_pyobjc_frameworks_are_declared_dependencies():
    import tomllib
    deps = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["dependencies"]
    joined = " ".join(deps).lower()
    for name in ("pyobjc-framework-cocoa", "pyobjc-framework-avfoundation",
                 "pyobjc-framework-servicemanagement", "pyobjc-framework-applicationservices",
                 "pyobjc-framework-quartz"):
        assert name in joined
    assert all("darwin" in d for d in deps if d.lower().startswith("pyobjc"))


def test_third_party_notices_name_the_new_pyobjc_frameworks():
    text = (ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8").lower()
    for name in ("pyobjc-framework-avfoundation", "pyobjc-framework-servicemanagement",
                 "pyobjc-framework-coreaudio", "pyobjc-framework-coremedia"):
        assert name in text


@pytest.mark.parametrize("name", ["UNSIGNED_LINK", "SETUP_LINK"])
def test_the_install_page_has_the_section_the_guide_links_to(name):
    from sayso.app import guide
    page, anchor = getattr(guide, name).split("#")
    assert page == "https://github.com/syahi-labs/sayso/blob/main/docs/install.md"
    headings = [l.lstrip("# ").strip().lower().replace(".", "").replace(" ", "-")
                for l in (ROOT / "docs" / "install.md").read_text(encoding="utf-8").splitlines() if l.startswith("#")]
    assert anchor in headings


def test_closing_the_guide_window_tells_the_app():
    """The question comes for the red button and Command-W only. A window that a quit takes along
    says windowWillClose, so that must not count. `selftest --ui` closes a real window, never on
    screen, both ways."""
    pytest.importorskip("AppKit")
    from sayso.app import ui

    told = []
    delegate = ui._GuideDelegate.alloc().init()
    assert delegate.windowShouldClose_(None)   # before it has its controller: nothing to tell
    delegate.controller = types.SimpleNamespace(guide_closed=lambda: told.append(1))
    assert delegate.windowShouldClose_(None) and told == [1]
    assert not delegate.respondsToSelector_("windowWillClose:")
    text = (APP_DIR / "ui.py").read_text(encoding="utf-8")
    guide_window = text[text.index("class GuideWindow"):text.index("class ReportWindow")]
    assert "self.window.setDelegate_(self._delegate)" in guide_window
    assert "self._delegate.controller = controller" in guide_window


def test_you_are_ready_counts_as_closing_the_guide():
    """Nothing is left to come back for, also when the person quits Sayso on that page. At the next
    start the guide could not tell: it reads the Globe key setting only while it is open."""
    pytest.importorskip("AppKit")
    from sayso.app import guide as g, ui

    told = []

    def draw(step, status):
        window = mock.MagicMock(_step_rows={}, radios={})
        window.controller.guide.rows.return_value = []
        window.controller.guide.view.return_value = g.StepView(
            step=step, number=1, total=1, heading="", status=status, message="")
        window.controller.guide_closed = lambda: told.append((step, status))
        ui.GuideWindow.reload(window)

    draw(g.TRY_IT, g.DONE)
    draw(g.FINISHED, g.TODO)       # "A step still needs you."
    assert told == []
    draw(g.FINISHED, g.DONE)
    assert told == [(g.FINISHED, g.DONE)]


def test_voiceover_hears_that_sayso_started_did_not_start_or_ended(monkeypatch):
    """The step stays on show then. Only "done" was said, so somebody who does not see the page
    waited for a start that had failed."""
    pytest.importorskip("AppKit")
    from sayso.app import guide as g, ui

    heard, window = [], mock.MagicMock(_step_rows={}, radios={}, _shown_step=None)
    monkeypatch.setattr(ui, "_announce", lambda _window, text: heard.append(text))
    window.controller.guide.rows.return_value = []

    def draw(heading, message, status=g.TODO, step=g.TRY_IT):
        heard.clear()
        window.controller.guide.view.return_value = g.StepView(
            step=step, number=8, total=9, heading=heading, status=status, message=message)
        ui.GuideWindow.reload(window)
        ui.GuideWindow.reload(window)      # drawn again once a second
        return list(heard)

    draw("Try it", g.STARTING)
    assert draw(g.NOT_RUNNING, "Your Mac is low on memory.") == [
        "Sayso is not running. Your Mac is low on memory."]
    assert draw("Try it", g.STARTING) == ["Try it. Starting…"]
    assert draw("Try it", "Hold Fn and say something.") == ["Try it. Hold Fn and say something."]
    assert draw("Try it", "Hold Fn and say something else.") == []
    assert draw("Try it", g.STEP_OPEN) == [f"Try it. {g.STEP_OPEN}"]      # a permission is off
    assert draw(g.NOT_RUNNING, "Sayso stopped.") == ["Sayso is not running. Sayso stopped."]
    assert draw(g.NOT_RUNNING, "Your settings file has a mistake.") == [
        "Sayso is not running. Your settings file has a mistake."]
    assert draw("Try it", "It works.", g.DONE) == ["Try it, done"]
    assert draw("Try it", "It works.", g.TODO) == []
    window.window.isVisible.return_value = False
    assert draw(g.NOT_RUNNING, "Your Mac is low on memory.") == []
    window.window.isVisible.return_value = True
    assert draw(g.NOT_RUNNING, "Your Mac is low on memory.") == []        # that was long ago
    assert draw(g.ALMOST_READY, g.STARTING, step=g.FINISHED) == []        # _step_changed tells it


def test_voiceover_hears_that_access_for_chosen_apps_is_not_enough(monkeypatch):
    """macOS 27.3. The person has just allowed Sayso, and the step stays open: only the page says
    why."""
    pytest.importorskip("AppKit")
    from sayso.app import guide as g, ui

    heard, window = [], mock.MagicMock(_step_rows={}, radios={}, _shown_step=None)
    monkeypatch.setattr(ui, "_announce", lambda _window, text: heard.append(text))
    window.controller.guide.rows.return_value = []
    for message, status in ((g.OVERRIDE_WAY, g.TODO), (g.CHOSEN_APPS_ONLY, g.TODO),
                            ("Allowed.", g.DONE)):
        window.controller.guide.view.return_value = g.StepView(
            step=g.ACCESSIBILITY, number=3, total=9, heading="Override", status=status,
            message=message)
        ui.GuideWindow.reload(window)
    assert heard == [f"Override. {g.CHOSEN_APPS_ONLY}", "Override, done"]


@pytest.mark.parametrize("heading, message, heard", [
    ("Sayso is not running", "Your settings file has a mistake.",
     "Sayso is not running. Your settings file has a mistake."),
    ("Try it", "Starting…", "Try it. Starting…"),
    ("Microphone", "So Sayso can hear you.", "Microphone")])
def test_voiceover_hears_why_sayso_does_not_run_when_the_page_opens(monkeypatch, heading, message,
                                                                    heard):
    """That page can be the first one a person meets. The other pages are read by moving on them."""
    pytest.importorskip("AppKit")
    from sayso.app import guide as g, ui

    said = []
    monkeypatch.setattr(ui, "_announce", lambda _window, text: said.append(text))
    ui.GuideWindow._step_changed(mock.MagicMock(), g.StepView(
        step=g.TRY_IT, number=1, total=9, heading=heading, status=g.TODO, message=message),
        animate=False)
    assert said == [heard]


@pytest.mark.parametrize("problem", ["", "Sayso could not save your choice."])
def test_voiceover_hears_what_the_language_display_step_asks(monkeypatch, problem):
    """Its heading is only a name, and the keyboard is on Continue. Somebody who only listens took
    the choice that was already there and never heard that there was one."""
    pytest.importorskip("AppKit")
    from sayso.app import guide as g, ui

    said = []
    monkeypatch.setattr(ui, "_announce", lambda _window, text: said.append(text))
    ui.GuideWindow._step_changed(mock.MagicMock(), g.StepView(
        step=g.SCRIPT, number=7, total=9, heading=g.HEADINGS[g.SCRIPT], status=g.TODO,
        message=g.SCRIPT_MESSAGE, detail=problem, script_choice="devanagari"), animate=False)
    assert said == [f"Language display. {problem or g.SCRIPT_MESSAGE}"]


@pytest.mark.parametrize("on_screen", [False, True])
def test_voiceover_hears_the_page_once_when_the_guide_opens(monkeypatch, on_screen):
    """The page is drawn before the window comes to the front, and nothing is said while nobody can
    see it. So an opening said nothing at all, not even why Sayso does not run."""
    pytest.importorskip("AppKit")
    from sayso.app import guide as g, ui

    heard, window = [], mock.MagicMock(_step_rows={}, radios={}, _shown_step=None)
    window.window.isVisible.return_value = on_screen
    window.reload = lambda: ui.GuideWindow.reload(window)
    window._step_changed = lambda view, animate: ui.GuideWindow._step_changed(
        window, view, animate=animate)
    window.controller.guide.rows.return_value = []
    window.controller.guide.view.return_value = g.StepView(
        step=g.WELCOME, number=1, total=9, heading=g.NOT_RUNNING, status=g.TODO,
        message="Your settings file has a mistake.")
    monkeypatch.setattr(ui, "_announce", lambda _window, text: heard.append(text))
    monkeypatch.setattr(ui, "_bring_front",
                        lambda front: setattr(front.isVisible, "return_value", True))
    ui.GuideWindow.show(window)
    assert heard == ["Sayso is not running. Your settings file has a mistake."]
    ui.GuideWindow.show(window)               # opened from the menu while it is open
    assert len(heard) == 1


def test_a_try_again_that_finds_the_same_shows_that_it_looked():
    """The settings file is still wrong, so the page stays as it is, and the button seemed dead."""
    pytest.importorskip("AppKit")
    from sayso.app import guide as g, ui

    def page(message, heading=g.NOT_RUNNING):
        return g.StepView(step=g.WELCOME, number=1, total=9, heading=heading, status=g.TODO,
                          message=message)

    def click(before, after):
        shown = []
        window = types.SimpleNamespace(
            controller=types.SimpleNamespace(guide=types.SimpleNamespace(primary=lambda: False)),
            _drawn=before, reload=lambda: (shown.append("drawn"), setattr(window, "_drawn", after)),
            _step_changed=lambda view, animate: shown.append((view.message, animate)))
        ui.GuideWindow._primary(window)
        return shown

    wrong = "Your settings file has a mistake."
    assert click(page(wrong), page(wrong)) == ["drawn", (wrong, True)]
    # Another reason, or none any more: drawing the page says so already.
    assert click(page(wrong), page("Your Mac is low on memory.")) == ["drawn"]
    assert click(page(wrong), page("What Sayso does.", "Welcome")) == ["drawn"]
    # A page that only waits, for the prompt of macOS say.
    waits = dataclasses.replace(page("Allow it.", "Accessibility"), detail="macOS may ask again.")
    assert click(waits, waits) == ["drawn"]

    # A choice that Continue could not save. The page got one more line then, or stayed as it was.
    asks = dataclasses.replace(page("Choose one.", "Language display"), step=g.SCRIPT,
                               script_choice="roman")
    failed = dataclasses.replace(asks, detail=g.SCRIPT_NOT_SAVED)
    assert click(asks, failed) == click(failed, failed) == ["drawn", ("Choose one.", True)]
    assert click(failed, page("Hold Fn and say something.", "Try it")) == ["drawn"]    # saved now
    assert click(page("Set.", "Globe key"), asks) == ["drawn"]      # the step before leads here


@pytest.mark.parametrize("by", ["Try Again", "opening the guide"])
def test_voiceover_hears_a_reason_once_when_the_start_fails_while_the_page_is_drawn(monkeypatch, by):
    """With too little memory a start fails within a moment. The page then still says that Sayso
    is starting, and the next look at it says why it does not run."""
    pytest.importorskip("AppKit")
    from sayso.app import guide as g, ui

    def page(heading, message):
        return g.StepView(step=g.TRY_IT, number=8, total=9, heading=heading, status=g.TODO,
                          message=message)

    low, starts = page(g.NOT_RUNNING, "Your Mac is low on memory."), page("Try it", g.STARTING)
    heard, now = [], [low]
    window = mock.MagicMock(_step_rows={}, radios={}, _shown_step=None)
    window.window.isVisible.return_value = by == "Try Again"
    window.reload = lambda: ui.GuideWindow.reload(window)
    window._step_changed = lambda view, animate: ui.GuideWindow._step_changed(
        window, view, animate=animate)
    guide = window.controller.guide
    guide.view.side_effect = lambda: now[0]
    guide.primary.side_effect = guide.resume.side_effect = lambda: now.__setitem__(0, starts)
    guide.rows.side_effect = lambda: now.__setitem__(0, low) or []      # fails while it is drawn
    monkeypatch.setattr(ui, "_announce", lambda _window, text: heard.append(text))
    monkeypatch.setattr(ui, "_bring_front",
                        lambda front: setattr(front.isVisible, "return_value", True))
    window.reload()                              # the page as it stands before the click
    heard.clear()
    if by == "Try Again":
        ui.GuideWindow._primary(window)
    else:
        ui.GuideWindow.show(window)
    window.reload()                              # the next look, about a second later
    window.reload()
    assert heard == [f"Try it. {g.STARTING}", "Sayso is not running. Your Mac is low on memory."]


@pytest.mark.parametrize("why", ["", "Sayso is using the microphone."])
def test_the_microphone_button_of_check_setup_is_off_with_its_reason(monkeypatch, why):
    pytest.importorskip("AppKit")
    from sayso.app import ui

    said, on, front = [], [], []
    window = types.SimpleNamespace(
        controller=types.SimpleNamespace(no_mic_test=lambda: why), window="Check Setup",
        mic_button=types.SimpleNamespace(setEnabled_=on.append), set_mic=said.append)
    monkeypatch.setattr(ui, "_bring_front", front.append)
    ui.ReportWindow.show(window)
    assert (on, said, front) == ([not why], [why] if why else [], ["Check Setup"])


def test_the_last_button_of_the_guide_counts_as_closing_it():
    """The program closes the window then, and macOS asks nobody."""
    pytest.importorskip("AppKit")
    from sayso.app import ui

    done, happened = [False], []
    window = types.SimpleNamespace(
        controller=types.SimpleNamespace(
            guide=types.SimpleNamespace(primary=lambda: done[0]),
            guide_closed=lambda: happened.append("seen")),
        _drawn=types.SimpleNamespace(heading="You are ready", script_choice=None),
        window=types.SimpleNamespace(close=lambda: happened.append("closed")),
        reload=lambda: happened.append("drawn"))
    ui.GuideWindow._primary(window)
    done[0] = True
    ui.GuideWindow._primary(window)
    assert happened == ["drawn", "seen", "closed"]


def test_the_guide_window_has_a_default_button_voiceover_labels_and_reduce_motion():
    """The window cannot be opened in the suite, so its promises are checked in the source;
    `selftest --ui` builds it and draws every step offscreen."""
    text = (APP_DIR / "ui.py").read_text(encoding="utf-8")
    guide_window = text[text.index("class GuideWindow"):text.index("class ReportWindow")]
    assert 'self.primary.setKeyEquivalent_("\\r")' in guide_window     # blue, Return
    assert "_label(guide_mod.title(step)" in guide_window    # one name depends on the macOS version
    assert "accessibilityDisplayShouldReduceMotion" in text
    assert "if animate and self.window.isVisible() and not _reduce_motion()" in guide_window
    assert guide_window.count("setAccessibilityLabel_") >= 4
    assert "NSAccessibilityAnnouncementRequestedNotification" in text
    assert "makeFirstResponder_(self.box)" in guide_window   # Try it pastes into the box
    assert text.count("problems += _check_guide_window(window)") == 2   # plain, and at its fullest
    assert "_fit(" not in guide_window                       # one size: the window never jumps
    assert "setAccessibilityRole_(NSAccessibilityGroupRole)" in guide_window
    assert "radio.setTag_(index)" in guide_window            # one radio group, one action
    assert 'f"{view.heading}, done"' in guide_window          # a step that finishes by itself
    assert "self.controller.guide.poll()" in text            # the visible window's poll
    assert "step is not fully visible" in text
