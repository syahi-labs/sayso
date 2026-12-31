"""PRIVACY.md has one table of every connection Sayso can make. These tests hold it to the code: a
new place that can open a connection or hands over to a library that can, a new library and a new
address fail here until somebody has looked at it and the table names it. So does a new version of
a library that goes online by itself.

They do not see when a library goes online in a place they know. "A new connection" in
docs/maintainers.md says what to do about that."""
import ast
import re
import socket
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest

from sayso.app.download import HubSource, source_for
from sayso.config import Config, load_config
from sayso.refine.endpoint import host_of, is_loopback_host
from sayso.stt.models import DEFAULT_MODEL, MODELS
from sayso.stt.whisper_local import make_weights_model_factory
from sayso.stt.whispercpp import PyWhisperCppEngine

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "sayso"
COLUMNS = ["What", "Where to", "When", "What is sent", "How to keep it off"]

# The rows of the table that are a connection, by their first cell.
SPEECH_MODEL = "Speech model download"
OTHER_SPEECH_MODELS = "Other speech models"
SMART_MODEL = "Polished clean-up model download"
SPEECH_SERVER = "Speech on a server"
CLEAN_UP_SERVER = "Clean-up on your own server"
LEARN_MORE = "Learn More in the setup guide"
DOWNLOAD_PAGE = "Open Download Page in the menu"

# What can open a connection, or start or load something that can, by its full name in Python.
CAN_CONNECT = re.compile(
    # Python's own modules, and programs
    r"(socket|ssl|asyncio|http|urllib\.request|ftplib|smtplib|imaplib|poplib|xmlrpc|socketserver"
    r"|multiprocessing|webbrowser|subprocess|logging\.handlers|wsgiref|pty|os\.(system|popen|exec\w*|spawn\w*|posix_spawn\w*)"
    # macOS classes
    r"|(\w+\.)*(NSURL\w*|NSTask|NSAppleScript|WK\w+)"
    # the libraries Sayso uses that have network code (faster_whisper's voice detector has none)
    r"|huggingface_hub|av(\.container)?\.open|faster_whisper(?!\.vad)|pywhispercpp|llama_cpp\.Llama"
    # ways to load more code
    r"|ctypes\.(CDLL|cdll|PyDLL|pydll|util)|objc\.loadBundle|importlib\.import_module|__import__"
    r"|exec|eval)(\.|$)")
# The same for a name on any object: the macOS calls that take an address, and Sayso's own
# functions that fetch a file or reach a server.
CONNECTS_BY_NAME = re.compile(r"openURL|ContentsOfURL|ReferencingURL|URLSession|_https_urlopen$|fetch_part$"
                              r"|open_url$|^open_link$")
# Every library the code imports. Before you add one, read whether it opens a connection by
# itself, for example to count its users, and put what can open one into CAN_CONNECT.
LIBRARIES = {"AVFoundation", "AppKit", "ApplicationServices", "CoreFoundation", "Foundation",
             "PyObjCTools", "Quartz", "ServiceManagement", "av", "faster_whisper",
             "huggingface_hub", "llama_cpp", "numpy", "objc", "psutil", "pynput",
             "pywhispercpp", "_pywhispercpp",   # the second is whisper.cpp itself: no network code
             "sayso", "sounddevice"}

# Every place that uses one of them, and its row in the table.
PLACES = {
    "app/download.py HubSource.fetch": OTHER_SPEECH_MODELS,
    "app/download.py HubSource.fetch.Bar": OTHER_SPEECH_MODELS,
    "stt/models.py _HttpsOnlyRedirect": SPEECH_MODEL,
    "stt/models.py _https_urlopen": SPEECH_MODEL,
    "stt/models.py _open": SPEECH_MODEL,
    "stt/models.py _ensure_locked": SPEECH_MODEL,
    "stt/whisper_local.py _default_model_factory": OTHER_SPEECH_MODELS,
    "stt/whisper_local.py make_weights_model_factory.factory": OTHER_SPEECH_MODELS,
    "refine/smart_model.py _ensure_locked": SMART_MODEL,
    "connect.py _NoRedirect": SPEECH_SERVER,
    "connect.py _HttpsRedirectOnly": SPEECH_SERVER,
    "connect.py _straight": SPEECH_SERVER,
    "connect.py _TellsHttp": SPEECH_SERVER,
    "connect.py _TellsHttps": SPEECH_SERVER,
    "connect.py hang_up": SPEECH_SERVER,   # and the clean-up server
    "connect.py open_url": SPEECH_SERVER,
    "stt/remote.py _default_get": SPEECH_SERVER,
    "stt/remote.py _default_post": SPEECH_SERVER,
    "refine/openai_refiner.py _work": CLEAN_UP_SERVER,
    "app/ui.py AppKitShell.open_link": LEARN_MORE,   # and Open Download Page
    "app/ui.py GuideWindow._open_link": LEARN_MORE,
    "app/controller.py AppController._handle": DOWNLOAD_PAGE,
}
# The places that open no connection, and what they do instead.
STAYS_ON_THIS_MAC = {
    "access.py _constant": "loads ApplicationServices, to read a constant about a permission",
    "app/global_shortcut.py _Carbon.__init__": "loads Carbon, for the Use Original shortcut",
    "app/global_shortcut.py self_check": "loads Carbon, to see if it has what that shortcut needs",
    "app/permissions.py MacPermissions.__init__": "runs open, to show a page of System Settings",
    "app/restart.py Helper.__init__": "runs a shell that opens this same app again, once it ended",
    "app/restart.py _original_place": "loads Security, to read where the app was opened from",
    "app/ui.py AppKitShell.open_folder": "shows a folder in Finder",
    "app/ui.py framework_problems": "imports the macOS frameworks the app needs",
    "cli.py _selftest_huggingface_hub": "reads two settings of huggingface_hub",
    "connect.py is_unverified": "looks at an error, to see if it is about a certificate",
    "doctor.py _input_monitoring": "loads IOKit, to read a permission",
    "doctor.py _secure_input_pid": "runs ioreg, to read which app has Secure Keyboard Entry on",
    "inject.py MacClipboard.read": "runs pbpaste, to read the clipboard",
    "inject.py MacClipboard.write": "runs pbcopy, to write the clipboard",
    "keylayout.py _frameworks": "loads Carbon, to read the keyboard layout",
    "live.py lower_thread_priority": "loads the system library, to lower a thread's priority",
    "recorder.py _default_input_device": "loads CoreAudio, to read which microphone is the default",
    "refine/smart.py _default_loader": "loads the model file it is given",
    "sounds.py _load_libraries": "loads AudioToolbox, to play the start and stop sounds",
    "stt/whisper_local.py hub_cache_dir": "reads from huggingface_hub where its cache is",
    "stt/whispercpp.py PyWhisperCppEngine.__init__.CodeKeepingModel":
        "loads the model file it is given",
    "stt/whispercpp.py PyWhisperCppEngine.__init__.CodeKeepingModel._transcribe":
        "decodes with that model",
}
# The packages in uv.lock that can go online by themselves: the version somebody has looked at, and
# what makes it go online. An upgrade can change what a library sends, so it fails here until
# somebody has looked again.
GO_ONLINE = {
    "faster-whisper": ("1.2.1", "fetches a model it gets by name, or a tokenizer a folder lacks"),
    "hf-xet": ("1.6.0", "fetches files for huggingface-hub, with a client of its own"),
    "huggingface-hub": ("1.29.0", "fetches files. sayso/__init__.py switches off its usage data "
                                  "and keeps a saved token back"),
    "llama-cpp-python": ("0.3.38", "fetches a model it gets by name. Sayso gives it a file"),
    "onnxruntime": ("1.29.0", "sends usage data to Microsoft. sayso/__init__.py switches that off"),
    "pywhispercpp": ("1.5.1", "fetches a model it gets by name. Sayso gives it a file"),
    "tokenizers": ("0.23.1", "fetches a tokenizer it gets by name, for faster-whisper"),
}
# The other packages that Sayso installs. They have no network code, or use it only for an address
# that somebody gives them, as httpx, requests and av (FFmpeg) do.
OTHER_PACKAGES = set("""
    anyio av certifi cffi charset-normalizer click colorama ctranslate2 diskcache
    evdev filelock flatbuffers fsspec h11 httpcore httpx idna jinja2 markupsafe numpy
    packaging platformdirs protobuf psutil pycparser pynput pyobjc-core
    pyobjc-framework-applicationservices pyobjc-framework-avfoundation pyobjc-framework-cocoa
    pyobjc-framework-coreaudio pyobjc-framework-coremedia pyobjc-framework-coretext
    pyobjc-framework-quartz pyobjc-framework-servicemanagement python-xlib pyyaml requests six
    sounddevice tqdm typing-extensions urllib3""".split())
WHAT_TO_DO = ("can open a connection, or start or load something that can. If it does, give it a "
              "row in the table in PRIVACY.md and list it in PLACES. If it does not, list it in "
              "STAYS_ON_THIS_MAC and say what it does")


# ---- reading the code ----------------------------------------------------------------------------

def _dotted(node: ast.AST) -> str:
    """`urllib.request.urlopen` for that chain of names, "" when it does not start at a name."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        head = _dotted(node.value)
        return f"{head}.{node.attr}" if head else ""
    return ""


def _imports(tree: ast.AST) -> dict[str, str]:
    """What each imported name stands for, as in {"urlopen": "urllib.request.urlopen"}."""
    names = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                top = a.name.split(".")[0]
                names[a.asname or top] = a.name if a.asname else top
        elif isinstance(node, ast.ImportFrom) and not node.level:
            names |= {a.asname or a.name: f"{node.module}.{a.name}" for a in node.names}
    return names


def connecting_places(source: str) -> set[str]:
    """The functions of one file that use something that can open a connection. Type hints do not
    count, and "" is the code outside any function."""
    tree = ast.parse(source)
    imports, found = _imports(tree), set()

    def visit(node: ast.AST, where: str) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            where = f"{where}.{node.name}".lstrip(".")
        name = _dotted(node)
        if name:
            head, _, rest = name.partition(".")
            if CAN_CONNECT.match(imports.get(head, head) + (f".{rest}" if rest else "")):
                found.add(where)
        if CONNECTS_BY_NAME.search(getattr(node, "attr", "") or getattr(node, "id", "")):
            found.add(where)
        for field, value in ast.iter_fields(node):
            if field not in ("annotation", "returns"):
                for child in value if isinstance(value, list) else [value]:
                    if isinstance(child, ast.AST):
                        visit(child, where)

    visit(tree, "")
    return found


def libraries(source: str) -> set[str]:
    """The packages one file imports that are not part of Python."""
    found = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and not node.level:
            found.add(node.module.split(".")[0])
    return found - set(sys.stdlib_module_names)


def web_addresses(source: str) -> set[str]:
    """The hosts of the web addresses in the strings of one file. Comments and docstrings do not
    count."""
    tree = ast.parse(source)
    docstrings = {id(node.body[0].value) for node in ast.walk(tree)
                  if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef))
                  and node.body and isinstance(node.body[0], ast.Expr)}
    return {host for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
            and id(node) not in docstrings
            for host in re.findall(r"https?://([\w-]+(?:\.[\w-]+)*)", node.value)}


def installed_packages() -> dict[str, str]:
    """Every package that Sayso installs with all its extras, and its version in uv.lock. The ones
    that only the tests and the app build need are not among them."""
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    packages = {package["name"]: package for package in lock["package"]}
    sayso, found = packages["syahi-sayso"], {}
    todo = [*sayso["dependencies"], *sum(sayso["optional-dependencies"].values(), [])]
    while todo:
        package = packages[todo.pop()["name"]]
        if package["name"] not in found:
            found[package["name"]] = package["version"]
            todo += package.get("dependencies", [])
    return found


def in_all_files(read) -> dict[str, set[str]]:
    return {str(path.relative_to(SRC)): read(path.read_text(encoding="utf-8"))
            for path in sorted(SRC.rglob("*.py"))}


# ---- reading the table ---------------------------------------------------------------------------

def table_and_rest() -> tuple[list[dict[str, str]], str]:
    """The rows of the table, and the text of PRIVACY.md below it."""
    text = (ROOT / "PRIVACY.md").read_text(encoding="utf-8")
    assert "\n| What | Where to |" in text, "PRIVACY.md has no table of connections"
    table, _, rest = text[text.index("\n| What | Where to |"):].strip().partition("\n\n")
    cells = [[cell.strip() for cell in line.strip("|").split("|")] for line in table.splitlines()]
    assert cells[0] == COLUMNS and all(len(row) == len(COLUMNS) and all(row) for row in cells)
    return [dict(zip(COLUMNS, row)) for row in cells[2:]], rest


# ---- the table is what the code does -------------------------------------------------------------

def test_every_place_that_can_connect_is_in_the_table_or_stays_on_this_mac():
    found = {f"{path} {where}" for path, wheres in in_all_files(connecting_places).items()
             for where in wheres}
    assert not set(PLACES) & set(STAYS_ON_THIS_MAC)
    new = sorted(found - set(PLACES) - set(STAYS_ON_THIS_MAC))
    assert not new, f"{', '.join(new)}: {WHAT_TO_DO}"
    gone = sorted((set(PLACES) | set(STAYS_ON_THIS_MAC)) - found)
    assert not gone, f"{', '.join(gone)}: not in the code any more"


def test_every_library_is_known():
    for path, names in in_all_files(libraries).items():
        new = sorted(names - LIBRARIES)
        assert not new, f"{path} imports {', '.join(new)}: does it open a connection? See LIBRARIES"


def test_every_package_sayso_installs_was_looked_at():
    found = installed_packages()
    assert not set(GO_ONLINE) & OTHER_PACKAGES
    new = sorted(set(found) - set(GO_ONLINE) - OTHER_PACKAGES)
    assert not new, f"{', '.join(new)} in uv.lock: does it go online by itself? See GO_ONLINE"
    gone = sorted((set(GO_ONLINE) | OTHER_PACKAGES) - set(found))
    assert not gone, f"{', '.join(gone)}: not in uv.lock any more"
    for name, (version, _why) in GO_ONLINE.items():
        assert found[name] == version, (f"{name} is {found[name]} now. Look at what it sends, "
                                        "correct PRIVACY.md if needed, and write it into GO_ONLINE")


def test_every_web_address_in_the_code_is_in_the_table():
    rows, _rest = table_and_rest()
    named = " ".join(row["Where to"] for row in rows)
    for path, hosts in in_all_files(web_addresses).items():
        for host in hosts:
            assert (f"`{host}`" in named or is_loopback_host(host)
                    or host.endswith(".example.com")), f"{path}: {host} is not in the table"


def test_the_table_has_a_row_for_each_connection_and_no_other():
    rows, _rest = table_and_rest()
    names = [row["What"] for row in rows]
    never = [row["What"] for row in rows if row["When"] == "Never"]
    assert len(names) == len(set(names))
    assert set(names) - set(never) == set(PLACES.values())
    assert not set(never) & set(PLACES.values())
    for row in rows:
        if row["When"] == "Never":
            assert row["Where to"] == "Nowhere" and row["What is sent"] == "Nothing"
    for claim in ("analytics", "crash reports", "new version"):   # the "In short" list says so too
        assert any(claim in name.lower() for name in never), claim


def test_the_text_below_the_table_names_the_same_addresses_and_settings():
    rows, rest = table_and_rest()
    for row in rows:
        for name in re.findall(r"`([^`]+)`", " ".join(row.values())):
            assert name in rest, name


def test_each_speech_model_is_in_the_row_of_the_host_it_comes_from():
    where = {row["What"]: row["Where to"] for row in table_and_rest()[0]}
    for model in MODELS.values():
        row = SPEECH_MODEL if model.name == DEFAULT_MODEL else OTHER_SPEECH_MODELS
        assert f"`{host_of(model.url)}`" in where[row], model.name
    # The model that stands in for a speech server that does not answer is one of faster-whisper's.
    away = load_config(None, {"stt.backend": "remote", "stt.remote_url": "https://speech.example.com"})
    assert isinstance(source_for(away), HubSource)
    when = {row["What"]: row["When"] for row in table_and_rest()[0]}
    assert "speech server" in when[OTHER_SPEECH_MODELS]
    assert "speech server" not in when[SPEECH_MODEL]


def test_a_new_install_sends_nothing_to_a_server():
    cfg = Config()
    assert cfg.stt.backend == "auto" and cfg.stt.remote_url == ""
    assert cfg.refine.backend == "basic" and cfg.refine.base_url == ""
    rows, _rest = table_and_rest()
    for section, key in re.findall(r"`(stt|refine)\.(\w+)", str(rows)):
        assert hasattr(getattr(cfg, section), key), f"{section}.{key} is not a setting"


# ---- a model that is there is loaded without a request -------------------------------------------

class Asked(Exception):
    """Not an OSError, so that no library takes it for a bad network and tries again."""


@pytest.fixture
def asked(monkeypatch):
    """The hosts that somebody wanted to reach. Nothing gets out."""
    hosts = []

    def look_up(host, *args, **kwargs):
        hosts.append(host)
        raise Asked(host)

    monkeypatch.setattr(socket, "getaddrinfo", look_up)
    monkeypatch.setenv("no_proxy", "*")   # a web proxy would be looked up instead
    return hosts


def test_faster_whisper_asks_nobody_when_a_model_folder_is_complete(asked, monkeypatch, tmp_path):
    import ctranslate2
    import tokenizers
    from huggingface_hub import constants

    # Everything but the model itself is the real library.
    monkeypatch.setattr(ctranslate2.models, "Whisper",
                        lambda *args, **kwargs: SimpleNamespace(is_multilingual=True))
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    (tmp_path / "model.bin").write_bytes(b"made up")
    tokenizer = tmp_path / "tokenizer.json"
    tokenizers.Tokenizer(tokenizers.models.WordLevel({"a": 0}, unk_token="a")).save(str(tokenizer))
    load = make_weights_model_factory(str(tmp_path))
    load("medium", "int8")
    assert asked == []

    tokenizer.unlink()   # PRIVACY.md names this one
    with pytest.raises(Asked):
        load("medium", "int8")
    assert set(asked) == {"huggingface.co"}


def test_whisper_cpp_asks_nobody_for_a_model_file(asked, monkeypatch, tmp_path):
    library = pytest.importorskip("pywhispercpp.model")
    monkeypatch.setattr(library.Model, "_init_model", lambda self: None)   # the load itself
    path = tmp_path / "ggml-small.bin"
    path.write_bytes(b"made up")
    assert PyWhisperCppEngine(path, beam_size=1, use_gpu=False).model.model_path
    path.unlink()
    assert not PyWhisperCppEngine(path, beam_size=1, use_gpu=False).model.model_path
    assert asked == []


# ---- a new one is noticed ------------------------------------------------------------------------

@pytest.mark.parametrize("line", [
    "import urllib.request\ndef f(): urllib.request.urlopen(address)",
    "from urllib.request import urlopen as get\ndef f(): get(address)",
    "from urllib import request\ndef f(): request.urlopen(address)",
    "import http.client as h\ndef f(): return h.HTTPSConnection",
    "def f():\n    import socket\n    socket.create_connection(address)",
    "import logging.handlers\ndef f(): logging.handlers.HTTPHandler(address, '/')",
    "from wsgiref.simple_server import make_server\ndef f(): make_server('', 80, app)",
    "import pty\ndef f(): pty.spawn(['curl', address])",
    "import av\ndef f(): av.open(address)",
    "def f(sound): sound.initByReferencingURL_(address)",
    "import subprocess\ndef f(): subprocess.run(['curl', address])",
    "import os\ndef f(): os.system('curl ' + address)",
    "from Foundation import NSURLSession\ndef f(): NSURLSession.sharedSession()",
    "def f(workspace): workspace.openURL_(address)",
    "from faster_whisper import WhisperModel\ndef f(): WhisperModel('small')",
    "from ..stt import models as _m\ndef f(): _m._https_urlopen(address)",
    "from .connect import open_url\ndef f(): open_url(address, 3)",
    "def f(shell): shell.open_link(address)",
    "import importlib\ndef f(): importlib.import_module('requests')",
    "import ctypes\ndef f(): ctypes.cdll.LoadLibrary('libcurl.dylib')",
])
def test_a_new_place_that_can_connect_is_found(line):
    assert connecting_places(line) == {"f"}


def test_what_opens_no_connection_is_left_alone():
    assert connecting_places("import urllib.parse, urllib.error, os\n"
                             "def f(e: urllib.error.HTTPError):\n"
                             "    return urllib.parse.urlsplit(os.environ['X'])") == set()
    assert connecting_places("import http.client\nclass C:\n"
                             "    conn: http.client.HTTPConnection | None = None") == set()
    assert connecting_places("from faster_whisper.vad import VadOptions\n"
                             "def f(): VadOptions()") == set()


def test_a_new_library_and_a_new_address_are_found():
    source = "import json\nfrom . import x\nfrom sentry_sdk.hub import Hub"
    assert libraries(source) == {"sentry_sdk"}
    assert web_addresses('"""See https://docs.example.org."""\n# https://comment.example.org\n'
                         'URL = "https://updates.example.org/v1"') == {"updates.example.org"}
