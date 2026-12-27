import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sayso.stt import whisper_local
from sayso.stt.base import Transcript
from sayso.stt.chunking import CHUNK_THRESHOLD_S, Chunk
from sayso.stt.whisper_local import WhisperLocalTranscriber, whisper_cache_present

PROMPT = "हाँ, तो आज का plan यह है: पहले meeting, फिर client call. Let's get started. Okay, done. ठीक है।"
LONG_SAMPLES = int(CHUNK_THRESHOLD_S * 16000) + 16000  # one second past the chunking threshold


def seg(text, **extra):
    return SimpleNamespace(text=text, **extra)


class FakeModel:
    def __init__(self, segs=None, language="hi"):
        self.calls = []
        self.segs = segs if segs is not None else [
            seg(" मैं आज", avg_logprob=-0.2, no_speech_prob=0.1),
            seg(" meeting में हूँ ", avg_logprob=-0.4, no_speech_prob=0.3),
        ]
        self.language = language

    def transcribe(self, audio, **kw):
        self.calls.append((audio, kw))
        info = SimpleNamespace(language=self.language, duration=len(audio) / 16000)
        return iter(self.segs), info


def make(fake, prompt=PROMPT, device="cuda"):
    # device defaults to "cuda" here (unlike the class's own "cpu" default) because most of
    # this file's long-clip fixtures exist to exercise the chunked path, which now only
    # engages on device="cuda" (see chunking.should_chunk); the fake model does not care what
    # string it is handed either way. Tests of the class's own device default construct it
    # directly instead of going through this helper (test_default_device_is_cpu).
    return WhisperLocalTranscriber("small", "int8", initial_prompt=prompt, beam_size=5,
                                   model_factory=lambda size, ct, device: fake, device=device)


def test_joins_segments_and_reports_language(tone_audio):
    audio, sr = tone_audio
    fake = FakeModel()
    t = make(fake).transcribe(audio, sr, "hi")
    assert isinstance(t, Transcript)
    assert t.text == "मैं आज meeting में हूँ"
    assert t.language == "hi"
    assert t.backend == "whisper"
    assert abs(t.duration_s - 1.0) < 1e-6


def test_passes_language_prompt_vad_beam_and_no_conditioning(tone_audio):
    audio, sr = tone_audio
    fake = FakeModel()
    make(fake).transcribe(audio, sr, "hi")
    _, kw = fake.calls[0]
    assert kw["language"] == "hi"
    assert kw["initial_prompt"] == PROMPT
    assert kw["vad_filter"] is True
    assert kw["beam_size"] == 5
    assert kw["condition_on_previous_text"] is False


def test_the_temperature_fallback_is_left_to_faster_whisper_by_default(tone_audio):
    """What Sayso ships: faster-whisper's own temperature ladder, so a decode that fails its
    checks is done again by sampling. Off (`fallback_ladder = False`, scripts/live_parity.py's
    deterministic check only): one decode at temperature 0, so the same audio gives the same
    text."""
    audio, sr = tone_audio
    fake = FakeModel()
    make(fake).transcribe(audio, sr, "hi")
    assert "temperature" not in fake.calls[0][1]
    assert WhisperLocalTranscriber.fallback_ladder is True
    fake = FakeModel()
    t = make(fake)
    t.fallback_ladder = False
    t.transcribe(audio, sr, "hi")
    assert fake.calls[0][1]["temperature"] == 0.0 and fake.calls[0][1]["beam_size"] == 5


def test_auto_language_passes_none(tone_audio):
    audio, sr = tone_audio
    fake = FakeModel()
    make(fake).transcribe(audio, sr, "auto")
    assert fake.calls[0][1]["language"] is None


def test_model_loaded_once_lazily():
    loads = []
    t = WhisperLocalTranscriber("small", "int8", PROMPT, 5,
                                model_factory=lambda s, c, d: loads.append(1) or FakeModel())
    assert loads == []
    a = np.zeros(16000, dtype=np.float32)
    t.transcribe(a, 16000, "hi")
    t.transcribe(a, 16000, "hi")
    assert loads == [1]


def test_resamples_when_not_16k():
    fake = FakeModel()
    t = make(fake)
    a = np.zeros(48000, dtype=np.float32)
    t.transcribe(a, 48000, "hi")
    audio_passed, _ = fake.calls[0]
    assert len(audio_passed) == 16000


def test_probabilities_are_means_over_segments(tone_audio):
    audio, sr = tone_audio
    t = make(FakeModel()).transcribe(audio, sr, "hi")
    assert abs(t.avg_logprob - (-0.3)) < 1e-9
    assert abs(t.no_speech_prob - 0.2) < 1e-9


def test_probabilities_are_none_when_segments_lack_them(tone_audio):
    audio, sr = tone_audio
    t = make(FakeModel(segs=[seg(" hello")])).transcribe(audio, sr, "en")
    assert t.avg_logprob is None and t.no_speech_prob is None


def test_prompt_echo_returns_empty_text_and_reason(tone_audio):
    audio, sr = tone_audio
    tr = make(FakeModel(segs=[seg(" हाँ, तो आज का plan यह है:"),
                              seg(" पहले meeting, फिर client call. Let's get started. Okay, done. ठीक है। ")]))
    t = tr.transcribe(audio, sr, "hi")
    assert t.text == "" and tr.last_reason == "prompt_echo"


def test_fragment_under_60_percent_passes_through_even_with_four_or_more_tokens(tone_audio):
    """A 4+ token fragment used to be flagged as an echo outright. The balanced default
    prompt is long enough that ordinary Hinglish speech ("पहले meeting, फिर client call.",
    5 tokens, ~32% of the prompt) would trip that rule, so only the length fraction counts
    now."""
    audio, sr = tone_audio
    said = "पहले meeting, फिर client call."
    tr = make(FakeModel(segs=[seg(" " + said + " ")]))
    assert tr.transcribe(audio, sr, "hi").text == said
    assert tr.last_reason == ""


def test_fragment_at_least_60_percent_is_still_an_echo(tone_audio):
    audio, sr = tone_audio
    prompt_words = PROMPT.split()
    fragment = ""
    for word in prompt_words:
        fragment = (fragment + " " + word).strip()
        if len(fragment) >= 0.6 * len(PROMPT):
            break
    tr = make(FakeModel(segs=[seg(" " + fragment + " ")]))
    assert tr.transcribe(audio, sr, "hi").text == ""
    assert tr.last_reason == "prompt_echo"


def test_a_vocabulary_phrase_spoken_alone_is_not_flagged_as_an_echo(tone_audio):
    """The vocabulary prompt only ever grows the base prompt (never shrinks the 60% echo
    threshold's denominator), so a single vocabulary entry spoken alone must still pass
    through exactly like an ordinary short dictation does."""
    from sayso.vocabulary import build_prompt

    audio, sr = tone_audio
    prompt, dropped = build_prompt(PROMPT, ["payment", "invoice", "client"])
    assert dropped == 0
    tr = make(FakeModel(segs=[seg(" payment ")]), prompt=prompt)
    t = tr.transcribe(audio, sr, "hi")
    assert t.text == "payment"
    assert tr.last_reason == ""


def test_short_dictation_that_appears_in_the_prompt_is_not_an_echo(tone_audio):
    """"meeting" and "client call" are substrings of the default prompt and are also
    exactly what a one-line dictation looks like. Dropping them lost real speech."""
    audio, sr = tone_audio
    for said in ("meeting", "call", "client call"):
        tr = make(FakeModel(segs=[seg(" " + said + " ")]))
        assert tr.transcribe(audio, sr, "hi").text == said, said
        assert tr.last_reason == "", said


def test_bilingual_dictation_from_the_default_prompt_is_not_an_echo(tone_audio):
    """The balanced default prompt intentionally reuses ordinary Hinglish phrasing
    ("आज का plan यह है", "Let's get started"). A speaker genuinely saying either of
    these must not be dropped as a prompt echo."""
    audio, sr = tone_audio
    for said in ("आज का plan यह है", "Let's get started"):
        tr = make(FakeModel(segs=[seg(" " + said + " ")]))
        assert tr.transcribe(audio, sr, "hi").text == said, said
        assert tr.last_reason == "", said


def test_blank_prompt_never_flags_an_echo(tone_audio):
    audio, sr = tone_audio
    tr = make(FakeModel(segs=[seg(" " + PROMPT + " ")]), prompt="")
    assert tr.transcribe(audio, sr, "hi").text == PROMPT
    assert tr.last_reason == ""


def test_transcript_that_contains_the_prompt_is_an_echo(tone_audio):
    audio, sr = tone_audio
    tr = make(FakeModel(segs=[seg(" " + PROMPT + " और कुछ")]))
    assert tr.transcribe(audio, sr, "hi").text == ""
    assert tr.last_reason == "prompt_echo"


def test_real_speech_is_not_an_echo(tone_audio):
    audio, sr = tone_audio
    tr = make(FakeModel())
    assert tr.transcribe(audio, sr, "hi").text == "मैं आज meeting में हूँ"
    assert tr.last_reason == ""


def test_whisper_cache_present_false_when_repo_dir_is_bare(tmp_path):
    """huggingface_hub creates the repo dir before any bytes are fetched, so a Ctrl+C one
    second into the first-run download leaves exactly this: a bare dir, no snapshots."""
    assert whisper_cache_present("small", hub_dir=tmp_path) is False
    (tmp_path / "models--Systran--faster-whisper-small").mkdir()
    assert whisper_cache_present("small", hub_dir=tmp_path) is False


def test_whisper_cache_present_false_when_snapshot_has_no_model_bin(tmp_path):
    snapshot = tmp_path / "models--Systran--faster-whisper-small" / "snapshots" / "abc123"
    snapshot.mkdir(parents=True)
    assert whisper_cache_present("small", hub_dir=tmp_path) is False


def test_whisper_cache_present_true_with_a_real_model_bin_file(tmp_path):
    snapshot = tmp_path / "models--Systran--faster-whisper-small" / "snapshots" / "abc123"
    snapshot.mkdir(parents=True)
    (snapshot / "model.bin").write_bytes(b"fake ct2 weights")
    assert whisper_cache_present("small", hub_dir=tmp_path) is True
    assert whisper_cache_present("medium", hub_dir=tmp_path) is False


def test_whisper_cache_present_default_lookup_targets_the_real_home(monkeypatch):
    """`isolate_home` moves HOME into the test's own temp dir, but the default lookup is
    pointed at the real cache on purpose so test_integration_slow can reuse the real model
    factory without a network download."""
    from conftest import REAL_HOME

    seen = []
    orig_is_dir = Path.is_dir

    def spy(self):
        seen.append(self)
        return orig_is_dir(self)

    monkeypatch.setattr(Path, "is_dir", spy)
    whisper_cache_present("medium")
    expected = ((REAL_HOME / ".cache" / "huggingface" / "hub").resolve()
                / "models--Systran--faster-whisper-medium" / "snapshots")
    assert seen and seen[0] == expected


def test_whisper_cache_present_true_with_a_symlinked_model_bin(tmp_path):
    """huggingface_hub's blob-cache layout: snapshot files are symlinks into blobs/."""
    repo = tmp_path / "models--Systran--faster-whisper-small"
    snapshot = repo / "snapshots" / "abc123"
    snapshot.mkdir(parents=True)
    blob = repo / "blobs" / "deadbeef"
    blob.parent.mkdir(parents=True)
    blob.write_bytes(b"fake ct2 weights")
    (snapshot / "model.bin").symlink_to(blob)
    assert whisper_cache_present("small", hub_dir=tmp_path) is True


def test_the_repository_table_is_faster_whispers_own():
    """The cache check, the app's download and doctor must look where faster-whisper loads from.
    A faster-whisper upgrade that moves a model, or adds one, fails here first."""
    from faster_whisper.utils import _MODELS

    assert whisper_local.FASTER_WHISPER_REPOS == _MODELS


def test_a_repository_id_is_its_own_repository(tmp_path):
    """faster-whisper also takes a repository id as the model name; its cache is that repo's."""
    repo = "Kavya-Labs/whisper-hinglish-ct2"
    assert whisper_local.whisper_repo(repo) == repo
    assert whisper_cache_present(repo, hub_dir=tmp_path) is False
    _made_up_snapshot(tmp_path, repo)
    assert whisper_cache_present(repo, hub_dir=tmp_path) is True


def _made_up_snapshot(hub: Path, repo: str) -> Path:
    """A made-up model in huggingface_hub's cache layout: refs/main names a snapshot holding the
    files faster-whisper asks for."""
    from huggingface_hub.file_download import repo_folder_name

    folder = hub / repo_folder_name(repo_id=repo, repo_type="model")
    commit = "0123456789abcdef0123456789abcdef01234567"
    snapshot = folder / "snapshots" / commit
    snapshot.mkdir(parents=True)
    for name in ("config.json", "preprocessor_config.json", "model.bin", "tokenizer.json",
                 "vocabulary.json"):
        (snapshot / name).write_text("{}")
    (folder / "refs").mkdir()
    (folder / "refs" / "main").write_text(commit)
    return snapshot


def _record_requests(monkeypatch) -> list:
    """Every HTTP request huggingface_hub makes is kept here, headers and all, and refused."""
    import httpx

    sent = []

    def refuse(self, request, *args, **kwargs):
        sent.append(request)
        raise httpx.ConnectError("no network in tests", request=request)

    monkeypatch.setattr(httpx.Client, "send", refuse)
    return sent


def _whisper_model_first_step(seen: dict):
    """faster_whisper.WhisperModel up to the weights load: it hands its arguments to
    faster_whisper.utils.download_model the way the real __init__ does (faster-whisper 1.2.1)."""
    from faster_whisper.utils import download_model

    def whisper_model(model_size_or_path, device="auto", compute_type="default",
                      local_files_only=False, download_root=None, revision=None,
                      use_auth_token=None, **kwargs):
        seen.update(local_files_only=local_files_only, use_auth_token=use_auth_token)
        seen["path"] = download_model(model_size_or_path, local_files_only=local_files_only,
                                      cache_dir=download_root, revision=revision,
                                      use_auth_token=use_auth_token)
        return "model"

    return whisper_model


@pytest.mark.parametrize("name", sorted(whisper_local.FASTER_WHISPER_REPOS))
def test_every_cached_model_loads_without_a_request(name, tmp_path, monkeypatch):
    """README and PRIVACY.md promise that a model on disk works offline. For every name
    faster-whisper accepts, with that model in the cache, the load asks for local files only,
    finds them and sends nothing. faster-whisper's lookup and huggingface_hub are the real ones;
    only the request layer and the weights load are stand-ins."""
    import faster_whisper
    import huggingface_hub.constants
    from faster_whisper.utils import _MODELS

    hub = tmp_path / "hub"
    snapshot = _made_up_snapshot(hub, _MODELS[name])
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(hub))
    sent = _record_requests(monkeypatch)
    loaded: dict = {}
    monkeypatch.setattr(faster_whisper, "WhisperModel", _whisper_model_first_step(loaded))

    assert whisper_local._default_model_factory(name, "int8", "cpu") == "model"
    assert [f"{r.method} {r.url}" for r in sent] == []
    assert loaded["local_files_only"] is True
    assert Path(loaded["path"]).resolve() == snapshot.resolve()


def test_a_model_in_a_moved_cache_loads_without_a_request(tmp_path, monkeypatch):
    """HF_HOME, HF_HUB_CACHE and the like move the cache faster-whisper downloads to and loads
    from. Sayso asks huggingface_hub for that folder, so a model there loads with no request, and
    one that is only in ~/.cache/huggingface/hub is not taken for a model faster-whisper has."""
    import faster_whisper
    import huggingface_hub.constants
    from faster_whisper.utils import _MODELS

    home, moved = tmp_path / "home", tmp_path / "other-disk" / "hub"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(moved))
    _made_up_snapshot(home / ".cache" / "huggingface" / "hub", _MODELS["small"])
    snapshot = _made_up_snapshot(moved, _MODELS["medium"])
    assert whisper_local.hub_cache_dir() == moved
    assert not whisper_local.whisper_cache_present("small")
    sent = _record_requests(monkeypatch)
    loaded: dict = {}
    monkeypatch.setattr(faster_whisper, "WhisperModel", _whisper_model_first_step(loaded))

    assert whisper_local._default_model_factory("medium", "int8", "cpu") == "model"
    assert sent == [] and loaded["local_files_only"] is True
    assert Path(loaded["path"]).resolve() == snapshot.resolve()


def test_the_model_folder_is_the_one_huggingface_hub_downloads_into(tmp_path, monkeypatch):
    """huggingface_hub follows links and takes `..` out of its cache folder before it downloads
    into it or loads from it, and Sayso does the same: so it measures the free space on the disk
    the model goes to, and finds a finished download where it landed."""
    import huggingface_hub.constants

    target = tmp_path / "other-disk" / "hub"        # a link to a folder not made yet
    (tmp_path / "link").symlink_to(target)
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(tmp_path / "link"))
    assert whisper_local.hub_cache_dir() == target
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE",
                        str(tmp_path / "missing" / ".." / "hub"))   # `..` behind no folder
    assert whisper_local.hub_cache_dir() == tmp_path / "hub"
    _made_up_snapshot(tmp_path / "hub", "Systran/faster-whisper-medium")
    assert whisper_local.whisper_cache_present("medium")


def test_a_model_folder_sayso_may_not_open_holds_no_copy_and_no_error(locked_folder,
                                                                       monkeypatch):
    """HF_HOME or HF_HUB_CACHE naming a folder Sayso may not open, in another person's home
    folder say, or that folder itself: the copy in it counts as missing, with no PermissionError
    (the app stopped on one as it started, and `sayso doctor` printed no report), and Sayso may
    not write there."""
    import huggingface_hub.constants

    hub = locked_folder / "hub"
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(hub))
    assert not whisper_local.whisper_cache_present("medium")
    assert not whisper_local.hub_cache_writable()
    locked_folder.chmod(0o700)
    hub.chmod(0)
    try:
        assert not whisper_local.whisper_cache_present("medium")
        assert not whisper_local.hub_cache_writable()
    finally:
        hub.chmod(0o700)
    assert whisper_local.whisper_cache_present("medium") and whisper_local.hub_cache_writable()


def test_a_model_folder_not_made_yet_is_writable_where_it_would_be_made(tmp_path):
    assert whisper_local.hub_cache_writable(tmp_path / "new" / "hub")


@pytest.mark.parametrize("variable, hub", [("HF_HUB_CACHE", "x"), ("HUGGINGFACE_HUB_CACHE", "x"),
                                           ("HF_HOME", "x/hub"),
                                           ("XDG_CACHE_HOME", "x/huggingface/hub")])
def test_sayso_looks_for_the_model_where_each_variable_puts_it(tmp_path, variable, hub):
    """The variables as huggingface_hub reads them when it is first imported, in a fresh process:
    the folder Sayso looks in is the one each of them names."""
    import os
    import subprocess

    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("HF_", "HUGGINGFACE_")) and k != "XDG_CACHE_HOME"}
    env.update(HOME=str(tmp_path / "home"), **{variable: str(tmp_path / "x")})
    _made_up_snapshot(tmp_path / hub, "Systran/faster-whisper-medium")
    out = subprocess.run([sys.executable, "-c", "import sayso\n"
                          "from sayso.stt import whisper_local as w\n"
                          "print(w.hub_cache_dir())\n"
                          "print(w.whisper_cache_present('medium'))"],
                         capture_output=True, text=True, env=env, timeout=60)
    assert out.returncode == 0, out.stderr
    assert out.stdout.split("\n")[:2] == [str(tmp_path / hub), "True"]


def test_a_first_run_download_sends_no_saved_token(tmp_path, monkeypatch):
    """The models are public: a Hugging Face token saved on this Mac must not go out with the
    download faster-whisper starts for a model that is not on disk yet."""
    import faster_whisper
    import huggingface_hub.constants
    from huggingface_hub.errors import LocalEntryNotFoundError

    monkeypatch.setenv("HF_TOKEN", "hf_madeUpTestToken0000")   # what `hf auth login` would give
    # As when the person has set HF_HUB_DISABLE_IMPLICIT_TOKEN=0: importing sayso sets it to 1,
    # and then no token would go out even without the argument this test is about.
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_DISABLE_IMPLICIT_TOKEN", False)
    hub = tmp_path / "hub"
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(hub))
    sent = _record_requests(monkeypatch)
    seen: dict = {}
    monkeypatch.setattr(faster_whisper, "WhisperModel", _whisper_model_first_step(seen))

    with pytest.raises(LocalEntryNotFoundError):   # nothing on disk and no network
        whisper_local._default_model_factory("large-v3-turbo", "int8", "cpu")

    asked = "/api/models/mobiuslabsgmbh/faster-whisper-large-v3-turbo/"
    assert any(asked in str(r.url) for r in sent)   # the download did start
    assert [str(r.url) for r in sent if "authorization" in r.headers] == []


def test_the_factory_arguments_are_real_whisper_model_parameters(monkeypatch):
    """WhisperModel hands an argument it does not name on to ctranslate2, which refuses it with a
    TypeError: then no model loads at all. faster-whisper 1.1, which had no use_auth_token, did
    exactly that, so pyproject.toml asks for 1.2 or later. Every argument the factory passes must
    be a named one."""
    import inspect
    import re

    from faster_whisper import WhisperModel

    params = inspect.signature(WhisperModel.__init__).parameters
    captured: dict = {}
    _fake_faster_whisper(monkeypatch, captured)
    monkeypatch.setattr(whisper_local, "whisper_cache_present", lambda size: True)
    whisper_local._default_model_factory("small", "int8", "cpu")
    captured.pop("model_size")
    assert set(captured) <= set(params)
    assert captured["use_auth_token"] is False
    pyproject = (Path(__file__).parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    floor = re.search(r'"faster-whisper>=(\d+)\.(\d+)', pyproject)
    assert floor and (int(floor[1]), int(floor[2])) >= (1, 2)


def _fake_faster_whisper(monkeypatch, captured):
    module = types.ModuleType("faster_whisper")

    def WhisperModel(model_size, **kw):  # noqa: N802 - mirrors the real class name
        captured.update(kw, model_size=model_size)
        return "model"

    module.WhisperModel = WhisperModel
    monkeypatch.setitem(sys.modules, "faster_whisper", module)


def test_factory_asks_for_local_files_only_when_the_model_is_cached(monkeypatch):
    """A cached model must never reach huggingface.co: download_model resolves the revision
    over the network unless local_files_only is set, which breaks the no-network constraint."""
    captured: dict = {}
    _fake_faster_whisper(monkeypatch, captured)
    monkeypatch.setattr(whisper_local, "whisper_cache_present", lambda size: True)
    assert whisper_local._default_model_factory("small", "int8", "cpu") == "model"
    assert captured["model_size"] == "small"
    assert captured["compute_type"] == "int8"
    assert captured["device"] == "cpu"
    assert captured["local_files_only"] is True
    assert captured["use_auth_token"] is False


def test_factory_allows_the_first_run_download_when_nothing_is_cached(monkeypatch):
    captured: dict = {}
    _fake_faster_whisper(monkeypatch, captured)
    monkeypatch.setattr(whisper_local, "whisper_cache_present", lambda size: False)
    whisper_local._default_model_factory("small", "int8", "cpu")
    assert captured["local_files_only"] is False
    assert captured["use_auth_token"] is False


def _fake_faster_whisper_failing_once(monkeypatch):
    module = types.ModuleType("faster_whisper")
    calls: list[dict] = []

    def WhisperModel(model_size, **kw):  # noqa: N802 - mirrors the real class name
        calls.append({**kw, "model_size": model_size})
        if len(calls) == 1:
            raise RuntimeError("stale or half-written cache")
        return "model-from-retry"

    module.WhisperModel = WhisperModel
    monkeypatch.setitem(sys.modules, "faster_whisper", module)
    return calls


def test_factory_retries_once_offline_to_online_when_the_cached_load_fails(monkeypatch):
    """A cache reported present but actually stale (interrupted first-run download) must
    self-heal on the next `run`, not fail startup forever."""
    calls = _fake_faster_whisper_failing_once(monkeypatch)
    monkeypatch.setattr(whisper_local, "whisper_cache_present", lambda size: True)

    result = whisper_local._default_model_factory("small", "int8", "cpu")

    assert result == "model-from-retry"
    assert len(calls) == 2
    assert calls[0]["local_files_only"] is True
    assert calls[1]["local_files_only"] is False
    assert calls[1]["use_auth_token"] is False


def test_factory_does_not_retry_when_the_first_attempt_was_already_online(monkeypatch):
    """A first-run download failure is real (no network, bad model id, etc.); retrying it
    with the same local_files_only=False would just hide the error, not fix anything."""
    calls = _fake_faster_whisper_failing_once(monkeypatch)
    monkeypatch.setattr(whisper_local, "whisper_cache_present", lambda size: False)

    with pytest.raises(RuntimeError):
        whisper_local._default_model_factory("small", "int8", "cpu")

    assert len(calls) == 1


class DrainSpyModel:
    """A model whose segment generator is lazy, like faster-whisper's: nothing runs (and a
    fault inside it does not surface) until the caller iterates. `drained` says it was."""

    def __init__(self, segs=(), exc=None):
        self.calls, self.drained, self.segs, self.exc = [], False, list(segs), exc

    def transcribe(self, audio, **kw):
        self.calls.append((audio, kw))

        def gen():
            self.drained = True
            if self.exc is not None:
                raise self.exc
            yield from self.segs
        return gen(), SimpleNamespace(language="hi")


def test_probe_runs_the_encoder_on_half_a_second_of_noise_with_vad_off():
    """VAD on silence (the old warm-up) strips every frame before the encoder ever runs, so
    "ready" never touched the GPU (I2). Low-level noise with VAD off actually exercises it."""
    fake = FakeModel(segs=[])
    make(fake).probe()
    assert len(fake.calls) == 1
    audio_passed, kw = fake.calls[0]
    assert len(audio_passed) == 8000 and audio_passed.any()
    assert audio_passed.dtype == np.float32
    assert kw["language"] == "hi"
    assert kw["vad_filter"] is False


def test_probe_caps_the_decode_to_a_few_tokens_with_one_temperature_and_greedy_search():
    """Uncapped, whisper hallucinates on noise to its token limit: 4.1-4.7 s on the server, all
    of it under the GPU lock. The probe only needs a decoder step or two."""
    fake = FakeModel(segs=[])
    make(fake).probe()          # configured beam_size is 5; the probe must not use it
    _, kw = fake.calls[0]
    assert kw["max_new_tokens"] == whisper_local.PROBE_MAX_NEW_TOKENS
    assert 1 <= kw["max_new_tokens"] <= 4
    assert kw["beam_size"] == 1
    assert kw["temperature"] == 0.0 and not isinstance(kw["temperature"], (list, tuple))
    assert kw["without_timestamps"] is True
    assert kw["condition_on_previous_text"] is False
    assert kw["vad_filter"] is False
    assert "initial_prompt" not in kw        # no prompt: nothing to echo, fewer tokens


def test_probe_kwargs_bind_against_the_real_faster_whisper_signature():
    """A renamed or unsupported kwarg must fail here, not break warm-up on the server."""
    import inspect

    from faster_whisper import WhisperModel
    fake = FakeModel(segs=[])
    make(fake).probe()
    audio, kw = fake.calls[0]
    inspect.signature(WhisperModel.transcribe).bind(None, audio, **kw)


def test_probe_consumes_the_lazy_segment_generator():
    """faster-whisper decodes only as the generator is iterated; an unconsumed one would make
    the probe a no-op that "passes" without touching the GPU."""
    fake = DrainSpyModel(segs=[seg("x"), seg("y")])
    make(fake).probe()
    assert fake.drained is True


def test_probe_with_no_output_is_not_an_error():
    fake = DrainSpyModel(segs=[])
    make(fake).probe()
    assert fake.drained is True


def test_probe_propagates_a_cuda_error_raised_while_iterating():
    """The fault is raised inside the generator, not by `transcribe()` itself: the watchdog
    and warm-up rely on classify_gpu_error seeing it."""
    from sayso.gpu_fatal import classify_gpu_error
    boom = RuntimeError("CUDA failed with error out of memory")
    with pytest.raises(RuntimeError) as ei:
        make(DrainSpyModel(exc=boom)).probe()
    assert ei.value is boom
    assert classify_gpu_error(ei.value)


def test_probe_propagates_an_error_raised_by_the_call_itself():
    class Dead:
        def transcribe(self, audio, **kw):
            raise ValueError("cannot decode")
    with pytest.raises(ValueError, match="cannot decode"):
        make(Dead()).probe()


def test_probe_does_not_go_through_the_request_path(monkeypatch):
    """No English retry, no repeat collapse, no chunking, no `transcribe` at all: the probe
    talks to the model directly."""
    def forbidden(*a, **k):
        raise AssertionError("the probe must not use the request path")
    monkeypatch.setattr(WhisperLocalTranscriber, "transcribe", forbidden)
    monkeypatch.setattr(WhisperLocalTranscriber, "_transcribe_whole", forbidden)
    monkeypatch.setattr(WhisperLocalTranscriber, "_transcribe_chunked", forbidden)
    monkeypatch.setattr(WhisperLocalTranscriber, "_english_retry", forbidden)
    monkeypatch.setattr(whisper_local, "collapse_repeat", forbidden)
    monkeypatch.setattr(whisper_local, "get_chunks", forbidden)
    fake = DrainSpyModel(segs=[seg("हाँ हाँ हाँ हाँ")])
    make(fake).probe()
    assert fake.drained is True and len(fake.calls) == 1


def test_probe_loads_the_model_lazily_once():
    loads = []
    t = WhisperLocalTranscriber("small", "int8", PROMPT, 5,
                                model_factory=lambda s, c, d: loads.append(1) or FakeModel(segs=[]))
    assert loads == []
    t.probe()
    t.probe()
    assert loads == [1]


def test_warmup_calls_probe_and_returns_elapsed_seconds():
    fake = DrainSpyModel(segs=[])
    took = make(fake).warmup()
    assert len(fake.calls) == 1 and fake.drained is True
    assert fake.calls[0][1]["max_new_tokens"] == whisper_local.PROBE_MAX_NEW_TOKENS
    assert fake.calls[0][1]["vad_filter"] is False
    assert isinstance(took, float) and took >= 0.0


def test_device_reaches_the_factory():
    seen = []
    t = WhisperLocalTranscriber("small", "int8", "p", 5,
                                model_factory=lambda s, c, d: seen.append((s, c, d)) or FakeModel(),
                                device="cuda")
    t.warmup()
    assert seen == [("small", "int8", "cuda")]


def test_default_device_is_cpu():
    seen = []
    t = WhisperLocalTranscriber("small", "int8", "p", 5,
                                model_factory=lambda s, c, d: seen.append(d) or FakeModel())
    t.warmup()
    assert seen == ["cpu"]


def test_per_call_prompt_overrides_the_configured_one(tone_audio):
    audio, sr = tone_audio
    fake = FakeModel()
    t = WhisperLocalTranscriber("small", "int8", "configured prompt", 5,
                                model_factory=lambda s, c, d: fake)
    t.transcribe(audio, sr, "hi", initial_prompt="per call prompt")
    assert fake.calls[-1][1]["initial_prompt"] == "per call prompt"
    t.transcribe(audio, sr, "hi")
    assert fake.calls[-1][1]["initial_prompt"] == "configured prompt"


def test_echo_guard_uses_the_per_call_prompt(tone_audio):
    audio, sr = tone_audio
    fake = FakeModel(segs=[seg("per call prompt")])
    t = WhisperLocalTranscriber("small", "int8", "configured prompt", 5,
                                model_factory=lambda s, c, d: fake)
    out = t.transcribe(audio, sr, "hi", initial_prompt="per call prompt")
    assert out.text == "" and t.last_reason == "prompt_echo"


# ---- chunked path (long dictations): see stt/chunking.py -------------------------------------
# A known failure shape: a single forced-
# language call on a long clip occasionally hallucinates a run of nonsense Devanagari over an
# English stretch. None of the audio below is speech; it is zeros,
# used only to reach the length threshold that switches WhisperLocalTranscriber onto the
# chunked path, and `whisper_local.get_chunks` is monkeypatched to hand back fixed boundaries
# instead of running the real VAD (that is chunking.py's job, tested in test_chunking.py).


class SequencedFakeModel:
    """Like FakeModel, but yields the next entry in `responses` on every call instead of the
    same one every time, so a chunked transcribe's separate calls can be told apart.

    Each response is `(segs, language)`. `detect_language` (called once per chunk, ahead of
    `transcribe`, by `_detect_hi_or_en`) answers with that same `language` as the clear winner
    between "hi" and "en", so the two-step detect-then-transcribe flow lands on exactly the
    language a test asked for without needing to fake real acoustic detection."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        self.detect_calls = []

    def detect_language(self, audio):
        self.detect_calls.append(audio)
        _, language = self.responses[len(self.detect_calls) - 1]
        other = "en" if language == "hi" else "hi"
        return language, 1.0, [(language, 1.0), (other, 0.0)]

    def transcribe(self, audio, **kw):
        self.calls.append((audio, kw))
        segs, language = self.responses[len(self.calls) - 1]
        info = SimpleNamespace(language=language, duration=len(audio) / 16000)
        return iter(segs), info


def long_audio(samples: int = LONG_SAMPLES) -> np.ndarray:
    return np.zeros(samples, dtype=np.float32)


def test_long_clip_takes_the_chunked_path_with_one_call_per_chunk(monkeypatch):
    audio = long_audio()
    chunks = [Chunk(0, 10 * 16000), Chunk(10 * 16000, len(audio))]
    monkeypatch.setattr(whisper_local, "get_chunks", lambda a, sr: chunks)
    fake = SequencedFakeModel([
        ([seg("first half")], "en"),
        ([seg("दूसरा हिस्सा")], "hi"),
    ])
    t = make(fake)
    out = t.transcribe(audio, 16000, "hi")
    assert len(fake.calls) == 2
    assert out.text == "first half दूसरा हिस्सा"


def test_chunked_calls_pass_the_detected_language_explicitly_not_none(monkeypatch):
    """Constrained to whichever of hi/en the chunk actually is (_detect_hi_or_en), not an
    unconstrained language=None: an unconstrained pick can land on a close relative of Hindi
    (Urdu, Perso-Arabic script) instead, which is a worse failure than the one chunking fixes."""
    audio = long_audio()
    monkeypatch.setattr(whisper_local, "get_chunks", lambda a, sr: [Chunk(0, len(a))])
    fake = SequencedFakeModel([([seg("hello")], "en")])
    make(fake).transcribe(audio, 16000, "hi")
    assert fake.calls[0][1]["language"] == "en"
    assert fake.detect_calls  # detection actually ran ahead of the transcribe call


def test_chunked_calls_disable_vad_filter_and_conditioning(monkeypatch):
    """Each piece was already sliced to speech by get_chunks; running whisper's own VAD again
    on it, or conditioning one chunk's decode on another's text, would undo the isolation
    chunking exists for."""
    audio = long_audio()
    monkeypatch.setattr(whisper_local, "get_chunks", lambda a, sr: [Chunk(0, len(a))])
    fake = SequencedFakeModel([([seg("hello")], "en")])
    make(fake).transcribe(audio, 16000, "hi")
    kw = fake.calls[0][1]
    assert kw["vad_filter"] is False
    assert kw["condition_on_previous_text"] is False


def test_chunked_calls_use_the_tighter_hallucination_thresholds(monkeypatch):
    from sayso.stt.chunking import CHUNK_COMPRESSION_RATIO_THRESHOLD, CHUNK_NO_SPEECH_THRESHOLD

    audio = long_audio()
    monkeypatch.setattr(whisper_local, "get_chunks", lambda a, sr: [Chunk(0, len(a))])
    fake = SequencedFakeModel([([seg("hello")], "en")])
    make(fake).transcribe(audio, 16000, "hi")
    kw = fake.calls[0][1]
    assert kw["compression_ratio_threshold"] == CHUNK_COMPRESSION_RATIO_THRESHOLD
    assert kw["no_speech_threshold"] == CHUNK_NO_SPEECH_THRESHOLD


def test_chunked_path_reports_the_majority_detected_language(monkeypatch):
    audio = long_audio()
    chunks = [Chunk(0, 5 * 16000), Chunk(5 * 16000, 10 * 16000), Chunk(10 * 16000, len(audio))]
    monkeypatch.setattr(whisper_local, "get_chunks", lambda a, sr: chunks)
    fake = SequencedFakeModel([
        ([seg("one")], "en"),
        ([seg("two")], "hi"),
        ([seg("three")], "hi"),
    ])
    out = make(fake).transcribe(audio, 16000, "hi")
    assert out.language == "hi"


def test_chunk_with_no_speech_output_does_not_count_toward_the_language_vote(monkeypatch):
    """A chunk that produced nothing (e.g. VAD padding around a real span) must not let its
    detected language outvote the chunks that actually said something."""
    audio = long_audio()
    chunks = [Chunk(0, 5 * 16000), Chunk(5 * 16000, 10 * 16000)]
    monkeypatch.setattr(whisper_local, "get_chunks", lambda a, sr: chunks)
    fake = SequencedFakeModel([
        ([], "fr"),  # empty output; its language must be ignored
        ([seg("hello")], "en"),
    ])
    out = make(fake).transcribe(audio, 16000, "hi")
    assert out.language == "en"


def test_just_under_the_chunk_threshold_stays_on_the_whole_clip_path(monkeypatch):
    called = []
    monkeypatch.setattr(whisper_local, "get_chunks", lambda a, sr: called.append(1) or [])
    audio = np.zeros(int(CHUNK_THRESHOLD_S * 16000) - 1, dtype=np.float32)
    fake = FakeModel()
    make(fake).transcribe(audio, 16000, "hi")
    assert called == []
    assert len(fake.calls) == 1


def test_cpu_device_never_takes_the_chunked_path_even_for_a_long_hindi_clip(monkeypatch):
    """Chunking regresses ordinary clean clips badly on CPU even though it helps the garbled
    ones, so it is gated to device="cuda" only. The CPU fallback (device="cpu" by default)
    must never chunk."""
    called = []
    monkeypatch.setattr(whisper_local, "get_chunks", lambda a, sr: called.append(1) or [])
    fake = FakeModel()
    t = make(fake, device="cpu")
    t.transcribe(long_audio(), 16000, "hi")
    assert called == []
    assert len(fake.calls) == 1


def test_forced_english_stays_on_the_whole_clip_path_even_when_long(monkeypatch):
    called = []
    monkeypatch.setattr(whisper_local, "get_chunks", lambda a, sr: called.append(1) or [])
    fake = FakeModel(segs=[seg("hello there")])
    out = make(fake).transcribe(long_audio(), 16000, "en")
    assert called == []
    assert len(fake.calls) == 1
    assert fake.calls[0][1]["language"] == "en"
    assert out.text == "hello there"


def test_warmup_probe_never_takes_the_chunked_path(monkeypatch):
    """vad_filter=False (the probe's own call) must always mean the simple path, however
    long a caller's audio happens to be."""
    called = []
    monkeypatch.setattr(whisper_local, "get_chunks", lambda a, sr: called.append(1) or [])
    fake = FakeModel(segs=[])
    make(fake).transcribe(long_audio(), 16000, "hi", vad_filter=False)
    assert called == []


def test_a_long_clip_the_vad_finds_no_speech_in_falls_back_to_the_whole_clip_call(monkeypatch):
    """get_chunks answering [] (the VAD found nothing usable) must not be treated as "zero
    chunks of real content": it falls back to one whole-clip call with VAD filtering back on
    and the caller's own configured language, not an unconstrained per-chunk auto-detect on
    what the VAD itself could not find speech in."""
    monkeypatch.setattr(whisper_local, "get_chunks", lambda a, sr: [])
    fake = FakeModel(segs=[seg("hello")])
    out = make(fake).transcribe(long_audio(), 16000, "hi")
    assert len(fake.calls) == 1
    kw = fake.calls[0][1]
    assert kw["language"] == "hi"  # the configured language, not None
    assert kw["vad_filter"] is True
    assert out.text == "hello"


def test_a_long_auto_clip_the_vad_finds_no_speech_in_falls_back_with_auto(monkeypatch):
    monkeypatch.setattr(whisper_local, "get_chunks", lambda a, sr: [])
    fake = FakeModel(segs=[seg("hello")])
    make(fake).transcribe(long_audio(), 16000, "auto")
    assert fake.calls[0][1]["language"] is None  # "auto" already means None on the whole path


# ---- per-chunk prompt echo (a chunk that only echoes the prompt must not blank the rest) -----


def test_one_echoed_chunk_is_dropped_but_the_rest_of_the_transcript_survives(monkeypatch):
    chunks = [Chunk(0, 5 * 16000), Chunk(5 * 16000, 10 * 16000)]
    monkeypatch.setattr(whisper_local, "get_chunks", lambda a, sr: chunks)
    fake = SequencedFakeModel([
        ([seg(" " + PROMPT + " ")], "hi"),   # this chunk is a pure prompt echo
        ([seg("real speech continues")], "en"),
    ])
    tr = make(fake)
    out = tr.transcribe(long_audio(), 16000, "hi")
    assert out.text == "real speech continues"
    assert tr.last_reason == ""  # not every chunk echoed, so this is not an echo result


def test_last_reason_is_prompt_echo_only_when_every_chunk_that_said_anything_echoed(monkeypatch):
    chunks = [Chunk(0, 5 * 16000), Chunk(5 * 16000, 10 * 16000)]
    monkeypatch.setattr(whisper_local, "get_chunks", lambda a, sr: chunks)
    fake = SequencedFakeModel([
        ([seg(" " + PROMPT + " ")], "hi"),
        ([seg(" " + PROMPT + " और कुछ")], "hi"),  # also an echo (prompt plus a little more)
    ])
    tr = make(fake)
    out = tr.transcribe(long_audio(), 16000, "hi")
    assert out.text == ""
    assert tr.last_reason == "prompt_echo"


def test_a_chunk_with_no_output_at_all_does_not_count_as_an_echo(monkeypatch):
    """Real silence (a chunk that said nothing) is a different outcome from a chunk that said
    the prompt back: only the latter should ever produce last_reason == "prompt_echo"."""
    chunks = [Chunk(0, 5 * 16000), Chunk(5 * 16000, 10 * 16000)]
    monkeypatch.setattr(whisper_local, "get_chunks", lambda a, sr: chunks)
    fake = SequencedFakeModel([
        ([], "hi"),  # nothing at all, not an echo
        ([seg("real speech")], "en"),
    ])
    tr = make(fake)
    out = tr.transcribe(long_audio(), 16000, "hi")
    assert out.text == "real speech"
    assert tr.last_reason == ""


# ---- _detect_hi_or_en: constrained argmax over hi/en only -------------------------------------


class DetectingFakeModel:
    def __init__(self, all_probs, exc=None):
        self.all_probs = all_probs
        self.exc = exc

    def detect_language(self, audio):
        if self.exc is not None:
            raise self.exc
        top = max(self.all_probs, key=lambda kv: kv[1])[0]
        return top, dict(self.all_probs)[top], self.all_probs


def test_detect_hi_or_en_picks_hindi_when_it_leads(tone_audio):
    audio, _ = tone_audio
    t = make(DetectingFakeModel([("hi", 0.6), ("en", 0.3), ("ur", 0.1)]))
    assert t._detect_hi_or_en(audio) == "hi"


def test_detect_hi_or_en_picks_english_when_it_leads(tone_audio):
    audio, _ = tone_audio
    t = make(DetectingFakeModel([("hi", 0.1), ("en", 0.8), ("fr", 0.1)]))
    assert t._detect_hi_or_en(audio) == "en"


def test_detect_hi_or_en_ignores_a_third_language_that_outscores_both(tone_audio):
    """The real failure this exists for: an unconstrained pick lands on Urdu (a close relative
    of Hindi, Perso-Arabic script) even though it outscores both hi and en. Constrained to the
    two real candidates, hi still wins here even though ur has the top raw probability."""
    audio, _ = tone_audio
    t = make(DetectingFakeModel([("ur", 0.7), ("hi", 0.2), ("en", 0.1)]))
    assert t._detect_hi_or_en(audio) == "hi"


def test_detect_hi_or_en_falls_back_to_hi_when_detection_raises(tone_audio):
    audio, _ = tone_audio
    t = make(DetectingFakeModel([], exc=RuntimeError("onnxruntime blew up")))
    assert t._detect_hi_or_en(audio) == "hi"


def test_detect_hi_or_en_logs_the_first_failure_only(tone_audio, capsys):
    audio, _ = tone_audio
    t = make(DetectingFakeModel([], exc=RuntimeError("onnxruntime blew up")))
    t._detect_hi_or_en(audio)
    err = capsys.readouterr().err
    assert "detect_language failed" in err
    assert "RuntimeError" in err
    t._detect_hi_or_en(audio)
    t._detect_hi_or_en(audio)
    assert capsys.readouterr().err == ""  # nothing printed on the second or third failure


def test_detect_hi_or_en_is_used_for_every_chunk_language(monkeypatch):
    """End to end: a chunk whose only signal is an Urdu-leaning detection still gets
    transcribed as Hindi, not Urdu and not an unconstrained auto-detect."""
    chunks = [Chunk(0, 10 * 16000)]
    monkeypatch.setattr(whisper_local, "get_chunks", lambda a, sr: chunks)

    class Model:
        def detect_language(self, audio):
            return "ur", 0.7, [("ur", 0.7), ("hi", 0.2), ("en", 0.1)]

        def transcribe(self, audio, **kw):
            self.last_kw = kw
            info = SimpleNamespace(language=kw["language"], duration=len(audio) / 16000)
            return iter([seg("hello")]), info

    model = Model()
    t = WhisperLocalTranscriber("small", "int8", PROMPT, 5, model_factory=lambda s, c, d: model,
                               device="cuda")
    t.transcribe(long_audio(), 16000, "hi")
    assert model.last_kw["language"] == "hi"


# ---- chunk_language == "configured": opt out of per-chunk detection ---------------------------


def test_configured_chunk_language_uses_the_callers_language_not_detection(monkeypatch):
    chunks = [Chunk(0, 5 * 16000), Chunk(5 * 16000, 10 * 16000)]
    monkeypatch.setattr(whisper_local, "get_chunks", lambda a, sr: chunks)
    fake = SequencedFakeModel([([seg("one")], "hi"), ([seg("two")], "hi")])
    t = WhisperLocalTranscriber("small", "int8", PROMPT, 5, device="cuda",
                               model_factory=lambda s, c, d: fake, chunk_language="configured")
    t.transcribe(long_audio(), 16000, "hi")
    assert fake.calls[0][1]["language"] == "hi"
    assert fake.calls[1][1]["language"] == "hi"
    assert fake.detect_calls == []  # detection never runs in "configured" mode


def test_configured_chunk_language_passes_none_when_the_caller_asked_for_auto(monkeypatch):
    chunks = [Chunk(0, len(long_audio()))]
    monkeypatch.setattr(whisper_local, "get_chunks", lambda a, sr: chunks)
    fake = SequencedFakeModel([([seg("hello")], "en")])
    t = WhisperLocalTranscriber("small", "int8", PROMPT, 5, device="cuda",
                               model_factory=lambda s, c, d: fake, chunk_language="configured")
    t.transcribe(long_audio(), 16000, "auto")
    assert fake.calls[0][1]["language"] is None


def test_a_piece_of_a_long_dictation_gets_no_hint_rather_than_an_empty_one(monkeypatch):
    """An empty text would reach the model as a word of its own."""
    chunks = [Chunk(0, 5 * 16000), Chunk(5 * 16000, 10 * 16000)]
    monkeypatch.setattr(whisper_local, "get_chunks", lambda a, sr: chunks)
    fake = SequencedFakeModel([([seg("one")], "hi"), ([seg("two")], "hi")])
    t = WhisperLocalTranscriber("small", "int8", "", 5, device="cuda",
                               model_factory=lambda s, c, d: fake)
    t.transcribe(long_audio(), 16000, "hi")
    assert [call[1]["initial_prompt"] for call in fake.calls] == [None, None]


def test_default_chunk_language_is_auto():
    t = WhisperLocalTranscriber("small", "int8", PROMPT, 5, model_factory=lambda s, c, d: FakeModel())
    assert t.chunk_language == "auto"


def test_unknown_chunk_language_raises_at_construction():
    with pytest.raises(ValueError, match="chunk_language"):
        WhisperLocalTranscriber("small", "int8", PROMPT, 5,
                                model_factory=lambda s, c, d: FakeModel(),
                                chunk_language="sometimes")


def test_factory_does_not_retry_online_after_a_fatal_gpu_error(monkeypatch):
    """A cached load that dies on a CUDA OOM is not a stale cache. Retrying over the
    network would just load into the same full GPU a second time."""
    module = types.ModuleType("faster_whisper")
    calls: list[dict] = []

    def WhisperModel(model_size, **kw):  # noqa: N802 - mirrors the real class name
        calls.append(kw)
        raise RuntimeError("CUDA failed with error out of memory")

    module.WhisperModel = WhisperModel
    monkeypatch.setitem(sys.modules, "faster_whisper", module)
    monkeypatch.setattr(whisper_local, "whisper_cache_present", lambda size: True)
    with pytest.raises(RuntimeError, match="out of memory"):
        whisper_local._default_model_factory("large-v3", "float16", "cuda")
    assert len(calls) == 1


def test_lazy_model_load_is_serialised_so_two_threads_load_one_model():
    """`_get_model` sets `_model` without a lock, so two first callers could each
    load a model onto the GPU."""
    import threading
    import time as time_module

    loads = []

    def factory(size, compute_type, device):
        loads.append(1)
        time_module.sleep(0.05)       # wide enough for a second thread to arrive mid-load
        return object()

    tr = WhisperLocalTranscriber("small", "int8", "p", 1, model_factory=factory)
    got = []
    threads = [threading.Thread(target=lambda: got.append(tr._get_model())) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5)
    assert len(loads) == 1 and len(got) == 6 and len({id(m) for m in got}) == 1


def test_stock_phrase_on_a_near_silent_clip_is_empty_with_a_reason():
    audio = np.zeros(19 * 16000, dtype=np.float32)
    audio[:960] = 0.5  # a 60 ms click, then nothing: a stand-in, see the founding-shape tests
    tr = make(FakeModel(segs=[seg(" Thanks for watching!", avg_logprob=-0.3, no_speech_prob=0.2)]))
    t = tr.transcribe(audio, 16000, "hi")
    assert t.text == "" and tr.last_reason == "silence_phrase"


def test_clearly_said_thank_you_still_comes_through(tone_audio):
    audio, sr = tone_audio  # a full second of loud signal
    tr = make(FakeModel(segs=[seg(" Thank you.", avg_logprob=-0.2, no_speech_prob=0.05)]))
    t = tr.transcribe(audio, sr, "en")
    assert t.text == "Thank you." and tr.last_reason == ""


def test_trailing_outro_over_silence_is_dropped_from_real_speech():
    audio = np.zeros(5 * 16000, dtype=np.float32)
    audio[: 2 * 16000] = 0.3  # two seconds of signal, then silence
    tr = make(FakeModel(segs=[
        seg(" Pack the boxes for Friday.", start=0.0, end=2.0, avg_logprob=-0.2, no_speech_prob=0.1),
        seg(" Thank you.", start=2.5, end=4.5, avg_logprob=-0.3, no_speech_prob=0.2),
    ]))
    t = tr.transcribe(audio, 16000, "en")
    assert t.text == "Pack the boxes for Friday." and t.edge_phrases_dropped == 1 and tr.last_reason == ""


def test_third_script_words_are_dropped(tone_audio):
    audio, sr = tone_audio
    tr = make(FakeModel(segs=[seg(" date of joining, salary, какой", avg_logprob=-0.3, no_speech_prob=0.1)]))
    t = tr.transcribe(audio, sr, "en")
    assert t.text == "date of joining, salary" and t.foreign_dropped == 1


def test_a_clip_that_is_all_third_script_is_empty_with_a_reason(tone_audio):
    audio, sr = tone_audio
    tr = make(FakeModel(segs=[seg(" привет мир", avg_logprob=-0.3, no_speech_prob=0.1)]))
    t = tr.transcribe(audio, sr, "auto")
    assert t.text == "" and tr.last_reason == "foreign_script"


# ---- whole-clip stock-phrase guard needs the model's doubt (faster-whisper, issue 15) ----------

def _quiet_voiced(seconds, voiced_frames):
    """A quiet clip with `voiced_frames` 30 ms frames of loud tone starting at about 0.5 s."""
    out = np.random.default_rng(1).normal(0, 0.001, int(seconds * 16000)).astype(np.float32)
    frame = int(0.03 * 16000)
    start = 17 * frame
    out[start:start + voiced_frames * frame] = 0.3
    return out


def _stock(text, logprob, no_speech, seconds=1.5):
    return seg(text, start=0.0, end=seconds, avg_logprob=logprob, no_speech_prob=no_speech)


def _run(segs, audio, language="en"):
    tr = make(FakeModel(segs=segs, language=language))
    return tr.transcribe(audio, 16000, language), tr


def test_confident_stock_phrase_over_short_quiet_speech_is_kept():
    """The gold clip: 1.5 s, 0.12 s voiced, logprob about -0.63, no_speech_prob near zero."""
    t, tr = _run([_stock(" Thank you.", -0.63, 3.8e-9)], _quiet_voiced(1.5, 4))
    assert t.text == "Thank you." and tr.last_reason == ""


def test_the_same_clip_is_blanked_when_no_speech_prob_is_high():
    t, tr = _run([_stock(" Thank you.", -0.63, 0.9)], _quiet_voiced(1.5, 4))
    assert t.text == "" and tr.last_reason == "silence_phrase"


def test_the_same_clip_is_blanked_when_the_logprob_is_low():
    t, tr = _run([_stock(" Thank you.", -1.5, 1e-6)], _quiet_voiced(1.5, 4))
    assert t.text == "" and tr.last_reason == "silence_phrase"


def test_no_speech_prob_limit_is_inclusive_and_logprob_limit_exclusive():
    audio = _quiet_voiced(1.5, 4)
    assert _run([_stock(" Thank you.", -0.63, 0.6)], audio)[0].text == ""
    assert _run([_stock(" Thank you.", -0.63, 0.5999)], audio)[0].text == "Thank you."
    assert _run([_stock(" Thank you.", -1.1, 0.0)], audio)[0].text == "Thank you."
    assert _run([_stock(" Thank you.", -1.1001, 0.0)], audio)[0].text == ""


@pytest.mark.parametrize("logprob", [-0.1, -0.63, -1.5])
def test_true_silence_is_blanked_at_any_logprob(logprob):
    t, tr = _run([_stock(" Thank you.", logprob, 1e-9)], _quiet_voiced(1.5, 0))
    assert t.text == "" and tr.last_reason == "silence_phrase"


def _clicks(seconds, at_samples, width):
    out = np.random.default_rng(1).normal(0, 0.001, int(seconds * 16000)).astype(np.float32)
    for a in at_samples:
        out[a:a + width] = 0.5
    return out


@pytest.mark.parametrize("logprob", [-0.1, -0.3, -0.63, -1.5])
@pytest.mark.parametrize("name, audio", [
    ("click aligned in one frame", _clicks(1.5, [480], 480)),
    ("10 ms click straddling a frame boundary", _clicks(1.5, [470], 160)),
    ("20 sample click straddling a boundary", _clicks(1.5, [470], 20)),
    ("two frames lit by one click", _clicks(1.5, [480], 960)),
    ("two separate one-frame clicks", _clicks(1.5, [480, 4800], 480)),
])
def test_a_click_is_not_voice_whatever_the_logprob(name, audio, logprob):
    t, tr = _run([_stock(" Thank you.", logprob, 0.2)], audio)
    assert t.text == "" and tr.last_reason == "silence_phrase", name


def test_a_long_silence_then_a_click_then_a_confident_outro_is_blanked():
    audio = _clicks(19.0, [470], 160)
    t, tr = _run([seg(" Thanks for watching!", start=0.0, end=19.0,
                      avg_logprob=-0.3, no_speech_prob=0.2)], audio, "hi")
    assert t.text == "" and tr.last_reason == "silence_phrase"


@pytest.mark.parametrize("start", [0, 240, 470, 480])
def test_a_continuous_120_ms_burst_is_kept_at_any_alignment(start):
    audio = _clicks(1.5, [8000 + start], 1920)          # 0.12 s, aligned or not
    assert _run([_stock(" Thank you.", -0.63, 1e-9)], audio)[0].text == "Thank you."


def test_three_voiced_frames_in_a_row_keep_a_confident_phrase_and_two_do_not():
    assert _run([_stock(" Thank you.", -0.63, 1e-9)], _quiet_voiced(1.5, 3))[0].text == "Thank you."
    assert _run([_stock(" Thank you.", -0.63, 1e-9)], _quiet_voiced(1.5, 2))[0].text == ""


def test_a_missing_logprob_still_blanks():
    t, tr = _run([_stock(" Thank you.", None, 1e-9)], _quiet_voiced(1.5, 4))
    assert t.text == "" and tr.last_reason == "silence_phrase"


def test_a_hindi_stock_phrase_follows_the_same_rule():
    import unicodedata
    word = unicodedata.normalize("NFC", " शुक्रिया।")
    audio = _quiet_voiced(1.5, 4)
    assert _run([_stock(word, -0.63, 1e-9)], audio, "hi")[0].text == "शुक्रिया।"
    assert _run([_stock(word, -0.63, 0.9)], audio, "hi")[0].text == ""
    assert _run([_stock(word, -1.5, 1e-9)], audio, "hi")[0].text == ""
    assert _run([_stock(word, -0.63, 1e-9)], _quiet_voiced(1.5, 1), "hi")[0].text == ""


def test_a_stock_phrase_over_loud_speech_is_kept_even_when_unsure():
    loud = _quiet_voiced(3.0, 60)                      # 1.8 s voiced: not mostly silent
    assert _run([_stock(" Thank you.", -1.5, 0.1, 3.0)], loud)[0].text == "Thank you."


def test_a_high_no_speech_prob_blanks_a_stock_phrase_over_a_loud_clip():
    """Pins the no_speech branch of guards.model_doubts: loud audio, confident logprob,
    no_speech 0.9."""
    loud = _quiet_voiced(3.0, 60)
    t, tr = _run([_stock(" Thank you.", -0.3, 0.9, 3.0)], loud)
    assert t.text == "" and tr.last_reason == "silence_phrase"


def _pattern_clip(seconds, runs, gap):
    """Quiet clip with voiced 30 ms frames in runs of the given lengths, `gap` frames apart."""
    out = np.random.default_rng(1).normal(0, 0.001, int(seconds * 16000)).astype(np.float32)
    frame = int(0.03 * 16000)
    f = 17
    for r in runs:
        out[f * frame:(f + r) * frame] = 0.3
        f += r + gap
    return out


@pytest.mark.parametrize("gap", [1, 2])
def test_a_gold_shaped_clip_with_runs_1_2_1_is_kept(gap):
    audio = _pattern_clip(1.5, [1, 2, 1], gap)
    t, tr = _run([_stock(" Thank you.", -0.63, 1e-9)], audio)
    assert t.text == "Thank you." and tr.last_reason == ""


def test_runs_1_2_1_are_not_voice_when_the_gaps_are_wide():
    audio = _pattern_clip(1.5, [1, 2, 1], 5)
    t, tr = _run([_stock(" Thank you.", -0.63, 1e-9)], audio)
    assert t.text == "" and tr.last_reason == "silence_phrase"


def test_the_gold_shape_is_still_blanked_when_the_model_doubts():
    audio = _pattern_clip(1.5, [1, 2, 1], 1)
    assert _run([_stock(" Thank you.", -1.5, 1e-9)], audio)[0].text == ""
    assert _run([_stock(" Thank you.", -0.63, 0.9)], audio)[0].text == ""


def test_two_clicks_within_150_ms_that_light_three_frames_count_as_voice():
    audio = _clicks(1.5, [480, 480 + 3 * 480], 480)    # one-frame clicks, frames 1 and 4: 2 only
    assert _run([_stock(" Thank you.", -0.63, 0.2)], audio)[0].text == ""
    audio = _clicks(1.5, [470, 470 + 4 * 480], 160)    # 2-frame straddle plus a click 4 frames on
    assert _run([_stock(" Thank you.", -0.63, 0.2)], audio)[0].text == "Thank you."


def _gold_quiet_clip():
    """A 1.5 s clip shaped like the quiet gold clip: four frames over 0.01, neighbours just under,
    the rest near 0.003. Frames are constant-valued so each frame's rms is exactly the value."""
    frame = 480
    rng = np.random.default_rng(3)
    out = rng.normal(0, 0.003, 50 * frame).astype(np.float32)
    levels = {0: 0.020, 8: 0.081, 9: 0.017, 29: 0.011,
              1: 0.0098, 7: 0.0082, 10: 0.0086, 28: 0.0100, 30: 0.0093, 31: 0.0085}
    for f, v in levels.items():
        out[f * frame:(f + 1) * frame] = v
    return out


def test_the_quiet_gold_shaped_clip_is_kept_when_confident():
    audio = _gold_quiet_clip()
    t, tr = _run([_stock(" Thank you.", -0.63, 3.8e-9)], audio)
    assert t.text == "Thank you." and tr.last_reason == ""


def test_the_quiet_gold_shaped_clip_is_blanked_when_the_model_doubts():
    audio = _gold_quiet_clip()
    assert _run([_stock(" Thank you.", -1.5, 3.8e-9)], audio)[0].text == ""
    assert _run([_stock(" Thank you.", -0.63, 0.9)], audio)[0].text == ""


@pytest.mark.parametrize("sigma", [0.002, 0.004])
@pytest.mark.parametrize("logprob", [-0.1, -0.63])
def test_steady_noise_under_the_voice_level_is_blanked_without_doubt(sigma, logprob):
    audio = np.random.default_rng(5).normal(0, sigma, 24000).astype(np.float32)
    t, tr = _run([_stock(" Thank you.", logprob, 1e-9)], audio)
    assert t.text == "" and tr.last_reason == "silence_phrase"


def test_steady_noise_just_over_the_voice_level_is_blanked_even_when_confident():
    """Noise at 0.006 counts as voice, but none of it reaches 0.01, so the clip is 0% voiced and
    not a short utterance. Before the rescue needed one, a confident phrase here was kept."""
    audio = np.random.default_rng(5).normal(0, 0.006, 24000).astype(np.float32)
    assert _run([_stock(" Thank you.", -0.63, 1e-9)], audio)[0].text == ""
    assert _run([_stock(" Thank you.", -1.5, 1e-9)], audio)[0].text == ""


# ---- the two founding hallucinations, on their real shapes (issue 21) ------------------------

def _outro_incident():
    """The subtitle-outro shape: 19.0 s with 0.18 s voiced in six adjacent frames (0.9%). It counts
    as voice under guards.has_voice, so voice and confidence alone kept it."""
    return _quiet_voiced(19.0, 6)


def _quarter_second_in_ten():
    """The "didn't catch that" shape: 10.3 s with 0.24 s of voice (2.3%), also voice."""
    audio = np.zeros(int(10.3 * 16000), dtype=np.float32)
    t = np.arange(int(0.24 * 16000), dtype=np.float32) / 16000
    audio[16000:16000 + len(t)] = 0.3 * np.sin(2 * np.pi * 220 * t)
    return audio


@pytest.mark.parametrize("language", ["en", "hi"])
def test_the_subtitle_outro_shape_is_blanked(language):
    t, tr = _run([seg(" Thank you for watching.", start=0.0, end=19.0, avg_logprob=-0.3,
                      no_speech_prob=0.2)], _outro_incident(), language)
    assert t.text == "" and tr.last_reason == "silence_phrase"


def test_the_didnt_catch_that_shape_is_blanked():
    t, tr = _run([seg(" Sorry, I didn't catch that.", start=0.0, end=10.3, avg_logprob=-0.4,
                      no_speech_prob=0.1)], _quarter_second_in_ten())
    assert t.text == "" and tr.last_reason == "silence_phrase"


@pytest.mark.parametrize("text", [" Thank you.", " Bye."])
def test_a_dictated_phrase_on_a_founding_shape_is_blanked(text):
    for audio in (_outro_incident(), _quarter_second_in_ten()):
        t, tr = _run([seg(text, start=0.0, end=len(audio) / 16000, avg_logprob=-0.3,
                          no_speech_prob=0.1)], audio)
        assert t.text == "" and tr.last_reason == "silence_phrase"


@pytest.mark.parametrize("word", [" धन्यवाद।", " शुक्रिया।"])
def test_a_hindi_thanks_is_blanked_on_the_outro_shape_and_kept_when_short(word):
    t, tr = _run([_stock(word, -0.3, 0.2, 19.0)], _outro_incident(), "hi")
    assert t.text == "" and tr.last_reason == "silence_phrase"
    t, tr = _run([_stock(word, -0.626, 3.8e-09, 1.52)], _quiet_voiced(1.52, 4), "hi")
    assert t.text == word.strip() and tr.last_reason == ""


def test_a_short_quiet_confident_thank_you_is_still_kept():
    """The clip the rescue exists for: 1.52 s, 0.12 s voiced (7.9%), logprob -0.626."""
    t, tr = _run([_stock(" Thank you.", -0.626, 3.8e-09, 1.52)], _quiet_voiced(1.52, 4))
    assert t.text == "Thank you." and tr.last_reason == ""


def test_the_5_percent_boundary_on_a_5_s_clip():
    """5.0 s with 9 voiced frames is 5.4% voiced, 8 frames 4.8%: either way it is over the 3 s
    cap, so a confident "Thank you." is blanked. On 3.0 s, 5 frames (exactly 5%) keeps it and
    4 frames (4%) does not."""
    for frames in (8, 9):
        t, tr = _run([_stock(" Thank you.", -0.3, 1e-9, 5.0)], _quiet_voiced(5.0, frames))
        assert t.text == "" and tr.last_reason == "silence_phrase", frames
    assert _run([_stock(" Thank you.", -0.3, 1e-9, 3.0)], _quiet_voiced(3.0, 5))[0].text \
        == "Thank you."
    assert _run([_stock(" Thank you.", -0.3, 1e-9, 3.0)], _quiet_voiced(3.0, 4))[0].text == ""


@pytest.mark.parametrize("seconds, frames", [(3.5, 10), (4.0, 12), (6.5, 20)])
def test_a_confident_thank_you_alone_in_a_hold_over_3_s_is_blanked(seconds, frames):
    """ACCEPTED LIMIT (guards.py, RESCUE_MAX_S comment): a short, confident "Thank you." alone
    in a key hold longer than 3 s, under 10% of it voiced (8.6% to 9.2% here), is blanked. It
    pasted before the 3 s cap; blanking is the safe side."""
    t, tr = _run([_stock(" Thank you.", -0.3, 1e-9, seconds)], _quiet_voiced(seconds, frames))
    assert t.text == "" and tr.last_reason == "silence_phrase"


@pytest.mark.parametrize("seconds, frames", [(3.5, 12), (6.5, 22)])
def test_a_thank_you_over_10_percent_voiced_pastes_whatever_the_hold_length(seconds, frames):
    """Just over 10% voiced (10.3% and 10.2%) the clip is not mostly silent, so the silence rule
    never applies and the rescue is not needed: "Thank you." pastes, even past the 3 s cap."""
    t, tr = _run([_stock(" Thank you.", -0.3, 1e-9, seconds)], _quiet_voiced(seconds, frames))
    assert t.text == "Thank you." and tr.last_reason == ""


def test_an_edge_outro_that_starts_inside_the_last_word_is_dropped():
    """The outro's segment starts 0.1 s before speech ends, so it has voice and a confident
    logprob. An outro is never rescued, so it is dropped and the dictation pastes alone."""
    audio = np.zeros(12 * 16000, dtype=np.float32)
    audio[: 3 * 16000] = 0.3
    tr = make(FakeModel(segs=[
        seg(" Send the report.", start=0.0, end=2.9, avg_logprob=-0.2, no_speech_prob=0.01),
        seg(" Thanks for watching!", start=2.9, end=11.8, avg_logprob=-0.2, no_speech_prob=0.01),
    ]))
    t = tr.transcribe(audio, 16000, "en")
    assert t.text == "Send the report." and t.edge_phrases_dropped == 1 and tr.last_reason == ""
