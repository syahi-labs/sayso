"""Configuration: defaults, then ~/.config/sayso/config.toml, then dotted overrides."""
from __future__ import annotations

import dataclasses
import os
import stat
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from .refine.endpoint import DEFAULT_KEY_ENV, validate_base_url, validate_remote_url
from .stt.models import DEFAULT_MODEL, MODEL_NAMES
from .styles import validate_app_styles

DEFAULT_CONFIG_PATH = Path("~/.config/sayso/config.toml").expanduser()
# Read by SttCfg's default_factory on every construction rather than baked into the dataclass,
# so a test can redirect the vocabulary file (which `run` writes a seed into) by patching this
# one name, and nothing else that resolves `~` moves with it.
DEFAULT_VOCABULARY_PATH = Path("~/.config/sayso/vocabulary.txt").expanduser()

RETENTION_KEYS = ("recordings_days", "history_days")
MAX_TOML_DEPTH = 20   # tables and lists inside each other; Sayso's own settings need two
# What only the clean-up with Ollama read, up to the version that still had it. An old settings file
# may name them, and they do nothing.
OLLAMA_SETTINGS = ("host", "keep_alive", "num_ctx", "ollama_num_parallel",
                   "refiner_vram_gb_default", "yield_min_free_margin_gb", "yield_to_gpu_work")
# How the Hindi words of a dictation are written: Devanagari ("कल मिलते हैं", what Sayso does
# today) or Roman script ("kal milte hain").
HINDI_SCRIPT_DEVANAGARI, HINDI_SCRIPT_ROMAN = "devanagari", "roman"
HINDI_SCRIPTS = (HINDI_SCRIPT_DEVANAGARI, HINDI_SCRIPT_ROMAN)
# How much clean-up edits, as the Sayso window offers it. Off runs no clean-up at all, whatever
# refine.backend says; light and polished run the tier refine.backend names ("basic" is Light,
# "smart" or a server of one's own is Polished), and choosing a tier sets the matching one.
CLEANUP_OFF, CLEANUP_LIGHT, CLEANUP_POLISHED = "off", "light", "polished"
CLEANUP_STRENGTHS = (CLEANUP_OFF, CLEANUP_LIGHT, CLEANUP_POLISHED)
# (section, key) -> the only values it accepts
CHOICE_KEYS = {("refine", "fallback"): ("basic", "raw"),
               ("refine", "hindi_script"): HINDI_SCRIPTS,
               ("stt", "whispercpp_model"): MODEL_NAMES,
               ("recording_bar", "show"): ("always", "while_dictating", "off"),
               ("recording_bar", "position"): ("centre", "left", "right"),
               ("refine", "strength"): CLEANUP_STRENGTHS}

SEED_CONFIG = """# sayso starter config, privacy retention defaults.
# 0 for either value below keeps everything forever.
# Sayso deletes what is older once it is ready to dictate, and then every hour.
# See PRIVACY.md for what is kept and where it goes.
[history]
recordings_days = 3
history_days = 90
"""

HINGLISH_PROMPT = "हाँ, तो आज का plan यह है: पहले meeting, फिर client call. Let's get started. Okay, done. ठीक है।"


@dataclass(frozen=True)
class HotkeyCfg:
    # Alternatives separated by `|`, any one of them triggers: hold Fn (Globe), or right Option
    # on a keyboard that does not send Fn. A single chord such as "<ctrl>+<shift>+<space>" still
    # works. `<fn>` needs mode auto or hold; toggle cannot see it.
    chord: str = "<fn>|<alt_r>"
    # auto (tap to lock, hold to talk) | toggle (press, press again) | hold (push-to-talk)
    mode: str = "auto"
    # auto only. A chord let go inside this many milliseconds was a tap, and a tap leaves the
    # recording running; past it the gesture is a hold and the release stops the recording.
    hold_threshold_ms: int = 300
    # auto only. A chord-up is acted on only if no chord-down follows within this many
    # milliseconds, so a key that bounces or a hand that shifts grip does not end the
    # sentence. 0 acts on the release at once.
    release_grace_ms: int = 50
    # auto only. A second press inside this many milliseconds of the press that locked a tap,
    # or of the press that stopped one, is absorbed, so a double-press locks or stops once
    # rather than twice. 0 turns the rule off.
    double_tap_ms: int = 500
    # auto only, one-key chords only (Fn, right Option). The recording starts on the press, but
    # its start cue waits this long, and is skipped if another key or Esc lands first, so
    # Fn+arrow makes no sound at all. 0 cues at once.
    combo_window_ms: int = 150
    # The menu bar app's Use Original shortcut: the words as you said them, before clean-up, in
    # place of the text Sayso just pasted (see original.py). Modifiers as in `chord`, with
    # <ctrl> or <cmd> among them, and one letter or digit. "" turns it off. Applies at once. A
    # value that cannot be used, or one that is also `chord`, only turns this shortcut off (the
    # app's Settings say why); it never stops dictation. `sayso run` does not read it.
    use_original: str = "<ctrl>+<cmd>+z"


@dataclass(frozen=True)
class AudioCfg:
    sample_rate: int = 16000
    max_seconds: float = 120.0
    # Warn this long before max_seconds (a cue and one stderr line) so the cap does not cut a
    # sentence in half. 0 turns the warning off; one not shorter than the cap is ignored.
    cap_warning_s: float = 10.0
    min_seconds: float = 0.4
    # The microphone opens on the press. A press that has heard nothing this long after the key
    # went down is a dead mic: the start cue is skipped and the error says why. One limit for the
    # device opening and its first sound together, counted from the press. Long enough for a
    # Bluetooth headset, which can take a second or two to switch to its microphone profile;
    # audio that arrives within this time is kept, so a slow start costs no words, only a later
    # start cue. 0.5 to 10; Esc ends the wait early in every hotkey mode.
    stall_seconds: float = 3.0
    # Keep capturing for this long after a push-to-talk release (hotkey.mode auto holding the
    # chord, or mode hold), because a release lands a little before the last word is finished.
    # On top of hotkey.release_grace_ms (50), during which the recording also keeps running, so
    # the default keeps about 200 ms after the key comes up: enough for the end of a final
    # syllable, and the only cost is that much later text on a hold. Toggle and a tap-to-stop wait
    # only for the sound that is on its way (about 20 ms, up to 0.15 s with a headset), Esc for
    # nothing. 0 turns it off. Esc inside the buffer still cancels.
    post_release_ms: int = 150
    # The soft start and stop cues, and the warning and error cues. Played at the Mac's alert
    # volume. false turns every cue off; the menu bar app's Sound Effects item writes this.
    sound_effects: bool = True


@dataclass(frozen=True)
class SttCfg:
    # auto | whispercpp | whisper | remote.
    # auto (the default): whisper.cpp on the Mac GPU through Metal on Apple Silicon, and
    # faster-whisper on the CPU elsewhere (Linux) or when pywhispercpp does not import (one log
    # line, and `sayso doctor` says why). whispercpp: whisper.cpp always (from source, it needs the
    # `whispercpp` extra). whisper: faster-whisper always. remote: the Syahi API or a compatible
    # server. The default stays local: the app is local-first and works with no account and no
    # network.
    backend: str = "auto"
    # The faster-whisper model: a name faster-whisper knows (tiny to large-v3, large-v3-turbo,
    # the distil models), or the id of a public Hugging Face repository ("org/name") that holds a
    # CTranslate2 model. A private repository does not load, because Sayso sends no Hugging Face
    # token: download its files yourself and name their folder in whisper_weights below. A model
    # without tokenizer.json asks Hugging Face for another one at each load (PRIVACY.md, #79).
    whisper_model: str = "medium"
    # Optional path to a CTranslate2 Whisper directory: fine-tuned weights of the same
    # architecture as whisper_model. Empty = the stock faster-whisper weights for whisper_model.
    # `~` is expanded. whisper_model stays the model NAME for ids, logic and logs (so clients
    # that ask for whisper-large-v3 keep working). A path that does not exist or has no
    # model.bin logs one line and falls back to the stock weights; see stt/whisper_local.py.
    # Put the model's tokenizer.json and preprocessor_config.json in the directory too
    # (`ct2-transformers-converter --copy_files tokenizer.json preprocessor_config.json`):
    # without the first, faster-whisper fetches openai/whisper-tiny's tokenizer from Hugging Face
    # at each load (PRIVACY.md), and that one does not fit a large-v3 or turbo model (#79);
    # without the second, such a model gets 80 sound bands (mel bins) instead of its 128.
    whisper_weights: str = ""
    compute_type: str = "int8"
    # cpu | cuda, passed to faster-whisper. A Mac stays on cpu.
    device: str = "cpu"
    language: str = "hi"  # hi | en | auto
    # A clip over stt.chunking's CHUNK_THRESHOLD_S (20s) is split at silences and each piece
    # decoded on its own (see stt/chunking.py); this governs the language each piece gets.
    # "auto": detect Hindi or English per piece, constrained to just those two (found
    # to resolve most of the long-dictation garbling; the default). "configured":
    # every piece uses `language` above, unchanged, which is the pre-chunking behaviour minus
    # the garbling fix's language pick, for a setup that would rather keep the forced language
    # than risk a wrong per-chunk pick -- except when `language` above is itself "auto": there
    # is no forced language to fall back to, so each piece gets whisper's own unconstrained
    # per-piece language detection (the ~99-language pick "configured" otherwise exists to
    # avoid), not the hi/en-constrained one "auto" mode above uses.
    chunk_language: str = "auto"  # auto | configured
    initial_prompt: str = HINGLISH_PROMPT
    beam_size: int = 5
    # Decode the finished pieces of a long dictation (20 s or more, Hindi or auto, on the Mac GPU)
    # while the key is still held, so the wait after key-up is mostly the last piece. A piece is
    # used at key-up only where it matches the final split exactly: the same decode, of the same
    # audio with the same settings, that key-up would run. That is not the same text where the
    # decoding samples (whisper.cpp's beam search, the temperature fallback): such a decode can
    # come out differently on another run, with this on or off. Off by default until
    # `scripts/live_parity.py` passes on a real model: see docs/maintainers.md. Local backends
    # only; the remote backend ignores it, and so does chunk_language = "configured" with
    # language = "auto" (no fixed language to decode in). The Settings page of the Sayso window
    # writes this.
    transcribe_while_talking: bool = False
    # backend = "whispercpp" only. Which ggml model: large-v3-turbo-q5_0 (the default, 574 MB),
    # large-v3-turbo (16-bit, 1.6 GB) or medium-q5_0 (539 MB). Downloaded from the official
    # whisper.cpp repository on first use and checked against a pinned SHA256.
    whispercpp_model: str = DEFAULT_MODEL
    # backend = "whispercpp" only. Where the models live. Empty = the SAYSO_MODELS_DIR environment
    # variable, else ~/Library/Application Support/Sayso/models.
    whispercpp_models_dir: str = ""
    # backend = "whispercpp" only. False keeps whisper.cpp on the CPU.
    whispercpp_gpu: bool = True
    # backend = "whispercpp" only. CPU threads, 0 = whisper.cpp's own default.
    whispercpp_threads: int = 0
    # backend = "remote" only. The base URL of the server to send audio to. Empty by default:
    # there is no built-in address, and the remote backend refuses to start without one. https://,
    # or http:// for a server on this Mac only.
    remote_url: str = ""
    # backend = "remote" only. Which server model to ask for: syahi-hinglish returns text the
    # server has already refined and normalized; whisper-large-v3 returns whisper's text.
    remote_model: str = "syahi-hinglish"
    # Generous next to the ~0.2 s the GPU actually takes, because the cost of being
    # wrong is a dictation that falls back to a 1.5 GB local model load. This is the
    # flat part of the effective timeout; see remote_timeout_per_audio_s below for the
    # part that grows with the clip.
    remote_timeout_s: float = 6.0
    # Added per second of audio, on top of remote_timeout_s, because server time grows with
    # clip length (about 35 ms of STT per second of audio when idle, more under GPU
    # contention, plus up to 1.5 s of refine). A fixed timeout that fits a short clip is too
    # short for a long one, and a long dictation falling back to the local model is the worst
    # outcome this backend has: local is 50 to 100 times slower than the server.
    remote_timeout_per_audio_s: float = 0.25
    # The effective timeout (remote_timeout_s + remote_timeout_per_audio_s * audio_seconds)
    # is capped here so a very long clip still fails fast instead of hanging indefinitely.
    remote_timeout_max_s: float = 60.0
    remote_fallback: bool = True
    # backend = "remote" only. How long to wait for a server that answered "not ready" (503
    # server_loading, or an empty-body 502/504 from the proxy while the port is closed in a
    # restart): /health is polled once a second for up to this many seconds, then the request is
    # retried once, and the dictation falls back to the local model only if it is still not
    # ready. Ordinary server restarts take 10 to 15 s.
    remote_ready_wait_s: float = 30.0
    # The same for a 503 gpu_unavailable (a fatal GPU error, the unit restarts): the fatal
    # restart can take about 30 s, so it gets longer.
    remote_gpu_restart_wait_s: float = 45.0
    # backend = "remote" with remote_fallback only. A dictation the local model produced because
    # the server was unavailable is NOT pasted when its average log-probability is below this:
    # it is saved to history with status `low_confidence` instead. On a sample of local history: every remote answer scored -0.87 or better and every ordinary local
    # one -0.72 or better, while the three bad local fallbacks (a 19 s clip that ran 164 s on the
    # CPU and pasted nonsense among them) scored -1.30, -1.51 and -2.82. -1.0 sits in that gap.
    # The score is the unweighted mean of the local model's per-segment avg_logprob (each
    # segment counts once, whatever its length). Applies only to the fallback of a remote
    # backend (a Mac that is local-only has nothing better to paste). -100 switches the gate
    # off; a transcript with no score is never gated.
    fallback_min_avg_logprob: float = -1.0
    # One word or phrase per line, `#` comments allowed. Appended to `initial_prompt` for
    # every transcription, local or remote. See vocabulary.py.
    vocabulary_path: Path = field(default_factory=lambda: DEFAULT_VOCABULARY_PATH)


@dataclass(frozen=True)
class RefineCfg:
    # basic (Light: built in, rules only, the default) | smart (Polished: a small model, run on
    # this Mac) | openai (a server of the person's own that speaks
    # POST {base_url}/chat/completions: Ollama, LM Studio, llama.cpp, vLLM, a hosted API)
    # | none (Off: passthrough)
    backend: str = "basic"
    # What to paste when the smart or openai refiner is asked and its answer is rejected
    # or never comes (a guardrail, a timeout, an error): "basic" runs the rules of Light on the
    # transcript, "raw" pastes it as it arrived. Not used by the basic and none backends.
    # (smart uses `timeout_s` and `strict_word_guard` too, and only does `mode = clean`.)
    fallback: str = "basic"
    # devanagari | roman. How the Hindi words of a dictation are written; English words usually
    # stay in English letters either way. roman writes them the way people type Hinglish in chat
    # ("kal milte hain"), on this Mac, after the clean-up, in every tier (see roman/ and
    # pipeline.py).
    # The `hindi` mode, which asks for every word in Devanagari, wins over it. Set by the setup
    # guide's Language display step and the Styles page.
    hindi_script: str = HINDI_SCRIPT_DEVANAGARI
    # Light only. Extra standalone filler tokens to remove, on top of the built-in list
    # (um, uh, hmm, अं, हम्म ...). Whole tokens only, case-insensitive, one word each.
    basic_fillers_extra: tuple[str, ...] = ()
    # Light only. Tokens that are never removed, built-in or extra: a way to keep "ah".
    basic_keep: tuple[str, ...] = ()
    # backend = "openai" only, and needed there: a model id the server lists.
    model: str = ""
    mode: str = "clean"  # clean | hindi | english | formal
    # Per-app modes: (bundle id, mode) pairs, written as a `[refine.apps]` table of
    # "com.apple.mail" = "formal". The mode comes from the app in front when recording starts;
    # any other app uses `mode` above. See styles.py.
    apps: tuple[tuple[str, str], ...] = ()
    # off | light | polished (see CLEANUP_STRENGTHS). Off runs no clean-up; the others run
    # `backend` above.
    strength: str = CLEANUP_LIGHT
    timeout_s: float = 10.0
    # backend = "openai" only. The server's base URL, for example LM Studio's
    # http://localhost:1234/v1. Empty by default: there is no built-in address, and the backend
    # refuses to start without one. A server on this Mac may use http; any other host must use
    # https, and your dictated text is sent to it. See PRIVACY.md.
    base_url: str = ""
    # backend = "openai" only. The NAME of the environment variable that holds the API key, not
    # the key. The default name is SAYSO_REFINE_API_KEY. Setting this to "" means no key at all
    # (the default variable is NOT consulted); a named variable that is unset or empty also
    # sends no Authorization header, which is right for a local server. A key is never read
    # from this file, never printed and never written to history.
    api_key_env: str = DEFAULT_KEY_ENV
    # A transcript at or under this many words, with no filler token, skips the refiner
    # entirely: on an already-clean short transcript the model can only hurt or waste time.
    # 0 disables the skip and always refines.
    skip_short_words: int = 8
    # In clean mode, the refiner's reply is pasted only when it keeps the transcript's words in
    # the same order and count, apart from dropped fillers and collapsed back-to-back repeats of
    # one to three words; anything else pastes the raw text (raw:word_drift). False goes back to
    # the older presence-only check, which let a moved, dropped or doubled copy of a word
    # through. See word_sequence_changed. Either way a number has to come back as it was heard
    # (raw:number_changed), in formal mode too, though not every one said in words there. See
    # number_changed.
    strict_word_guard: bool = True


@dataclass(frozen=True)
class InjectCfg:
    # Put back what was on the clipboard after the paste, every type (text, images, files). The
    # dictation is marked so clipboard managers skip it. See inject.py.
    restore_clipboard: bool = True
    # How long after Cmd+V the old clipboard goes back. Runs on a timer, so no dictation waits for
    # it; it only has to outlast a slow app reading the paste. Skipped when something else was
    # copied in the meantime.
    paste_delay_ms: int = 750
    # Ask Accessibility whether a text field has the keyboard focus before pasting. With none, the
    # dictation stays on the clipboard (and the app says "Copied. Press Command-V to paste").
    # false always restores, as if a field had focus.
    detect_text_field: bool = True


@dataclass(frozen=True)
class HistoryCfg:
    enabled: bool = True
    path: Path = field(
        default_factory=lambda: Path("~/.local/share/sayso/history.jsonl").expanduser()
    )
    # Master off switch for audio. keep_audio_days <= 0 means no recordings are saved and no
    # recordings are pruned; this always wins over recordings_days.
    keep_audio_days: int = 3
    # How long recordings are kept, in days. 0 keeps them forever. None (unset) means
    # keep_audio_days still decides, so every config written before this key existed behaves
    # exactly as before.
    recordings_days: int | None = None
    # How long history.jsonl lines are kept, in days. 0 keeps them forever (the default).
    history_days: int = 0


@dataclass(frozen=True)
class RecordingBarCfg:
    # The small dark bar at the bottom of the screen in the menu bar app. always: a resting bar
    # that grows while you dictate; while_dictating: only while you dictate and just after;
    # off: never (the app does no work for it at all). The menu writes this.
    show: str = "always"
    # Where it sits along the bottom of the screen the pointer is on: centre, left or right.
    # Dragging the bar writes this.
    position: str = "centre"
    # Leave the bar out of screen sharing and screen recordings.
    hide_from_screen_sharing: bool = False


@dataclass(frozen=True)
class SafetyCfg:
    # Refuse to start below this much available memory (psutil's `available`, which on macOS is
    # free plus inactive pages and leaves out what macOS can still free by compressing idle apps).
    # Sayso itself needs an estimated 1.3 to 1.6 GB with Light (the 574 MB speech model, its
    # buffers and the runtime), of which a few hundred MB is already in use when this is checked.
    # 1.0 GB still covers loading the model without heavy swapping; the old 3.0 refused to start
    # on many 8 GB Macs with a browser open. Polished adds about 0.6 GB, and nothing stops it loading
    # under memory pressure (macOS swaps rather than failing the load); the check after warm-up
    # is what warns when the models left too little free.
    min_free_ram_gb: float = 1.0


@dataclass(frozen=True)
class Config:
    hotkey: HotkeyCfg = field(default_factory=HotkeyCfg)
    audio: AudioCfg = field(default_factory=AudioCfg)
    stt: SttCfg = field(default_factory=SttCfg)
    refine: RefineCfg = field(default_factory=RefineCfg)
    inject: InjectCfg = field(default_factory=InjectCfg)
    history: HistoryCfg = field(default_factory=HistoryCfg)
    safety: SafetyCfg = field(default_factory=SafetyCfg)
    recording_bar: RecordingBarCfg = field(default_factory=RecordingBarCfg)
    # Not a setting. True when the file still says refine.backend = "ollama", which Sayso no longer
    # has: Light runs, on this Mac, until the person chooses.
    ollama_removed: bool = False


def _type_name(ftype: Any) -> str:
    # With `from __future__ import annotations` field types are strings ("int", "Path").
    return ftype if isinstance(ftype, str) else getattr(ftype, "__name__", str(ftype))


def _coerce(section: Any, where: str, key: str, value: Any) -> Any:
    tname = _type_name({f.name: f.type for f in fields(section)}[key])
    # int | None: an explicit config value must be an int (None is only the unset default).
    if "|" in tname and "None" in tname:
        base = tname.split("|")[0].strip()
        if base == "int":
            if isinstance(value, bool):
                raise ValueError(f"{where} must be a number, got {value!r}")
            try:
                return int(value)
            except (TypeError, ValueError):
                raise ValueError(f"bad value for {where}: {value!r} is not a valid int") from None
    if tname.startswith("tuple"):
        if isinstance(value, str):
            value = [part for part in value.split(",") if part.strip()]
        if not isinstance(value, (list, tuple)) or not all(isinstance(v, str) for v in value):
            raise ValueError(f"{where} must be a list of words, got {value!r}")
        words = tuple(v.strip() for v in value)
        if any(not w or any(c.isspace() for c in w) for w in words):
            raise ValueError(f"{where} takes single words, got {value!r}")
        return words
    if tname == "bool":
        if not isinstance(value, bool):
            raise ValueError(f"{where} must be true or false, got {value!r}")
        return value
    if isinstance(value, bool) and tname in ("int", "float"):
        raise ValueError(f"{where} must be a number, got {value!r}")
    try:
        if tname == "int":
            return int(value)
        if tname == "float":
            return float(value)
        if tname == "str":
            return str(value)
        if tname == "Path":
            return Path(str(value)).expanduser()
    # OverflowError: `inf` for a whole number. RuntimeError: a folder in the home of a user this
    # Mac does not have, as "~Documents" (without the slash) says.
    except (TypeError, ValueError, OverflowError, RuntimeError):
        raise ValueError(f"bad value for {where}: {value!r} is not a valid {tname}") from None
    raise ValueError(f"unsupported field type for {where}: {tname}")


def _apply(cfg: Config, section_name: str, key: str, value: Any) -> Config:
    if section_name not in {f.name for f in fields(cfg)} - {"ollama_removed"}:
        raise ValueError(f"unknown config section: {section_name}")
    section = getattr(cfg, section_name)
    where = f"{section_name}.{key}"
    if key not in {f.name for f in fields(section)}:
        raise ValueError(f"unknown config key: {where}")
    if section_name == "history" and key in RETENTION_KEYS and isinstance(value, float) and not value.is_integer():
        raise ValueError(f"{where} must be a whole number of days, got {value!r}")
    if (section_name, key) == ("refine", "apps"):
        return dataclasses.replace(cfg, refine=dataclasses.replace(
            section, apps=validate_app_styles(value, where)))
    coerced = _coerce(section, where, key, value)
    if (section_name, key) in CHOICE_KEYS and coerced not in CHOICE_KEYS[(section_name, key)]:
        raise ValueError(f"{where} must be one of {', '.join(CHOICE_KEYS[(section_name, key)])}, "
                         f"got {coerced!r}")
    # Negative retention is rejected once, at config load, for every command.
    if section_name == "history" and key in RETENTION_KEYS and coerced is not None and coerced < 0:
        raise ValueError(f"{where} must be 0 or more, got {coerced}")
    # Kept as text, used as a folder.
    if section_name == "stt" and key in ("whispercpp_models_dir", "whisper_weights"):
        try:
            Path(coerced.strip()).expanduser()
        except RuntimeError:
            raise ValueError(f"bad value for {where}: {value!r} is not a valid Path") from None
    # history.path must be absolute: relative paths land data nobody looks for.
    if section_name == "history" and key == "path" and not coerced.is_absolute():
        raise ValueError(f"{where} must be an absolute path, got {value!r}")
    new_section = dataclasses.replace(section, **{key: coerced})
    return dataclasses.replace(cfg, **{section_name: new_section})


def read_toml(text: str) -> dict:
    """tomllib's reader. Hundreds of brackets that nobody closes, or of dots in one name, are a
    mistake in the file like any other. Counted here, because every Python has a limit of its own
    for the dots."""
    too_deep = ValueError("too many brackets or dots inside each other")
    try:
        data = tomllib.loads(text)
    except RecursionError:
        raise too_deep from None
    level = [data]
    for _ in range(MAX_TOML_DEPTH):
        level = [value for part in level
                 for value in (part.values() if isinstance(part, dict) else part)
                 if isinstance(value, dict | list)]
    if level:
        raise too_deep
    return data


def lost_behind_a_link(path: Path) -> bool:
    """Whether the file at `path`, or a folder on the way to it, is a link that leads nowhere: the
    file behind it has moved, or its disk is not there. That is not the same as no file. It can say
    that nothing is to be kept."""
    return any(os.path.islink(p) and not os.path.exists(p) for p in (path, *path.parents))


def load_config(path: Path | None = None, overrides: dict[str, Any] | None = None) -> Config:
    path = DEFAULT_CONFIG_PATH if path is None else Path(path)
    cfg = Config()
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:   # only this is a Mac without settings, and not behind a lost link
        if lost_behind_a_link(path):
            raise
        text = ""
    for section_name, section in read_toml(text).items():
        if not isinstance(section, dict):
            raise ValueError(f"top-level key must be a table: {section_name}")
        for key, value in section.items():
            if section_name == "refine" and key in OLLAMA_SETTINGS:
                continue
            cfg = _apply(cfg, section_name, key, value)
    for dotted, value in (overrides or {}).items():
        section_name, _, key = dotted.partition(".")
        cfg = _apply(cfg, section_name, key, value)
    if cfg.refine.backend == "ollama":   # read as "basic", then checked like any other settings
        cfg = dataclasses.replace(cfg, ollama_removed=True,
                                  refine=dataclasses.replace(cfg.refine, backend="basic"))
    if cfg.stt.backend == "remote" and cfg.stt.remote_url.strip():
        validate_remote_url(cfg.stt.remote_url)  # http off this Mac; an empty one has its own message
    if cfg.refine.backend == "openai":
        validate_base_url(cfg.refine.base_url)  # empty, wrong scheme, http off this Mac
        if not cfg.refine.model.strip():
            # A server answers a request with no model with an error, and every dictation falls
            # back with nothing to say why.
            raise ValueError("refine.model is empty; set it to a model id your OpenAI-compatible "
                             "server lists")
    return cfg


def parse_overrides(items: list[str]) -> dict:
    """`--set key=value` items as `load_config` overrides: true and false as booleans, then an
    int, then a float, else the text. Here and not in cli.py, so a script can parse them without
    the key listener cli.py imports (pynput needs a display)."""
    out: dict = {}
    for item in items:
        key, sep, val = item.partition("=")
        if not sep:
            raise SystemExit(f"--set expects key=value, got {item!r}")
        low = val.lower()
        if low in ("true", "false"):
            out[key] = low == "true"
        else:
            try:
                out[key] = int(val)
            except ValueError:
                try:
                    out[key] = float(val)
                except ValueError:
                    out[key] = val
    return out


def open_private(path: Path | str, flags: int) -> int:
    """An `opener` for open(): a file made with it can be read by its owner only (mode 0600)."""
    return os.open(path, flags, 0o600)


def keep_private(path: Path, sayso_path: Path) -> None:
    """Sayso used to make its settings file and its Dictionary (`sayso_path`) with mode 0644, and
    macOS lets the other accounts on a Mac into the home folder, so they could read them. Such a
    file gets mode 0600. Any other mode was chosen by somebody and stays. So does the mode of a file
    in a folder of their own: one that the settings or --config name, or one that a link in the
    place of the file, of `sayso` or of `.config` leads to. A link further up is about the whole
    home folder, not about this file."""
    if (path != sayso_path
            or any(os.path.islink(p) for p in (path, path.parent, path.parent.parent))):
        return
    try:
        if stat.S_IMODE(path.stat().st_mode) == 0o644:
            path.chmod(0o600)
    except OSError:
        pass


def seed_config(path: Path | None = None) -> bool:
    """Write the starter config if it does not exist, for its owner only (mode 0600). Return True
    if it was written."""
    target = DEFAULT_CONFIG_PATH if path is None else Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        f = open(target, "x", encoding="utf-8", opener=open_private)
    except FileExistsError:
        return False
    try:
        with f:
            f.write(SEED_CONFIG)
    except OSError:   # a full disk. An empty file would keep the history forever, not for 90 days
        target.unlink(missing_ok=True)
        raise
    return True


def seed_if_new(path: Path, history: Path | None = None) -> bool:
    """Write the starter config on a true fresh install: no config, no history file, no data folder.
    Return True if it was written."""
    history = HistoryCfg().path if history is None else history
    if any(os.path.lexists(p) for p in (path, history, history.parent)):
        return False
    return seed_config(path)
