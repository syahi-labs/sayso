"""Build the transcriber and the refiner from config. Kept apart from cli.py so a host application
built on this engine can import them: cli pulls in hotkey, which imports pynput, which needs a display."""
from __future__ import annotations

from .config import Config
from .vocabulary import effective_prompt


def make_local_transcriber(cfg: Config, prompt: str | None = None):
    from .stt.whisper_local import WhisperLocalTranscriber, make_weights_model_factory

    if prompt is None:
        prompt, _, _ = effective_prompt(cfg)
    # Empty whisper_weights passes no factory at all, so the stock call is exactly as before.
    extra = ({"model_factory": make_weights_model_factory(cfg.stt.whisper_weights)}
             if cfg.stt.whisper_weights else {})
    return WhisperLocalTranscriber(cfg.stt.whisper_model, cfg.stt.compute_type,
                                   prompt, cfg.stt.beam_size, device=cfg.stt.device,
                                   chunk_language=cfg.stt.chunk_language, **extra)


def make_whispercpp_transcriber(cfg: Config, prompt: str | None = None, progress=None):
    from pathlib import Path

    from .stt.models import models_dir
    from .stt.whispercpp import WhisperCppTranscriber, say_progress

    if prompt is None:
        prompt, _, _ = effective_prompt(cfg)
    return WhisperCppTranscriber(
        cfg.stt.whispercpp_model, prompt, cfg.stt.beam_size,
        chunk_language=cfg.stt.chunk_language,
        models_directory=Path(models_dir(cfg.stt.whispercpp_models_dir)),
        use_gpu=cfg.stt.whispercpp_gpu, n_threads=cfg.stt.whispercpp_threads,
        progress=progress if progress is not None else say_progress())


def resolve_backend(cfg: Config) -> tuple[str, str]:
    """The backend that will run, and why when it is not the one the setting names. "auto" is
    whisper.cpp on Apple Silicon and faster-whisper otherwise (Linux, or pywhispercpp does not
    import). Anything else is returned as it is."""
    if cfg.stt.backend != "auto":
        return cfg.stt.backend, ""
    from .stt.whispercpp import default_backend_choice

    return default_backend_choice()


def make_transcriber(cfg: Config):
    # Computed once so the local and remote paths (and a remote's local fallback) all see
    # the same prompt from the same read of vocabulary.txt.
    prompt, _, _ = effective_prompt(cfg)
    backend, why_not = resolve_backend(cfg)
    if why_not:
        from .stt.whispercpp import log_fallback_once

        log_fallback_once(why_not)
    if backend == "whisper":
        return make_local_transcriber(cfg, prompt)
    if backend == "whispercpp":
        return make_whispercpp_transcriber(cfg, prompt)
    if backend == "remote":
        from .stt.remote import RemoteTranscriber

        # Constructed, not loaded: WhisperLocalTranscriber builds its model on first
        # transcribe, so an idle fallback costs nothing.
        fallback = make_local_transcriber(cfg, prompt) if cfg.stt.remote_fallback else None
        return RemoteTranscriber(cfg.stt.remote_url, cfg.stt.remote_timeout_s,
                                 prompt, cfg.stt.beam_size, fallback=fallback,
                                 model=cfg.stt.remote_model, mode=cfg.refine.mode,
                                 refine=refine_backend(cfg) != "none",
                                 timeout_per_audio_s=cfg.stt.remote_timeout_per_audio_s,
                                 timeout_max_s=cfg.stt.remote_timeout_max_s,
                                 ready_wait_s=cfg.stt.remote_ready_wait_s,
                                 gpu_restart_wait_s=cfg.stt.remote_gpu_restart_wait_s)
    raise ValueError(f"unknown stt backend: {cfg.stt.backend!r} (expected 'auto', 'whisper', 'whispercpp' or 'remote')")


def refine_backend(cfg: Config) -> str:
    """The clean-up backend that runs: none when the clean-up strength is off, whatever tier
    refine.backend names otherwise."""
    from .config import CLEANUP_OFF

    return "none" if cfg.refine.strength == CLEANUP_OFF else cfg.refine.backend


def refine_backend_problem(cfg: Config) -> str | None:
    """What is wrong with the value of refine.backend, or None. The sentence gives each value with
    the name that Sayso shows for it, since that name may be what the person typed. With clean-up
    off nothing reads the value, so any will do then."""
    if refine_backend(cfg) in ("basic", "smart", "none", "openai"):
        return None
    return (f'refine.backend is {cfg.refine.backend!r}, expected one of "basic" (Light), "smart" '
            '(Polished), "none" (Off) or "openai" (your own server)')


def basic_replaces_ollama(cfg: Config) -> bool:
    """Whether Basic runs only because the settings still ask for Ollama, which was removed. False
    while clean-up is off: nothing runs in its place then."""
    return cfg.ollama_removed and refine_backend(cfg) == "basic"


def make_refiner(cfg: Config):
    if refine_backend(cfg) == "none":
        from .refine.none import NoneRefiner

        return NoneRefiner()
    if cfg.refine.backend == "basic":
        from .refine.basic import BasicRefiner

        return BasicRefiner.from_cfg(cfg.refine)
    if cfg.refine.backend == "smart":
        from pathlib import Path

        from .refine import smart_model
        from .refine.smart import SmartRefiner
        from .stt.models import models_dir

        folder = Path(models_dir(cfg.stt.whispercpp_models_dir))
        return SmartRefiner(lambda: smart_model.ready_path(folder), timeout_s=cfg.refine.timeout_s,
                            strict_word_guard=cfg.refine.strict_word_guard)
    if cfg.refine.backend == "openai":
        from .refine.openai_refiner import OpenAIRefiner, read_key

        return OpenAIRefiner(cfg.refine.model, cfg.refine.base_url, cfg.refine.timeout_s,
                             api_key=read_key(cfg.refine.api_key_env),
                             strict_word_guard=cfg.refine.strict_word_guard)
    raise ValueError(refine_backend_problem(cfg))
