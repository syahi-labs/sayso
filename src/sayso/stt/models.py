"""ggml speech models for the whisper.cpp backend: where they live, how they are fetched.

The models come from the official whisper.cpp repository on Hugging Face (ggerganov/whisper.cpp,
MIT). The download URL is pinned to one commit of that repository and every file is checked
against a SHA256 taken from the same commit, so a changed or truncated file is refused and never
used. Nothing here runs unless `ensure_model` is asked to fetch a missing model: the check
helpers (`model_present`, `models_dir`) never touch the network.

Only the model file is fetched. No audio and no text is ever sent. The one network call is a plain
GET of the model file, which is why this file is on the list of changes a maintainer merges.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

REPO = "ggerganov/whisper.cpp"
# The commit the sizes and hashes below were read from. Moving it means re-reading all of them.
REVISION = "5359861c739e955e79d9a303bcbc70fb988958b1"
URL_TEMPLATE = "https://huggingface.co/" + REPO + "/resolve/{revision}/ggml-{name}.bin"
MODELS_DIR_ENV = "SAYSO_MODELS_DIR"
DEFAULT_MODEL = "large-v3-turbo-q5_0"
# Room to leave on the disk beyond the model itself, as a fraction of its size.
DISK_MARGIN = 0.10
CHUNK_BYTES = 1 << 20
TIMEOUT_S = 30.0


@dataclass(frozen=True)
class GgmlModel:
    name: str
    size: int      # bytes
    sha256: str
    note: str

    @property
    def filename(self) -> str:
        return f"ggml-{self.name}.bin"

    @property
    def url(self) -> str:
        return URL_TEMPLATE.format(revision=REVISION, name=self.name)


MODELS: dict[str, GgmlModel] = {m.name: m for m in (
    GgmlModel("large-v3-turbo-q5_0", 574_041_195,
              "394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2",
              "default: Whisper large-v3-turbo, 5-bit quantised"),
    GgmlModel("large-v3-turbo", 1_624_555_275,
              "1fc70f774d38eb169993ac391eea357ef47c88757ef72ee5943879b7e8e2bc69",
              "Whisper large-v3-turbo, 16-bit"),
    GgmlModel("medium-q5_0", 539_212_467,
              "19fea4b380c3a618ec4723c3eef2eb785ffba0d0538cf43f8f235e7b3b34220f",
              "Whisper medium, 5-bit quantised"),
)}
MODEL_NAMES = tuple(MODELS)


class ModelDownloadError(RuntimeError):
    """The model could not be fetched or did not check out. The message has no URL query, no
    path from outside the models folder and nothing the user said."""


@dataclass(frozen=True)
class Progress:
    """One progress report. `phase` is "download", "verify" or "done". `done` and `total` are
    bytes (for "verify", the bytes hashed so far)."""
    model: str
    phase: str
    done: int
    total: int

    @property
    def fraction(self) -> float:
        return min(1.0, self.done / self.total) if self.total else 0.0


ProgressCallback = Callable[[Progress], None]


def default_models_dir() -> Path:
    """`~/Library/Application Support/Sayso/models` on a Mac. On any other system the
    XDG data folder (`~/.local/share/sayso/models`), so the parity script runs on a server."""
    home = Path(os.path.expanduser("~"))
    if sys.platform == "darwin":
        return home / "Library" / "Application Support" / "Sayso" / "models"
    data = os.environ.get("XDG_DATA_HOME")
    return (Path(data) if data else home / ".local" / "share") / "sayso" / "models"


def models_dir(override: str = "") -> Path:
    """The folder the models live in. An explicit `override` (the `stt.whispercpp_models_dir`
    setting) wins, then the SAYSO_MODELS_DIR environment variable, then the default."""
    chosen = override.strip() or os.environ.get(MODELS_DIR_ENV, "").strip()
    return Path(chosen).expanduser() if chosen else default_models_dir()


def get_model(name: str) -> GgmlModel:
    try:
        return MODELS[name]
    except KeyError:
        raise ValueError(f"unknown whisper.cpp model {name!r} (expected one of "
                         f"{', '.join(MODEL_NAMES)})") from None


def model_path(name: str, directory: Path | None = None) -> Path:
    return (directory if directory is not None else models_dir()) / get_model(name).filename


def model_present(name: str, directory: Path | None = None) -> bool:
    """True when the model file is there at its full size. Cheap: the hash was checked when the
    file was downloaded (it only reaches its final name after that), so it is not read again."""
    path = model_path(name, directory)
    try:
        return path.is_file() and path.stat().st_size == get_model(name).size
    except OSError:
        return False


def _sha256(path: Path, report: Callable[[int], None] | None = None) -> str:
    digest = hashlib.sha256()
    done = 0
    with open(path, "rb") as f:
        while block := f.read(CHUNK_BYTES):
            digest.update(block)
            done += len(block)
            if report:
                report(done)
    return digest.hexdigest()


def verify_model(name: str, directory: Path | None = None,
                 progress: ProgressCallback | None = None) -> bool:
    """Hash the file in place and compare with the pinned SHA256."""
    model = get_model(name)
    path = model_path(name, directory)
    if not path.is_file():
        return False
    report = (lambda n: progress(Progress(name, "verify", n, model.size))) if progress else None
    return _sha256(path, report) == model.sha256


def _open(url: str, offset: int, opener: Callable):
    headers = {"User-Agent": "sayso-model-fetch"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    return opener(urllib.request.Request(url, headers=headers), timeout=TIMEOUT_S)


def ensure_model(name: str, directory: Path | None = None,
                 progress: ProgressCallback | None = None, *,
                 opener: Callable | None = None, free_bytes: Callable[[Path], int] | None = None
                 ) -> Path:
    """The path of the model, downloading it first when it is not on disk. Returns at once when
    it is already there.

    The bytes go to `<file>.part` and the file takes its real name only after the SHA256 matches,
    so a model that is present is a model that was verified. A `.part` left by an interrupted
    download is resumed with a Range request when the server allows it, else started again. A
    file that fails the hash is deleted and `ModelDownloadError` is raised.

    `progress` gets a `Progress` after every megabyte, plus a "verify" report while hashing and a
    final "done". It is called on the thread that called this, so a menu-bar app downloads on a
    worker thread and updates its UI from the callback. `opener` and `free_bytes` are the test
    seams for the network and the disk."""
    model = get_model(name)
    folder = directory if directory is not None else models_dir()
    target = folder / model.filename
    if model_present(name, folder):
        return target
    opener = opener or urllib.request.urlopen
    free = free_bytes or (lambda p: shutil.disk_usage(p).free)
    folder.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    have = part.stat().st_size if part.is_file() else 0
    if have > model.size:
        part.unlink()
        have = 0
    need = int((model.size - have) * (1 + DISK_MARGIN))
    if free(folder) < need:
        raise ModelDownloadError(
            f"not enough disk space for {name}: needs about {need // 1_000_000} MB free in "
            f"{folder}")
    report = (lambda phase, n: progress(Progress(name, phase, n, model.size))) if progress else None
    if have < model.size:
        try:
            response = _open(model.url, have, opener)
            with response:
                status = getattr(response, "status", 200)
                if have and status != 206:
                    have = 0  # the server ignored the Range request: start again
                with open(part, "ab" if have else "wb") as out:
                    done = have
                    if report:
                        report("download", done)
                    while block := response.read(CHUNK_BYTES):
                        out.write(block)
                        done += len(block)
                        if report:
                            report("download", done)
        except Exception as exc:  # noqa: BLE001 - one clean line, never a traceback with a URL query
            raise ModelDownloadError(
                f"could not download {name} ({type(exc).__name__}); run again to resume, or put "
                f"{model.filename} in {folder} yourself") from None
    size = part.stat().st_size
    if size != model.size:
        # A short file is a cut connection: keep it, the next run resumes from here.
        raise ModelDownloadError(
            f"download of {name} stopped at {size} of {model.size} bytes; run again to resume")
    if _sha256(part, (lambda n: report("verify", n)) if report else None) != model.sha256:
        part.unlink()
        raise ModelDownloadError(f"{name} failed its SHA256 check and was deleted; run again")
    os.replace(part, target)
    if report:
        report("done", model.size)
    return target
