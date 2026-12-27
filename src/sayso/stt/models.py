"""ggml speech models for the whisper.cpp backend: where they live, how they are fetched.

The models are the files of the official whisper.cpp repository on Hugging Face
(ggerganov/whisper.cpp, MIT). Every file is checked against a SHA256 taken from one commit of that
repository, so a changed or truncated file is refused and never used. The default model is served,
unchanged, from our own host (`HOST`), so the default setup on Apple Silicon needs nothing from
Hugging Face. The two optional models are not on that host: their address is the repository itself,
pinned to that commit. Each model has one address, and a failed download never goes on to another.
Nothing here runs unless `ensure_model` is asked to fetch a missing model: the check helpers
(`model_present`, `models_dir`) never touch the network.

Only the model file is fetched. No audio and no text is ever sent. The one network call is a plain
GET of the model file (https only, a redirect to anything else is refused, and a file on our own
host is not followed to another host), which is why this file is on the list of changes a maintainer
merges.

A model is trusted only when it was hashed: by `ensure_model` after a download, or once for a file
the user put there. The result is remembered in `<file>.sha256-ok` (size and mtime), so it is not
read again until the file changes. Two Sayso processes downloading at once take turns on
`<file>.lock`.
"""
from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import os
import shutil
import sys
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

REPO = "ggerganov/whisper.cpp"
# The commit the sizes and hashes below were read from. Moving it means re-reading all of them.
REVISION = "5359861c739e955e79d9a303bcbc70fb988958b1"
# Our own host for model files, the speech model's and the Smart clean-up model's.
HOST = "https://models.syahi.sh"
_REPO_FILES = f"https://huggingface.co/{REPO}/resolve/{REVISION}"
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
    url: str       # where it is downloaded from

    @property
    def filename(self) -> str:
        return f"ggml-{self.name}.bin"


MODELS: dict[str, GgmlModel] = {m.name: m for m in (
    GgmlModel("large-v3-turbo-q5_0", 574_041_195,
              "394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2",
              "default: Whisper large-v3-turbo, 5-bit quantised",
              f"{HOST}/ggml-large-v3-turbo-q5_0.bin"),
    GgmlModel("large-v3-turbo", 1_624_555_275,
              "1fc70f774d38eb169993ac391eea357ef47c88757ef72ee5943879b7e8e2bc69",
              "Whisper large-v3-turbo, 16-bit",
              f"{_REPO_FILES}/ggml-large-v3-turbo.bin"),
    GgmlModel("medium-q5_0", 539_212_467,
              "19fea4b380c3a618ec4723c3eef2eb785ffba0d0538cf43f8f235e7b3b34220f",
              "Whisper medium, 5-bit quantised",
              f"{_REPO_FILES}/ggml-medium-q5_0.bin"),
)}
MODEL_NAMES = tuple(MODELS)


class ModelDownloadError(RuntimeError):
    """The model could not be fetched or did not check out. The message has no URL query, no
    path from outside the models folder and nothing the user said. `status` is the HTTP status
    when the server answered with an error (404, 503 ...), else None."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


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


def bundled_models_dir() -> Path | None:
    """The folder of ggml models shipped inside the app (the offline installer), or None.

    Only a frozen app has one: `Sayso.app/Contents/Resources/models`, next to the executable in
    `Contents/MacOS`. A source install never does. The build script puts a model there only after
    checking its SHA256 (see packaging/build_dmg.sh), and the file is sealed at build time by
    the app's code signature. The app uses it as it is: no download and no hash is read at run
    time."""
    if not getattr(sys, "frozen", False):
        return None
    try:
        return Path(sys.executable).resolve().parent.parent / "Resources" / "models"
    except OSError:
        return None


def bundled_model_path(name: str, directory: Path | None = None) -> Path | None:
    """The path of model `name` inside the app, when it is there at its full size."""
    folder = directory if directory is not None else bundled_models_dir()
    if folder is None:
        return None
    path = model_path(name, folder)
    try:
        return path if path.is_file() and path.stat().st_size == get_model(name).size else None
    except OSError:
        return None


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


def sidecar_path(name: str, directory: Path | None = None) -> Path:
    path = model_path(name, directory)
    return path.with_name(path.name + ".sha256-ok")


def _stamp(path: Path) -> dict:
    st = path.stat()
    return {"size": st.st_size, "mtime_ns": st.st_mtime_ns}


def model_verified(name: str, directory: Path | None = None) -> bool:
    """True when the file at its full size is the one `ensure_model` (or an earlier run) hashed
    and found right: the sidecar's size and mtime still match and it names the pinned SHA256. No
    hashing, so it is as cheap as `model_present`."""
    model = get_model(name)
    path = model_path(name, directory)
    try:
        note = json.loads(sidecar_path(name, directory).read_text(encoding="utf-8"))
        return (path.is_file() and note.get("sha256") == model.sha256
                and note.get("size") == model.size and {k: note.get(k) for k in _stamp(path)}
                == _stamp(path))
    except (OSError, ValueError, AttributeError):
        return False


def _remember_verified(name: str, directory: Path | None) -> None:
    note = dict(_stamp(model_path(name, directory)), sha256=get_model(name).sha256)
    side = sidecar_path(name, directory)
    temp = side.with_name(side.name + f".{os.getpid()}.tmp")
    try:
        temp.write_text(json.dumps(note), encoding="utf-8")
        os.replace(temp, side)
    except OSError:
        pass  # only a missed shortcut: the next run hashes again


def verify_model(name: str, directory: Path | None = None,
                 progress: ProgressCallback | None = None) -> bool:
    """Hash the file in place and compare with the pinned SHA256."""
    model = get_model(name)
    path = model_path(name, directory)
    if not path.is_file():
        return False
    report = (lambda n: progress(Progress(name, "verify", n, model.size))) if progress else None
    return _sha256(path, report) == model.sha256


class _HttpsOnlyRedirect(urllib.request.HTTPRedirectHandler):
    """Follow a redirect only to https, and a file of our own host only on that host, so the
    default model never comes from anywhere else. Hugging Face sends a file on to its CDN. A
    redirect to plain http or another scheme would hand the download to anyone on the path."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = urllib.parse.urlparse(newurl)
        if new.scheme.lower() != "https":
            raise ModelDownloadError("the server redirected to a connection that is not https; "
                                     "refused")
        ours = urllib.parse.urlparse(HOST).hostname
        if urllib.parse.urlparse(req.full_url).hostname == ours and new.hostname != ours:
            raise ModelDownloadError("the server redirected to another host; refused")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _https_urlopen(request, timeout=TIMEOUT_S):
    return urllib.request.build_opener(_HttpsOnlyRedirect).open(request, timeout=timeout)


def _open(url: str, offset: int, opener: Callable):
    if not url.lower().startswith("https://"):
        raise ModelDownloadError("the model URL is not https; refused")
    headers = {"User-Agent": "sayso-model-fetch"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    return opener(urllib.request.Request(url, headers=headers), timeout=TIMEOUT_S)


def _why(exc: BaseException) -> str:
    """The error in a few words, keeping an HTTP status: "HTTPError 404", "URLError"."""
    if type(getattr(exc, "reason", None)).__name__ == "SSLCertVerificationError":
        return "the certificate of the server could not be verified"
    code = getattr(exc, "code", None)
    return f"{type(exc).__name__} {code}" if isinstance(code, int) else type(exc).__name__


def _header(response, name: str) -> str | None:
    headers = getattr(response, "headers", None)
    try:
        return headers.get(name) if headers is not None else None
    except Exception:  # noqa: BLE001 - a header we cannot read is a header we do not have
        return None


def fetch_part(url: str, part: Path, size: int, have: int, opener: Callable,
               report: Callable[[str, int], None] | None, what: str, hint: str) -> None:
    """Bring `part` (which holds `have` good bytes) up to at most `size` bytes from `url`. The
    one download loop both models use (`ensure_model` here and in `refine.smart_model`).

    - A resume asks for `bytes=have-`. A 206 must say `Content-Range: bytes have-...`; any other
      start, or none, means the bytes are from somewhere else, so it asks again for the whole
      file. A reply that is not 206 is the whole file: it starts from 0.
    - A `Content-Length`, when the server sends one, must be exactly `size - have`; otherwise
      nothing is written.
    - The moment the bytes written would pass `size`, the download stops and `part` is deleted:
      a server that sends too much never fills the disk.
    - Any other failure becomes a `ModelDownloadError` with the HTTP status kept ("HTTPError
      404"). `hint` (what to do next) is added for a dropped connection or a 5xx, not for a 4xx,
      where running again cannot help. A short file is left for the caller to resume.
    """
    try:
        for _ in range(2):
            response = _open(url, have, opener)
            with response:
                status = getattr(response, "status", 200)
                if have:
                    if status != 206:
                        have = 0  # the server ignored the Range request: this is the whole file
                    elif not (_header(response, "Content-Range") or "").strip().lower() \
                            .startswith(f"bytes {have}-"):
                        have = 0  # a part that does not start where ours ends: ask for all of it
                        continue
                length = (_header(response, "Content-Length") or "").strip()
                if length.isdigit() and int(length) != size - have:
                    raise ModelDownloadError(
                        f"the server sent {what} at the wrong size ({int(length)} bytes, "
                        f"expected {size - have}); nothing new was written, run again")
                too_big = False
                with open(part, "ab" if have else "wb") as out:
                    done = have
                    if report:
                        report("download", done)
                    while block := response.read(CHUNK_BYTES):
                        if done + len(block) > size:
                            too_big = True
                            break
                        out.write(block)
                        done += len(block)
                        if report:
                            report("download", done)
                    out.flush()
                if too_big:
                    part.unlink()
                    raise ModelDownloadError(
                        f"the download of {what} came out larger than expected (more than {size} "
                        f"bytes) and was deleted; run again")
                return
    except ModelDownloadError:
        raise
    except Exception as exc:  # noqa: BLE001 - one clean line, never a traceback with a URL query
        if getattr(exc, "errno", None) == errno.ENOSPC:
            raise ModelDownloadError(f"could not download {what}: no space left on the disk; free "
                                     f"some space, then run again") from None
        code = getattr(exc, "code", None)
        status = code if isinstance(code, int) else None
        if status is not None and 400 <= status < 500:
            # The server answered and said no: running again will not help until the file is
            # there, so no "run again to resume" hint.
            raise ModelDownloadError(f"could not download {what} ({_why(exc)}); the server does "
                                     f"not have the file right now", status=status) from None
        raise ModelDownloadError(f"could not download {what} ({_why(exc)}); {hint}",
                                 status=status) from None


@contextlib.contextmanager
def _locked(path: Path):
    """An exclusive advisory lock on `path` (created if need be) for the duration. Where fcntl is
    missing the lock is skipped. Released when the process ends, whatever happens."""
    try:
        import fcntl
    except ImportError:  # pragma: no cover - not a platform Sayso runs on
        yield
        return
    with open(path, "a+b") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _fsync(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def ensure_model(name: str, directory: Path | None = None,
                 progress: ProgressCallback | None = None, *,
                 opener: Callable | None = None, free_bytes: Callable[[Path], int] | None = None
                 ) -> Path:
    """The path of the model, downloading it first when it is not on disk. Returns at once when
    it is already there and was verified.

    The bytes go to `<file>.part` and the file takes its real name only after the SHA256 matches
    (and the bytes are flushed to disk), so a model that is present is a model that was verified.
    A file already in place that no run of ours verified (one the user copied in) is hashed once
    and remembered in `<file>.sha256-ok`; one that fails is deleted. A `.part` left by an
    interrupted download is resumed with a Range request when the server allows it, else started
    again. Anything larger than the pinned size is corrupt: it is deleted, and a download that
    comes out larger raises. Download and check run under an exclusive lock on `<file>.lock`, so
    two processes cannot write the same `.part`.

    `progress` gets a `Progress` after every megabyte, plus a "verify" report while hashing and a
    final "done". It is called on the thread that called this, so a menu-bar app downloads on a
    worker thread and updates its UI from the callback. `opener` and `free_bytes` are the test
    seams for the network and the disk."""
    model = get_model(name)
    folder = directory if directory is not None else models_dir()
    target = folder / model.filename
    if model_verified(name, folder):
        return target
    folder.mkdir(parents=True, exist_ok=True)
    with _locked(target.with_name(target.name + ".lock")):
        return _ensure_locked(model, folder, target, progress, opener, free_bytes)


def _ensure_locked(model: GgmlModel, folder: Path, target: Path, progress, opener, free) -> Path:
    name = model.name
    report = (lambda phase, n: progress(Progress(name, phase, n, model.size))) if progress else None
    if model_verified(name, folder):  # another process finished while we waited for the lock
        return target
    if target.is_file():
        size = target.stat().st_size
        if size == model.size:
            if _sha256(target, (lambda n: report("verify", n)) if report else None) == model.sha256:
                _remember_verified(name, folder)
                if report:
                    report("done", model.size)
                return target
            target.unlink()
            raise ModelDownloadError(
                f"{target.name} in {folder} failed its SHA256 check and was deleted; run again to "
                f"download it")
        target.unlink()  # a final file of the wrong size is never right (larger is corrupt)
    opener = opener or _https_urlopen
    free = free or (lambda p: shutil.disk_usage(p).free)
    part = target.with_name(target.name + ".part")
    have = part.stat().st_size if part.is_file() else 0
    if have > model.size:
        part.unlink()  # larger than the whole model: corrupt, start again
        have = 0
    need = int((model.size - have) * (1 + DISK_MARGIN))
    if free(folder) < need:
        raise ModelDownloadError(
            f"not enough disk space for {name}: needs about {need // 1_000_000} MB free in "
            f"{folder}")
    if have < model.size:
        fetch_part(model.url, part, model.size, have, opener, report, name,
                   f"run again to resume, or put {model.filename} in {folder} yourself")
    size = part.stat().st_size
    if size > model.size:
        part.unlink()
        raise ModelDownloadError(
            f"the download of {name} came out larger than expected ({size} bytes, expected "
            f"{model.size}) and was deleted; run again")
    if size != model.size:
        # A short file is a cut connection: keep it, the next run resumes from here.
        raise ModelDownloadError(
            f"download of {name} stopped at {size} of {model.size} bytes; run again to resume")
    if _sha256(part, (lambda n: report("verify", n)) if report else None) != model.sha256:
        part.unlink()
        raise ModelDownloadError(f"{name} failed its SHA256 check and was deleted; run again")
    _fsync(part)  # the bytes are on the disk before the file gets its real name
    os.replace(part, target)
    _remember_verified(name, folder)
    if report:
        report("done", model.size)
    return target
