"""The Smart clean-up model file: where it lives and how it is fetched.

Smart is our own LoRA fine-tune of Qwen3-0.6B (Apache-2.0), merged and quantised to one GGUF
(q4_k_m, about 397 MB) that llama.cpp runs on the Mac. This file is the single place that says
which file that is: one pinned URL, one SHA256, one size. The download is built like the speech
model's (`stt.models`): a commit-pinned https URL, https-only redirects, the bytes go to `.part`
and take the real name only after the SHA256 matches, a `.part` is resumed with a Range request,
and two processes take turns on a lock. It shares that file's low-level pieces.

PUBLIC HOSTING PLACEHOLDER. The model is to be published at the Hugging Face repo named by `REPO`.
Until it is, `REVISION` is a marker, not a commit, and `is_published()` is False: nothing is
fetched, and the app says Smart is not available to download yet (a file already in the models
folder, or inside the app, still works). When the repo exists, replace REVISION with the commit
that holds `FILENAME`, then check that the hash and size below still match that commit. Moving the
commit means re-reading both. This is the one edit a release needs.

Only the model file is fetched. No audio and no text is ever sent. The one network call is a plain
GET of that file, which is why this file is on the list of changes a maintainer merges.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Callable

from ..stt import models as _m
from ..stt.models import ModelDownloadError, Progress, ProgressCallback

REPO = "syahi-labs/sayso-smart-qwen3-0.6b"
# PLACEHOLDER. Not a commit. Replace with the 40-hex commit of REPO that holds FILENAME.
REVISION = "REPLACE-WITH-HF-COMMIT-BEFORE-RELEASE"
FILENAME = "sayso-smart-v3-q4_k_m.gguf"
URL_TEMPLATE = "https://huggingface.co/" + REPO + "/resolve/{revision}/{filename}"
# What the file on disk must be. Taken from the v3 q4_k_m export that passed the gate (see
# dictate-notes/sayso/smart/gate-v3.md).
SIZE = 396_704_608
SHA256 = "892fa1cd309d6cb5f9a7def0a42eb35f57fb9f91d674e50be4703db44462f4af"
NAME = "smart-v3-q4_k_m"
LABEL = "Smart clean-up model"

_COMMIT = 40


def is_published() -> bool:
    """True once REVISION is a real commit (40 hex characters), so a download can be tried."""
    return len(REVISION) == _COMMIT and all(c in "0123456789abcdef" for c in REVISION)


def url() -> str:
    return URL_TEMPLATE.format(revision=REVISION, filename=FILENAME)


def model_path(directory: Path | None = None) -> Path:
    return (directory if directory is not None else _m.models_dir()) / FILENAME


def sidecar_path(directory: Path | None = None) -> Path:
    path = model_path(directory)
    return path.with_name(path.name + ".sha256-ok")


def bundled_model_path(directory: Path | None = None) -> Path | None:
    """The model inside the app (`Contents/Resources/models`), when it is there at its full size.
    The offline installer does not carry it yet; this is the hook for the one that will."""
    folder = directory if directory is not None else _m.bundled_models_dir()
    if folder is None:
        return None
    path = model_path(folder)
    try:
        return path if path.is_file() and path.stat().st_size == SIZE else None
    except OSError:
        return None


def model_present(directory: Path | None = None) -> bool:
    """True when the file is there at its full size. Cheap: it only got its final name after its
    hash was checked."""
    path = model_path(directory)
    try:
        return path.is_file() and path.stat().st_size == SIZE
    except OSError:
        return False


def model_verified(directory: Path | None = None) -> bool:
    """True when the file is the one a run of ours hashed and found right (the sidecar's size and
    mtime still match and it names the pinned SHA256). No hashing."""
    import json

    path = model_path(directory)
    try:
        note = json.loads(sidecar_path(directory).read_text(encoding="utf-8"))
        return (path.is_file() and note.get("sha256") == SHA256 and note.get("size") == SIZE
                and {k: note.get(k) for k in _m._stamp(path)} == _m._stamp(path))
    except (OSError, ValueError, AttributeError):
        return False


def usable_path(directory: Path | None = None) -> Path | None:
    """Where to load the model from: inside the app first, else the models folder when it is
    present. None when there is no file. The bundled copy is sealed by the code signature; a
    downloaded one was hashed before it got its name."""
    bundled = bundled_model_path()
    if bundled is not None:
        return bundled
    return model_path(directory) if model_present(directory) else None


def ready_path(directory: Path | None = None) -> Path | None:
    """The file to load, or None. The copy inside the app is trusted (the code signature seals it).
    A file in the models folder must have been hashed: when only its size matches (one the user
    copied in, or a sidecar gone stale) it is hashed here, once, and remembered. Reads the whole
    file in that case, so call it off the main thread. A file that does not hash right is not
    deleted here and not used."""
    bundled = bundled_model_path()
    if bundled is not None:
        return bundled
    if model_verified(directory):
        return model_path(directory)
    if not model_present(directory):
        return None
    if _m._sha256(model_path(directory)) != SHA256:
        return None
    _remember_verified(directory)
    return model_path(directory)


def discard(directory: Path | None = None) -> None:
    """Remove a file in the models folder that does not match the pin, with its sidecar, so a
    fresh download can take its place."""
    for path in (model_path(directory), sidecar_path(directory)):
        try:
            path.unlink()
        except OSError:
            pass


def _remember_verified(directory: Path | None) -> None:
    import json

    note = dict(_m._stamp(model_path(directory)), sha256=SHA256)
    side = sidecar_path(directory)
    temp = side.with_name(side.name + f".{os.getpid()}.tmp")
    try:
        temp.write_text(json.dumps(note), encoding="utf-8")
        os.replace(temp, side)
    except OSError:
        pass  # only a missed shortcut: the next run hashes again


def ensure_model(directory: Path | None = None, progress: ProgressCallback | None = None, *,
                 opener: Callable | None = None, free_bytes: Callable[[Path], int] | None = None
                 ) -> Path:
    """The path of the model, downloading it first when it is not on disk. Same contract as
    `stt.models.ensure_model`: verified before it gets its name, resumable, locked, and `progress`
    gets a `Progress` after every megabyte plus "verify" and "done"."""
    folder = directory if directory is not None else _m.models_dir()
    target = folder / FILENAME
    if model_verified(folder):
        return target
    folder.mkdir(parents=True, exist_ok=True)
    with _m._locked(target.with_name(target.name + ".lock")):
        return _ensure_locked(folder, target, progress, opener, free_bytes)


def _ensure_locked(folder: Path, target: Path, progress, opener, free) -> Path:
    report = (lambda phase, n: progress(Progress(NAME, phase, n, SIZE))) if progress else None
    if model_verified(folder):  # another process finished while we waited for the lock
        return target
    if target.is_file():
        size = target.stat().st_size
        if size == SIZE:
            if _m._sha256(target, (lambda n: report("verify", n)) if report else None) == SHA256:
                _remember_verified(folder)
                if report:
                    report("done", SIZE)
                return target
            target.unlink()
            raise ModelDownloadError(
                f"{target.name} in {folder} failed its SHA256 check and was deleted; run again to "
                f"download it")
        target.unlink()  # a final file of the wrong size is never right
    if not is_published():
        raise ModelDownloadError(
            "the Smart clean-up model is not published yet, so there is nothing to download; put "
            f"{FILENAME} in {folder} yourself, or use Basic")
    opener = opener or _m._https_urlopen
    free = free or (lambda p: shutil.disk_usage(p).free)
    part = target.with_name(target.name + ".part")
    have = part.stat().st_size if part.is_file() else 0
    if have > SIZE:
        part.unlink()
        have = 0
    need = int((SIZE - have) * (1 + _m.DISK_MARGIN))
    if free(folder) < need:
        raise ModelDownloadError(
            f"not enough disk space for the Smart model: needs about {need // 1_000_000} MB free "
            f"in {folder}")
    if have < SIZE:
        try:
            response = _m._open(url(), have, opener)
            with response:
                status = getattr(response, "status", 200)
                if have and status != 206:
                    have = 0  # the server ignored the Range request: start again
                with open(part, "ab" if have else "wb") as out:
                    done = have
                    if report:
                        report("download", done)
                    while block := response.read(_m.CHUNK_BYTES):
                        out.write(block)
                        done += len(block)
                        if report:
                            report("download", done)
                    out.flush()
        except ModelDownloadError:
            raise
        except Exception as exc:  # noqa: BLE001 - one clean line, never a traceback with a URL query
            raise ModelDownloadError(
                f"could not download the Smart model ({type(exc).__name__}); run again to resume, "
                f"or put {FILENAME} in {folder} yourself") from None
    size = part.stat().st_size
    if size > SIZE:
        part.unlink()
        raise ModelDownloadError(
            f"the download of the Smart model came out larger than expected ({size} bytes, "
            f"expected {SIZE}) and was deleted; run again")
    if size != SIZE:
        raise ModelDownloadError(
            f"download of the Smart model stopped at {size} of {SIZE} bytes; run again to resume")
    if _m._sha256(part, (lambda n: report("verify", n)) if report else None) != SHA256:
        part.unlink()
        raise ModelDownloadError("the Smart model failed its SHA256 check and was deleted; run again")
    _m._fsync(part)  # the bytes are on the disk before the file gets its real name
    os.replace(part, target)
    _remember_verified(folder)
    if report:
        report("done", SIZE)
    return target
