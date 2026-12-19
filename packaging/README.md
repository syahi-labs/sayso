# Packaging Sayso.app

Sayso ships as a one-folder PyInstaller app, `Sayso.app`, inside `Sayso.dmg`. The app has no Dock icon (`LSUIElement`), bundle id `sh.syahi.sayso`, and the version in its Info.plist comes from `pyproject.toml`. Double-clicking it runs `sayso run`. Any argument is passed to the normal CLI, so `Sayso.app/Contents/MacOS/Sayso doctor` works like `sayso doctor`.

## Build locally

```
./packaging/build_dmg.sh
```

It needs `uv` and the Xcode command line tools. It builds with PyInstaller (the `build` dependency group), runs the bundle check, signs ad hoc, makes `dist/Sayso.dmg` with an Applications shortcut, and prints the sizes. Build outputs go to `dist/` and `build/`, both gitignored.

Smoke test the result without touching your real config:

```
HOME=$(mktemp -d) dist/Sayso.app/Contents/MacOS/Sayso --help
HOME=$(mktemp -d) dist/Sayso.app/Contents/MacOS/Sayso doctor
```

`doctor` may report a missing model or permissions on a fresh machine. That is expected. Do not start the app on a machine where you do not want it to listen to the microphone.

## Why there is an `av` stand-in

faster-whisper imports PyAV (`import av`) at module level in `faster_whisper/audio.py`. It only uses it to decode audio files. Sayso passes microphone audio as numpy arrays and never decodes a file with it. The real PyAV is about 41 MB and carries FFmpeg libraries built with GPL codecs (libx264, libx265), which we do not want in an Apache-2.0 app.

So the bundle contains `packaging/stubs/av/__init__.py` instead. It lets the import succeed. Any use of `av.<anything>` raises `RuntimeError: audio file decoding is not available in the Sayso app`. The spec excludes the real `av` by name and ships the stub as plain data, so the real package and its dylibs cannot be collected.

`packaging/check_bundle.py` is the guard. It fails the build if the `.app` holds any file from the real PyAV (`av.libs`, `av-*.dist-info`, compiled `av` modules, an `av` folder that is not our stub) or any `libx264`, `libx265` or `libav*` library, and it checks that exactly one stub is present. Run it by hand with `uv run python packaging/check_bundle.py dist/Sayso.app`.

Signing is ad hoc only. Users approve the first launch through System Settings (Open Anyway).
