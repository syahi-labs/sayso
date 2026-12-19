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

## whisper.cpp is not in the app

The `whispercpp` speech backend (`stt.backend = "whispercpp"`, see the main README) is a source-install feature for now. `pywhispercpp` is an optional extra that the build does not install (`uv sync --group build` only), so `Sayso.app` carries faster-whisper alone, and `Sayso doctor` inside the app says so and suggests `stt.backend = whisper`. Bundling it later means adding the extra to the build, listing its libraries (`libwhisper`, `libggml*`, including the Metal one) in `ALLOWED_DYLIB`, and re-running the bundle check and the third-party notices.

## Signing and first launch

Signing is ad hoc only (no Developer ID, no notarisation). Two consequences:

- **First launch.** macOS blocks the app with a message that it cannot be verified. On macOS 15 open System Settings, go to Privacy & Security, scroll to the Security section, and click "Open Anyway" next to the Sayso message, then confirm and sign in with your password or Touch ID. The button only appears after the first blocked attempt, and only for about an hour. Control-click then Open no longer bypasses this on macOS 15.
- **Permissions after an update.** An ad-hoc signature changes with every build, so macOS may treat a new build as a different app and drop its permissions. After installing a new build, if dictation stops, remove Sayso and add it again under Privacy & Security for Microphone, Accessibility and Input Monitoring.

## Checks

`packaging/check_bundle.py` is an allowlist: every dylib must have an expected name, every Mach-O is run through `otool -L` and scanned for codec strings. If a legitimate new library appears, add its name to `ALLOWED_DYLIB` after looking at what it is. CI also runs `Sayso selftest --expect-stub` from inside the built app: it imports faster-whisper and confirms `av` is the stub. The Info.plist version drops pre-release suffixes (0.1.0.dev0 becomes 0.1.0) because macOS only accepts dotted numbers.
