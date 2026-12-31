# Packaging Sayso.app

Sayso ships as a one-folder PyInstaller app, `Sayso.app`, inside `Sayso.dmg` (model downloaded on first run) and `Sayso-offline.dmg` (model inside). The app has no Dock icon (`LSUIElement`), bundle id `sh.syahi.sayso`, and the version in its Info.plist comes from `pyproject.toml`. Double-clicking it starts the menu bar app (`sayso app`, code in `src/sayso/app`). Any argument is passed to the normal CLI, so `Sayso.app/Contents/MacOS/Sayso doctor` works like `sayso doctor`.

## Build locally

```
uv sync --python /Library/Frameworks/Python.framework/Versions/3.11/bin/python3.11 --group build --extra whispercpp --extra smart
./packaging/build_dmg.sh
```

It needs `uv`, [CMake](https://cmake.org), the Xcode command line tools and Python 3.11 for macOS from https://www.python.org, which the releases use too. Another Python 3.11 works as well, but not the one that uv installs by itself: it keeps your home folder in its settings, and the bundle check stops there. The script builds PortAudio ([why](#portaudio-is-built-here)), then the app with PyInstaller (the `build` dependency group plus the `whispercpp` extra), runs the bundle check, signs ad hoc, makes `dist/Sayso.dmg` with an Applications shortcut and the app icon as its volume icon, and prints the sizes. Build outputs go to `dist/` and `build/`, both gitignored.

Smoke test the result without touching your real config:

```
HOME=$(mktemp -d) dist/Sayso.app/Contents/MacOS/Sayso --help
HOME=$(mktemp -d) dist/Sayso.app/Contents/MacOS/Sayso doctor
```

`doctor` may report a missing model or permissions on a fresh machine. That is expected. Do not start the app on a machine where you do not want it to listen to the microphone.

A machine that builds Sayso has a Python and other tools that most Macs do not have, and an app that quietly uses them works there and nowhere else. `plain_mac.sb` hides them from the app. CI runs all its smoke tests that way, and one more, which lets the app fetch the first megabyte of its speech model:

```
sandbox-exec -f packaging/plain_mac.sb dist/Sayso.app/Contents/MacOS/Sayso --help
./packaging/smoke_download.sh dist/Sayso.app
```

To check the menu bar app's objects without showing anything or asking for any permission:

```
HOME=$(mktemp -d) dist/Sayso.app/Contents/MacOS/Sayso selftest --ui
```

It builds the menu, the five icons, the setup guide window and the Check Setup window, reads (never requests) the permission statuses, and confirms the PyObjC frameworks (AppKit, AVFoundation, ServiceManagement, ApplicationServices, Quartz) are inside the bundle. CI runs it after the build. It cannot tell you how the windows look or whether a permission prompt works: that needs a person at a Mac.

After a build, CI takes `Sayso.dmg` through a person's first minutes, on macOS 15, 26 and 27: `first_run.py` clicks through the setup guide, lets the app download its speech model, presses the shortcut and the keys that once were a problem, pastes, and chooses Quit Sayso. Then it asks macOS's log for errors in the window code: macOS catches those, and nothing is printed. (`Sayso-offline.dmg` does not go through it.) It is meant for GitHub's Macs, because it moves the pointer, presses keys and lets Sayso listen for a moment. A draft release is made only when it passes on macOS 15 and 26. The first run on macOS 27 does not hold it back, because GitHub has few such Macs. Somebody looks at it before Publish.

## Your own version of pynput

pynput is under the LGPL, so you may put a changed version of it into Sayso. `uv run` puts the locked version back unless you tell it not to. In a copy of this repository, run the `uv sync` command from [Build locally](#build-locally). Without the app, `uv sync --extra whispercpp --extra smart` is enough. Then install your version:

```
uv pip install /path/to/your/pynput
```

Run Sayso from source with it, or build the app:

```
uv run --no-sync sayso app
UV_NO_SYNC=1 ./packaging/build_dmg.sh
```

## The menu bar app in the bundle

The menu bar icons are drawn in code at run time (`src/sayso/app/icons.py`). The Info.plist has `NSMicrophoneUsageDescription` (the only usage string macOS reads for what Sayso does: Accessibility and Input Monitoring have none), `LSUIElement`, and `NSSupportsAutomaticTermination` and `NSSupportsSuddenTermination` set to false so macOS does not quit an idle menu bar app. Open at Login uses `SMAppService.mainAppService`, which an ad-hoc signed build may be refused; the app says so and points to System Settings > General > Login Items. An offline build that ships its speech model puts it in a `models` folder inside the bundle (`faster-whisper-<size>/model.bin` or the `ggml-*.bin` file) and the guide then skips the download step.

## The app icon

`packaging/Sayso.icns` is the icon Finder, the DMG window and volume, the first-launch "cannot be verified" dialog, the Privacy & Security lists and the About box show. It is our own art, under the same Apache-2.0 licence as the code: a speech bubble whose voice wave hangs from a Devanagari-style header line (the shirorekha) and ends in a saffron text cursor, on an ink-blue tile. The bars are flat on top, where they join the line, and round only at the bottom, so they read as letters hanging from a shirorekha and nothing pokes above it. No third-party artwork or Apple symbol is used.

It is drawn in code by `packaging/make_icon.py` with CoreGraphics (PyObjC's Quartz, already a dependency of the menu bar app), at every size of a macOS iconset (16, 32, 64, 128, 256, 512 and 1024 px, as the ten `icon_<n>x<n>[@2x].png` slots), and packed with `iconutil`. The tile follows Apple's macOS icon grid: on the 1024 px canvas it is the 824 px rounded square at a 100 px margin, corner radius 185.4 px, with a soft drop shadow (black at 30%, 10 px down, 20 px blur). At 32 px and below the drop shadow and the bubble's shadow copy are left out and the header line, bars and cursor are whole-pixel rectangles laid out by hand (four bars at 32 px, three at 16 px), so they stay sharp. The 1024 px image is also `docs/images/icon-1024.png`, shown at the top of the README.

Both files are committed, so a build needs no drawing step. After changing the art, regenerate them and commit the result:

```
uv run python packaging/make_icon.py                       # writes Sayso.icns and docs/images/icon-1024.png
uv run python packaging/make_icon.py --iconset /tmp/icons  # also keeps every size as a PNG to look at
```

`tests/test_packaging.py` checks that the icns has all ten slots at the right sizes, and on a Mac that every slot matches what the script draws now:

- The images are compared as averages over 8 x 8 pixel blocks, and no block may differ by 16 levels (of 255) or more. Single pixels are not compared, because anti-aliasing may differ between macOS versions. As a stand-in for another version, the tests draw each slot 4x finer and shrink it back; its worst block is 9 levels (at 128 px). A shape changed by one art unit is far over the limit at 1024 px: 243 for the cursor moved, 179 for a bar lengthened, 54 for the header line widened from 3.2 to 3.6 units. Every shape is drawn by the same code at every size, so a moved, resized or reshaped part fails at 1024 even where a smaller slot is too coarse to show it.
- At 16 and 32 px the hand-laid line, bars and cursor have no anti-aliasing, so they are checked pixel for pixel against the `SMALL` table in the script: one pixel added to a bar or the cursor fails. They are left out of the block comparison, which then covers only the tile and the bubble.
- All ten slots are compared one by one, including the two slots that share a size (16@2x and 32, 128@2x and 256, 256@2x and 512), and a wrong image in any one slot fails.
- Not caught: a colour change of under about 16 levels (for example a lighter bubble shadow or a slightly different gradient stop), and leaving out or putting back the two shadows at 16 and 32 px, which is too faint for the block comparison. So regenerate the icon after any edit to `make_icon.py`, whatever the test says.

When the check fails, the message says to run `make_icon.py` and commit both files.

`sayso.spec` passes the icon to PyInstaller, which copies it to `Contents/Resources/Sayso.icns` and names it in `CFBundleIconFile`; `check_bundle.py` fails if the built app does not carry that exact file, or if `Info.plist` is missing, unreadable or does not name it. `build_dmg.sh` also makes it the DMG's volume icon, with `make_dmg` from `packaging/dmg.sh`: `.VolumeIcon.icns` plus the volume's custom-icon flag, set on a briefly mounted writable copy of the image before it is compressed. Whatever fails, `make_dmg` detaches that copy (retrying, then forcing it) and removes its temp folders and any half-written DMG. Three slow, Mac-only tests run it on a stand-in folder: one checks the icon and flag on the result, and two check that a failed step (the flag, or the second temp folder) leaves nothing behind: `HOME=$(mktemp -d) uv run pytest -q -m slow -k dmg tests/test_packaging.py`.

## Why there is an `av` stand-in

faster-whisper imports PyAV (`import av`) at module level in `faster_whisper/audio.py`. It only uses it to decode audio files. Sayso passes microphone audio as numpy arrays and never decodes a file with it. The real PyAV is about 41 MB and carries FFmpeg libraries built with GPL codecs (libx264, libx265), which we do not want in an Apache-2.0 app.

So the bundle contains `packaging/stubs/av/__init__.py` instead. It lets the import succeed. Any use of `av.<anything>` raises `RuntimeError: audio file decoding is not available in the Sayso app`. The spec excludes the real `av` by name and ships the stub as plain data, so the real package and its dylibs cannot be collected.

`packaging/check_bundle.py` is the guard. It fails the build if the `.app` holds any file from the real PyAV (`av.libs`, `av-*.dist-info`, compiled `av` modules, an `av` folder that is not our stub) or any `libx264`, `libx265` or `libav*` library, and it checks that exactly one stub is present. It fails on any Windows library or program too: the sounddevice package holds PortAudio for macOS and for Windows, three of the Windows files contain an SDK under GPL-3.0 or a licence that its maker has to sign, and `sayso.spec` leaves them all out. It also fails if a file in the app is built for a newer macOS than `LSMinimumSystemVersion` in `sayso.spec` says; the front pages, `docs/install.md`, `docs/developers.md` and `AGENTS.md` name the same version. Run it by hand with `uv run --group build python packaging/check_bundle.py dist/Sayso.app` (the build group brings PyInstaller, which the check uses to read the app's packed archives). It also fails if the licence texts (`LICENSE`, `NOTICE`, `THIRD_PARTY_NOTICES.md`, `licenses/`) are missing from `Contents/Resources` or differ from the repository, or if any file, including those packed inside PyInstaller's archives and zips, holds the checkout path or, off GitHub Actions, the builder's home folder.

## whisper.cpp is in the app

The default speech backend (`stt.backend = "auto"`) is whisper.cpp through Metal, with faster-whisper as the fallback when `pywhispercpp` does not import (one log line, and `Sayso doctor` explains it). So the build installs the `whispercpp` extra (`uv run --group build --extra whispercpp`) and the spec ships pywhispercpp and its libraries.

The pywhispercpp wheel puts its compiled module and `libwhisper`, `libggml`, `libggml-base`, `libggml-cpu`, `libggml-blas` and `libggml-metal` at the top of site-packages, not inside the package, so `collect_dynamic_libs` finds none of them. `sayso.spec` lists them from the wheel's file list instead and puts them beside each other, which is where the module looks (`@loader_path`) and where ggml looks for its Metal backend. `libggml-metal` is listed explicitly because PyInstaller's analysis does not see it (otool shows the ggml libraries link it directly). Their MIT notice is in `THIRD_PARTY_NOTICES.md`.

`check_bundle.py` also checks that every `@rpath`, `@loader_path` and `@executable_path` link of every Mach-O resolves to a file inside the bundle (through that file's `LC_RPATH`s and the executable's), and that any other link is in `/usr/lib` or `/System/Library`. It allows those names (and only those: a lookalike such as `libggml-cuda` fails) and `--require-whispercpp` fails the build if any of them is missing. `Sayso selftest --expect-whispercpp` imports pywhispercpp inside the frozen app and reports whether the Metal library is there. It loads no model and starts no GPU work.

<a name="llamacpp-is-in-the-app-smart-clean-up"></a>

## llama.cpp is in the app (Polished clean-up)

The Polished clean-up runs a 0.6B model with llama-cpp-python. PyPI carries only its source archive (it needs cmake and a compiler), so the build installs the prebuilt Apple Silicon Metal wheel from the project's own wheel index (`[[tool.uv.index]]` in `pyproject.toml`, extra `smart`); `uv.lock` pins the wheel's SHA256, so the build is the same every time and nothing is fetched when the app runs. To build it yourself instead: `CMAKE_ARGS="-DGGML_METAL=on" uv pip install llama-cpp-python==0.3.38 --no-binary llama-cpp-python`.

The wheel carries its own ggml in `llama_cpp/lib`, a different version from the one inside pywhispercpp (file names `libggml*.1.dylib` against `libggml*.0.13.1.dylib`), so the two do not share a file. Both load in one process: the probe for this change loaded whisper.cpp and llama.cpp in either order, ran a transcription of a short tone and a generation, and neither disturbed the other. `sayso.spec` ships the libraries into `llama_cpp/lib` (the plain and `.1` names; the wheel's third copy, `.1.0.0`, is left out), which is where the Python wrapper looks.

`check_bundle.py --require-llama` allows `libllama`, `libmtmd` and the ggml names, requires libllama and the ggml CPU, base and Metal libraries inside a `llama_cpp` folder, and, for every Mach-O in the app, requires each `@rpath`, `@loader_path` and `@executable_path` link to resolve to a file inside the bundle (system libraries under `/usr/lib` and `/System` are fine; a Homebrew path fails). `Sayso selftest --expect-llama` imports llama-cpp-python in the frozen app and confirms GPU offload (Metal) is built in. It loads no model and generates nothing. The model file itself is not in the app: it is downloaded on first use, or put in `Contents/Resources/models` by a later offline installer (the app looks there first).

### The llama-cpp-python wheel: where it comes from, and what to check at a release

The Metal wheel is a prebuilt binary from an individual's GitHub release, not from PyPI, so it is pinned on first fetch and then trusted by its hash:

- Source: `https://github.com/abetlen/llama-cpp-python/releases/download/v0.3.38-metal/llama_cpp_python-0.3.38-py3-none-macosx_11_0_arm64.whl` (listed on the index `https://abetlen.github.io/llama-cpp-python/whl/metal`).
- SHA256: `268bc30ee8eac4f8256b2702654436d968807529225d8c64f55e63a96208e62b` (the value in `uv.lock`).

Release checklist item (also: both model files must be on the host before a tag is built: the speech model at `https://models.syahi.sh/ggml-large-v3-turbo-q5_0.bin`, matching the size and SHA256 pinned in `src/sayso/stt/models.py`, and the Polished clean-up model at `https://models.syahi.sh/sayso-smart-v3-q4_k_m.gguf`, matching those pinned in `src/sayso/refine/smart_model.py`): rebuild the wheel from the pinned source archive on PyPI (`CMAKE_ARGS="-DGGML_METAL=on" uv pip install llama-cpp-python==0.3.38 --no-binary llama-cpp-python`) and compare it with the prebuilt one: same file list, same `libllama` and `libggml*` names and versions, and a `selftest --expect-llama` pass. The two will not be byte-identical, so a difference in content is the thing to look for, not in hashes. If they disagree, build from source and ship that.

The libraries inside it (llama.cpp and ggml) are not updated by a normal dependency bump of anything else. A security fix in ggml or llama.cpp reaches Sayso only when someone raises the pin in `pyproject.toml`, re-locks and repeats the check above. Watch the llama.cpp and ggml advisories; this is a manual step.

## PortAudio is built here

Sayso records through PortAudio, a library that comes with the sounddevice package. In its newest release, 19.7.0 from 2021, the end of a recording can hang for good: the thread that stops the microphone and macOS's sound thread wait for each other. After that no microphone opens until Sayso is started again ([#170](https://github.com/syahi-labs/sayso/issues/170)). PortAudio's makers cured it in October 2026 ([their pull request 1175](https://github.com/PortAudio/portaudio/pull/1175)), but neither PortAudio nor sounddevice has a release with the cure.

So the app gets its own copy. `build_dmg.sh` calls `portaudio/build.sh`, which

- downloads the source of 19.7.0 from PortAudio's server and checks its SHA256,
- applies `portaudio/stop-hang.patch`, the lines of that pull request and nothing else, and checks the SHA256 of the two files it changes,
- builds `libportaudio.dylib` like [the makers of sounddevice](https://github.com/spatialaudio/portaudio-binaries), for Apple Silicon and macOS 14.

A failure stops the build, and nothing is cached. `sayso.spec` puts ours where the library of the sounddevice package would be, and `entry.py` has sounddevice take this one, also when another PortAudio is on the Mac.

`Sayso doctor` shows in the line `sound_library` which one is in use. Ours says `revision 147dd72+sayso.1175`: the commit of 19.7.0, and the number of the pull request. The one in the sounddevice package says `revision unknown`. `check_bundle.py` refuses an app with any other than ours, and CI asks both apps which one they load.

Sayso run from source uses the one in the package, or another that lies in `~/lib` or `/usr/local/lib`: sounddevice looks there first. The app takes no other than its own, with one exception. When `DYLD_LIBRARY_PATH` is set, macOS takes a library from there first, as for any program that is signed the way Sayso is.

The cure leaves one place: when macOS refuses the sound for a moment, PortAudio's sound thread stops the microphone itself, and that can still hang.

**When a new sounddevice comes out**, a test stops the update of `uv.lock`, because the app must not go on with an old PortAudio unnoticed. See whether the new package has the cure:

```
grep -c PortAudio.CoreAudio.startStop .venv/lib/python3.1*/site-packages/_sounddevice_data/portaudio-binaries/libportaudio.dylib
```

If this prints 0, it has not. Then ask the file which PortAudio it is:

```
grep -a -o "PortAudio V[0-9.]*" .venv/lib/python3.1*/site-packages/_sounddevice_data/portaudio-binaries/libportaudio.dylib
```

If it is still 19.7.0, write the new version of sounddevice into `tests/test_portaudio.py` and `THIRD_PARTY_NOTICES.md`. If it is a newer one, look in its source, because the cure may be in there under another name. If it isn't, `portaudio/build.sh` needs that version: its address, the three check sums, `REVISION`, and a patch that fits.

Once the package has the cure, all of this can go. Delete `packaging/portaudio` and `tests/test_portaudio.py`. The build then needs no CMake, which the top of this page and `docs/maintainers.md` ask for. What else belongs to it is in the files that this names:

```
git grep -l -e packaging/portaudio -e portaudio-is-built-here -e sayso.1175
```

Two things stay. The lines about PortAudio in `entry.py` keep the app from taking an older one that is on the Mac, and `sayso doctor` needs `sound_library` in `doctor.py`.

## Two installers

`build_dmg.sh` always makes `dist/Sayso.dmg` (about 68 MB). The app inside downloads the speech model once on first run, from `models.syahi.sh`, and checks it against the pinned SHA256 of the official whisper.cpp file before using it. The offline build downloads it from the same address.

With `OFFLINE_MODEL_DIR` set to a folder, it also makes `dist/Sayso-offline.dmg` (about 609 MB):

```
OFFLINE_MODEL_DIR=$HOME/ggml-model ./packaging/build_dmg.sh
```

`packaging/fetch_model.py` downloads the model into that folder if it is missing, then hashes the whole file against the pinned SHA256 and fails on a mismatch. The build runs it twice, the second time on its own right before the copy. The model goes to `Sayso.app/Contents/Resources/models/` in a second copy of the app (`dist/offline/Sayso.app`), which is then signed. The file is sealed at build time by the code signature. The app finds it there before it tries any download and uses it as it is. `Sayso selftest --expect-bundled-model` checks that the file is inside the app. Do not pass `OFFLINE_MODEL_DIR` on a machine that should not download 574 MB.

CI (`build.yml`) builds both on a macOS runner, caches the model (a speed-up only, since the hash is checked whatever the cache holds), uploads both as artifacts, and on a `v*` tag attaches both to the DRAFT release.

## Signing and first launch

Signing is ad hoc only (no Developer ID, no notarisation). Two consequences:

- **First launch.** macOS blocks the app with a message that it cannot be verified. On macOS 15 open System Settings, go to Privacy & Security, scroll to the Security section, and click "Open Anyway" next to the Sayso message, then confirm, with your finger if macOS asks for Touch ID ([why](../docs/install.md#4-open-anyway)). The button only appears after the first blocked attempt, and only for about an hour. Control-click then Open no longer bypasses this on macOS 15.
- **Permissions after an update.** An ad-hoc signature changes with every build, so macOS may treat a new build as a different app and drop its permissions. After installing a new build, if dictation stops, open Privacy & Security. For Microphone, turn Sayso off and on again, or run `tccutil reset Microphone sh.syahi.sayso` (that pane has no plus or minus button). For Accessibility and Input Monitoring, remove Sayso with the minus button and add it again with the plus button. Accessibility is called Device Control and Data Access in macOS 27.0 to 27.2, and System & App Protection Override from macOS 27.3 on. There, choose Override System Protections, not Choose Apps.

## Checks

`packaging/check_bundle.py` is an allowlist: every dylib must have an expected name, every Mach-O is run through `otool -L` and scanned for codec strings. If a legitimate new library appears, look at what it is and what its licence asks for, write its notice into `THIRD_PARTY_NOTICES.md`, and add it to `LIBRARIES` with a few words of that notice (a test looks them up). GNU readline (GPL-3.0) stays out. When all is well, the check prints the shared libraries in the app. CI also runs `Sayso selftest --expect-stub --expect-whispercpp` from inside the built app: it imports faster-whisper, confirms `av` is the stub, and confirms pywhispercpp imports with its Metal library. The Info.plist version drops pre-release suffixes (0.1.0.dev0 becomes 0.1.0) because macOS only accepts dotted numbers.

## Release checklist (real Mac)

Before a release is published, on an Apple Silicon Mac, from the draft release (not a local build):

- Install `Sayso-offline.dmg` and dictate in a few apps with the network off. The model must load from inside the app with no download.
- Speak about a minute of fluent Hindi without a long pause. No sentence comes twice, none is missing, and the text is there in seconds. Then speak a list of ten lines that end alike (`रसोई का काम पूरा हो गया है`, `छत का काम पूरा हो गया है`, ...): every line is there. (Hindi fills the speech engine's page, English does not: see `MAX_READING_TOKENS` in `src/sayso/stt/whispercpp.py`.)
- `Sayso doctor` says `bundled in the app` for the model and Metal in use after the first dictation (`whispercpp_metal` ok).
- With Reduce Motion off, rest the mouse on the small bar at the bottom of the screen: it grows once, stays still, and is small again when the mouse has left. The same while Sayso listens, where the Cancel button comes and goes with the mouse. Then drag the bar to one side of the screen and look once more.
- The start-up log shows no second load of `ggml-base` (no duplicate ggml backend loading).
- Install `Sayso.dmg` on a clean account: first run downloads the model once, checks its SHA256, and dictation works.
- On that account, allow Input Monitoring in the setup guide and let macOS quit and reopen Sayso. The guide opens again at the next step.
- After that restart, all of this in one run of the app, without quitting it in between: finish the setup guide and dictate into its Try it page; open the Sayso window and dictate into another app; press Caps Lock twice with the Sayso window in front; dictate once more. macOS is stricter with an app from the moment one of its windows has had the keyboard, and has ended Sayso at such steps. The tests do not see that.
- Do the setup once more on a Mac with macOS 27.3 or later that never had Sayso. The guide leads to the right list, Sayso can be added there with the plus button, the buttons have the names that the guide uses, and a dictation lands in another app. Then remove Sayso from the list and add it with Choose Apps: the guide and the menu say that it needs full access, and a dictation stays on the clipboard. Give it full access again and look whether the running Sayso notices. If you can, also allow Sayso on a Mac before that Mac is updated to 27.3, once from macOS 26: it still pastes after the update.
- In History, choose Transcribe Again on a dictation of a minute or more, and press the key while the button says Transcribing…: recording starts at once, the dictation is pasted as soon as any other, and History says that it stopped. Then choose it again and let it finish: the new text is at the top, nothing is pasted, and the clipboard is as it was.
- With a Bluetooth headset as the microphone, dictate ten times with about four seconds in between. Every press records, and the message that macOS did not let go of the microphone never comes. A headset can take longer to let go of its microphone than a MacBook, and the tests do not know how long.
- Hold right Option and press a volume key, once short and once for a second: Sayso may begin to listen, start sound included, and stops by itself when the volume key goes down. Nothing is transcribed or pasted, and the microphone is off again (macOS may open its Sound settings). Then choose another shortcut in Settings, quit and reopen Sayso, and dictate with it.
- The DMGs run only on Apple Silicon (built on a `macos-15` arm64 runner with arm64 Python and wheels). A source install does not work on an Intel Mac either: the locked onnxruntime has no build for it.
- A source install without the extras (`uv sync`) falls back to faster-whisper with the one-line log and a `stt_fallback` warning in `doctor`.
- Measure both DMGs from the release build and update README.md, README.hi.md, docs/install.md and packaging/README.md together.
- Draw the pictures again (`scripts/draw_pictures.py`) so they show the words of the release. Take the ones it cannot draw on a real Mac from the release build, light and dark: the menu, the dmg window, the blocked first open and Open Anyway. Their places are marked in docs/install.md.
- The "latest release" links in README.md, README.hi.md and docs/install.md work only once a release is published; check them after publishing.
