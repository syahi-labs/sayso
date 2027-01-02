# For developers

Run Sayso from source, use it from the command line, and work on it.

- [Install from source](#install-from-source)
- [Command line](#command-line)
- [Tests and checks](#tests-and-checks)
- [The pictures in the docs](#the-pictures-in-the-docs)
- [Stock phrases over silence](#stock-phrases-over-silence)

Start with [AGENTS.md](../AGENTS.md) for a short orientation and the layout of the code. [CONTRIBUTING.md](../CONTRIBUTING.md) has the rules, and says who can send a pull request during the beta. [maintainers.md](maintainers.md) covers merging and releases, and [packaging/README.md](../packaging/README.md) how the app and the installers are built.

## Install from source

You need an Apple Silicon Mac with macOS 14 or later, Python 3.11 or 3.12, and [uv](https://docs.astral.sh/uv/). If your Python comes from python.org, run its `Install Certificates.command` once, or no download works.

    git clone https://github.com/syahi-labs/sayso.git
    cd sayso
    uv sync --extra whispercpp --extra smart

Sayso needs three permissions, and from the terminal they belong to your terminal app. Open System Settings > Privacy & Security. Under Accessibility and Input Monitoring, add the terminal app with the plus button, then restart it. Accessibility is called Device Control and Data Access in macOS 27.0 to 27.2, and System & App Protection Override from macOS 27.3 on. There, choose Override System Protections, not Choose Apps. The Microphone list has no plus button: allow the microphone when macOS asks, the first time you run one of these:

    uv run sayso doctor      # checks permissions and models, and prints a fix for anything missing
    uv run sayso run

To start the menu bar app from the terminal, use `uv run sayso app`.

In rare cases macOS does not let go of the microphone after a recording, and `sayso run` says so. Press Ctrl+C, then start it again. The app has a button for this, [Restart Sayso](guide.md#restart-sayso).

When the microphone was interrupted while you spoke, the line of that dictation has the tag `mic:interrupted`: Sayso ended the recording there, and some of the text may be missing or wrong.

With the `whispercpp` extra, the first run downloads the speech model from `models.syahi.sh`. An install without that extra uses faster-whisper, which downloads its model from Hugging Face. After that download, dictation works with the network off, apart from two cases with faster-whisper that [PRIVACY.md](../PRIVACY.md#local-mode-the-default) describes. The `whispercpp` extra is the fast engine on the Mac GPU and the `smart` extra is what the Polished clean-up runs on.

The speech engine, faster-whisper, pulls in PyAV, whose macOS wheel bundles GPL-licensed FFmpeg codecs. Sayso never calls PyAV for decoding, and the Sayso app does not include it.

From source, Sayso records with the PortAudio of the sounddevice package, unless another one lies in `~/lib` or `/usr/local/lib`. The end of a recording can hang in it, and then no microphone opens until you start Sayso again. The Sayso app has [a PortAudio of its own](../packaging/README.md#portaudio-is-built-here), where this is cured except in one case.

## Command line

Every command works with `uv run sayso` from a source install, or as `Sayso.app/Contents/MacOS/Sayso` from the app.

Commands:

    uv run sayso last                            # copy your last dictation to the clipboard
    uv run sayso once --file clip.wav --print    # transcribe a file, no microphone, no paste
    uv run sayso vocab                           # show your vocabulary and the prompt built from it
    uv run sayso wipe                            # delete your history and recordings
    uv run sayso stats                           # how often you said a dictation again within 30 s; --reset zeroes it
    uv run sayso run --no-history                # write nothing to disk this session
    uv run sayso styles                          # list per-app styles and the app in front now

Options for a single run, such as `--set hotkey.mode=hold`, and every setting are in [Settings](settings.md).

## Tests and checks

    uv sync --extra whispercpp --extra smart
    HOME=$(mktemp -d) uv run pytest -q
    uv run python scripts/check_emdash.py
    uv run python scripts/check_private.py
    uv run python scripts/check_private.py --log

Always run the tests with `HOME` pointing at a temp folder, so they never touch your real settings or history.

## The pictures in the docs

    HOME=$(mktemp -d) uv run python scripts/draw_pictures.py

This draws the pictures in `docs/images` from the app's own code, light and dark, without showing a window or opening the microphone. Run it after a change to the look or the words of the app. It draws everything except the menu bar icons. The app icon comes from `packaging/make_icon.py`.

## Stock phrases over silence

Over silence, a speech model sometimes makes up a stock phrase such as "Thank you." Sayso drops these. This is what it drops, what it keeps, and what it still gets wrong.

A stock phrase over loud non-speech is still not caught, on either backend.

On both local backends a stock phrase that is the whole transcript of a mostly silent clip is blanked, with one narrow exception for a quiet, short "Thank you." that is really said.

It is kept only when all of these hold:

- the phrase is one a person dictates on its own ("thank you", "thanks", "bye", "धन्यवाद", "शुक्रिया"; never a subtitle outro such as "Thanks for watching", a bare "you" or "Sorry, I didn't catch that");
- the clip looks like one short utterance (at most 3 s long and at least 5% of it voiced, counted in 30 ms frames at rms 0.01 or more);
- the clip has voice (3 or more 30 ms frames at rms 0.005 or more in some 150 ms window, half the usual voiced level so quiet speech counts and a lone click does not); and
- the model is sure of it (no-speech probability under 0.6, faster-whisper only, and average logprob at or above -1.1).

One signal is missing: whisper.cpp does not report a no-speech probability, so the stock-phrase check on silence uses the audio test plus a second one (a stock phrase the model was unsure of, over mostly quiet audio).

The known gap: a confident dictated phrase (thank you, thanks, bye, धन्यवाद, शुक्रिया) over a clip of 3 s or less with a breath, a keyboard clack or two close clicks that light 5% of it is kept, because short real speech looks the same.

A stock phrase at the start or end of a longer dictation follows the same rule per segment, so an outro there is always dropped; a short confident "Thank you." segment over the tail of the last word can be kept.

Two accepted limits fall on the safe side, from the 3 s cap: a real closing "Thank you." whose segment the model stretches over a pause longer than 3 s is dropped, and a short, confident "Thank you." alone in a key hold longer than 3 s is blanked when under 10% of the hold is voiced (for example 0.3 s of voice in a 3.5 s hold, or 0.6 s in a hold over 6 s).

A normal "Thank you." (about 0.5 to 0.6 s of voice, 14 to 17% of a 3.5 s hold) still pastes. Say it with the rest of the sentence, or keep the key hold short.
