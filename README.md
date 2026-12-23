# Syahi Sayso

<img src="docs/images/icon-1024.png" alt="The Sayso app icon: a white speech bubble on an ink-blue tile, with a voice wave hanging from a Devanagari-style header line and a saffron text cursor" width="128">

Hold a key, speak in English, Hindi or a mix of both, and your words appear at the cursor in any Mac app.

Hindi comes out in Devanagari, or in Roman script the way you text it, if you choose. English stays in Latin letters. By default your voice never leaves your Mac.

Status: early beta, version 0.1.0.dev0.

## Download

Get the installer from the [latest release](https://github.com/syahi-labs/sayso/releases/latest). There are two.

| File | Size | Pick it when |
| --- | --- | --- |
| `Sayso.dmg` | about 65 MB | You are online. Sayso downloads its speech model (574 MB) once, the first time you set it up. |
| `Sayso-offline.dmg` | about 605 MB | You want no download at all. The speech model is already inside the app. |

Open the dmg and drag Sayso to Applications. The app needs macOS 13 or later. The installers run only on Apple Silicon Macs (M1 or later). On an Intel Mac, install from source with plain `uv sync` (see [Install from source](#install-from-source)); it then uses faster-whisper on the CPU. See [docs/install.md](docs/install.md) for every step, Intel Macs and how to uninstall.

For a newer version later, choose Open Download Page in Sayso's menu. It opens the download page in your browser. Sayso does not look for new versions by itself.

## First launch

Apple has not checked Sayso (it is not "notarised" yet), so macOS blocks it the first time. You allow it once in System Settings > Privacy & Security with the Open Anyway button. [docs/install.md](docs/install.md) shows each step.

After that, a short guide opens. It asks for the three things macOS wants you to allow (Microphone, Accessibility, Input Monitoring), downloads the speech model if it is not already there, checks that macOS does not use the Fn (Globe) key for something else, asks how Hindi words should look (Devanagari or Roman script), and lets you try a dictation.

## Use it

| Gesture | What happens |
| --- | --- |
| Hold Fn (the Globe key) | Records while you hold. Let go, and the text is pasted. |
| Tap Fn | Starts a hands-free recording. Tap again to stop and paste. |
| Esc | Cancels the recording. The audio is thrown away. |

On a keyboard without Fn, use the right Option key the same way.

If the Globe key also opens the emoji picker, go to System Settings > Keyboard and set "Press Globe key to" to "Do Nothing".

Sayso has no Dock icon. It lives in the menu bar as a small microphone.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/icons-dark.png">
  <img alt="The five menu bar icons, left to right: outline, solid with sound arcs, outline with three dots, outline with a dot at its top right, outline with a line through it" src="docs/images/icons-light.png" width="390">
</picture>

- Outline: ready. Hold the key to talk.
- Solid with sound arcs: listening.
- Three dots: transcribing.
- A dot at the top right: setup is not finished. Open the menu and choose Finish Setup.
- A line through it: something needs you. Open the menu and it says what.

A soft sound plays when recording starts and another when it stops. A dictation that heard no speech makes no sound, and the menu says "No speech detected". The sounds play at your Mac's alert volume; turn them off with Sound Effects in the menu. If "Play user interface sound effects" is off in System Settings > Sound, Sayso's sounds are off too.

The menu also pastes or copies your last dictation again (Paste Last Transcript, Copy Last Transcript), lets you pick the clean-up tier, says where speech runs, and has Open at Login, Sound Effects, Check Setup, the Setup Guide, Settings… (Command-Comma), About Sayso, Open Download Page and Quit Sayso (Command-Q).

### The recording bar

A small dark bar sits at the bottom of the screen the pointer is on, just above the Dock. At rest it is a thin sliver; point at it to see the shortcut. While you dictate it grows and shows:

- Listening: bars that follow your voice, so a silent microphone shows at once, and a timer. Point at it for a cancel button (×).
- Hands-free mode: the same, with × to cancel and Done to finish.
- Transcribing…, then where the text went and the number of words, for example "Pasted in Mail" and "12 words", and it shrinks back. It says only Pasted when Sayso is not sure which app got the text (you changed apps in that moment, for example, or the app did not say which field has the focus), or when the name is too long for the bar. When clean-up changed your words, this stays a little longer with a Use Original button (see [Use Original](#use-original)). A change to capital letters, punctuation such as the end mark, or extra spaces alone does not count (a number's point, minus or percent sign does, and so does a full stop right before a word, as in `.env`); the Use Original shortcut still puts such an original back.
- No speech detected, when it heard only silence, or Nothing pasted, when it heard only filler words or was too unsure of what it heard to paste it.
- Copied. Press Command-V to paste, when no text field had the focus. The dictation stays on the clipboard.
- No original to use, Original already in place, or Could not use the original, for a moment after a [Use Original](#use-original) that had nothing to do or failed.
- A problem, such as No microphone found, with one Fix… button.

Click the resting bar to start hands-free mode. Esc or × cancels, Done or the shortcut finishes. Drag the bar to the left or right of the bottom edge, or back to the centre, and Sayso remembers where. The bar never takes the keyboard focus from the app you are typing in, and it stays out of apps in full screen. With Reduce Motion on (System Settings > Accessibility > Display), the bars stand still. VoiceOver reads out each change once the microphone has closed (Transcribing…, Pasted, a problem), never while it is listening, so it is not recorded; the bar's buttons are in its Actions.

To hide it, right-click the resting bar and choose Hide for 1 Hour (it still appears while you dictate), or, under Recording bar and sound effects in the Settings page of the Sayso window, choose Only While Dictating or Off. Off removes it completely. The setting is `recording_bar.show` (`always`, `while_dictating` or `off`) in the settings file, where the bar's place is `recording_bar.position` (`centre`, `left` or `right`). Set `recording_bar.hide_from_screen_sharing = true` to leave it out of screen sharing and screen recordings. The bar reads the microphone level only to draw it: the level is worked out on this Mac and never saved.

### Use Original

When clean-up changed your words, you can have them back as you said them. Press Control-Command-Z, or click Use Original on the recording bar right after the paste. Sayso knows where its paste ended: right before every paste it already asks Accessibility where the selection in the field begins, and the paste ends there plus its own length. It first checks, through Accessibility, that the insertion point is exactly there, with the text it just pasted right before it and nothing selected, in the same field of the same app, and that the paste was less than a minute ago (time the Mac spends asleep counts). Only then does it select that text, check once more that the same field has it selected, and paste the original over it. If anything has changed (you typed, clicked somewhere else, even just after the same words earlier in the text, or moved to another app), Sayso changes nothing in the app: the original goes on the clipboard and Sayso says "Copied. Press Command-V to paste." In a terminal (Terminal, iTerm2, Warp, Ghostty and the like) it always copies, because there a paste goes in at the prompt instead of replacing anything. It also only copies when it could not tell where the selection began, for example with `inject.detect_text_field = false`, which turns that question off. It never removes text by sending Delete or Backspace, and it never reads a field that macOS reports as a password field. When there is nothing to use (no original, or it is already in place), or it could not be used, the recording bar says so for a moment.

History has it too: click Show Original on a dictation, then Use Original under the original. For your last paste it works as above; for any other dictation it copies the original, the way Copy does. A dictation that wrote its Hindi words in Roman script gets its original back in Roman script too: see [Hindi words: Devanagari or Roman script](#hindi-words-devanagari-or-roman-script).

Control-Command-Z is not in Apple's list of Mac keyboard shortcuts. Command-Z is Undo and Shift-Command-Z is Redo, and the Control key keeps this one apart from both. Sayso registers the shortcut with macOS for itself, which needs no permission, and only while it is ready to dictate. While Sayso is ready, Control-Command-Z goes to Sayso in every app: an app's own Control-Command-Z, in its menus or set under App Shortcuts in System Settings, stops working, and Sayso cannot tell. If an app you use has its own Control-Command-Z, choose Control-Shift-Command-Z or Off. Change it or turn it off under Use Original shortcut on the Settings page of the Sayso window, or with `hotkey.use_original` in the settings file (for example `"<ctrl>+<shift>+<cmd>+z"`, or `""` for none). A change applies at once. If another app has already registered the same shortcut for itself, Sayso leaves it to that app and the Settings page says so. A setting Sayso cannot use, or one that is also your dictation shortcut, only leaves Use Original without a shortcut, and the Settings page says why; dictation works as before. The shortcut is part of the menu bar app; `sayso run` has none and does not read the setting.

### The Sayso window

Choose Settings… in the menu (Command-Comma), or open Sayso again from Finder or Spotlight while it runs, and the Sayso window opens. It is a normal Mac window: resize it and move it, and it opens the same size and in the same place next time. Command-1 to Command-4 switch between its four pages.

- **History.** This week's numbers (words, time saved and dictations, all counted on this Mac from your history file), a search box, and your dictations grouped by day. Each one has Copy, Paste (Sayso steps back so the text goes to the app you were in), Show Original (the words before clean-up, when the history has them, with [Use Original](#use-original) under them) and Delete. When clean-up took words out, a line under the text names up to five of them, for example "Clean-up removed: um, matlab"; when it changed words, the line says "Clean-up changed some words". Punctuation, capital letters, Roman script and names spelled your way from the Dictionary do not count as changes. Time saved is the time typing the words would take at 40 words a minute, less the time you spent speaking them. With history off the page says so and shows nothing else.
- **Dictionary.** The words and names in your [custom vocabulary](#custom-vocabulary). Type one and press Add: Sayso uses it from your next dictation, with no restart and no file to edit. Remove takes one away, and Remove All Words… takes away every word listed (it asks first). The starter words Sayso puts in a new file are not listed and stay.
- **Styles.** Hindi words in: Roman script, like you text (kal milte hain), or Devanagari (कल मिलते हैं, the default); see [Hindi words: Devanagari or Roman script](#hindi-words-devanagari-or-roman-script). Then the clean-up strength and the [per-app styles](#per-app-styles) you have set, each under the app's name (point at a name to see its bundle id). Off, Light and Polished: Off runs no clean-up at all (`refine.strength = "off"`, with your tier kept for when you turn it back on), Light is Basic, and Polished is Smart (it downloads Smart once if needed) or keeps [your own server](#clean-up-on-your-own-server). Choosing a tier in the menu turns clean-up back on.
- **Settings.** The shortcut key and how it works, the Use Original shortcut, where speech runs (On This Mac, or Your Server… with its address), Transcribe while talking (off by default, see [Backends](#backends)), the Smart clean-up download (not offered while your own server does the clean-up), the recording bar and sound effects, Open at Login, how long history is kept, Delete All History… (it asks first) and Open Settings Folder. The line at the bottom of the sidebar says where your audio and text go: it names every server in use now or after the next start, so it changes when you choose a server and keeps naming the old one until Sayso is reopened.

Every change is written to `~/.config/sayso/config.toml` at once, keeping your comments and the way you typed each setting. Clean-up, how Hindi words are written, the recording bar, sound effects, the Use Original shortcut, the Dictionary and history (off, or how long it is kept) apply at once: History Off stops saving dictations, and counting them in `sayso stats`, from the next one. Transcribe while talking applies from your next dictation. The shortcut and where speech runs are read when Sayso starts, and the window says "Quit and reopen Sayso to use this." until the Sayso that runs uses them. A server address set in the settings file is kept as it is when you choose it again in the window, even one the window would not accept as new (a plain `http` address on your network, say). If the settings file has a mistake, the Styles and Settings pages say so and offer only Open Settings Folder until it is fixed. If the file can no longer be read while Sayso is running (a quote or a bracket is missing, or a section is there twice), your next change to it here or in the menu is not saved: Sayso says so and leaves the file as it was. A misspelled setting or a wrong value shows only at the next start.

## Clean-up: two tiers

After speech becomes text, Sayso tidies it. You pick how much in the menu, under Clean-up.

- **Basic** (the default). Built in, no download. It removes filler sounds like "um" and "uh", fixes spacing and punctuation, and capitalises the start of a sentence. It never adds, drops or reorders a word.
- **Smart** (optional). Our own small model, about 400 MB, that runs on your Mac. The first time you choose Smart, Sayso downloads it once from `models.syahi.sh` and checks it against a pinned SHA256 before using it. The menu shows the progress and has a Cancel row. After that it works offline. It also removes fillers that Basic cannot tell from real words, and can add a missing question mark. It needs an Apple Silicon Mac. If it ever changes your words, Sayso pastes the Basic clean-up of what you said instead.

If you run a language model server yourself, the settings file can send the text there instead: see [Clean-up on your own server](#clean-up-on-your-own-server).

More in [Clean-up](#clean-up).

### A different style for each app

You can tell Sayso to clean up differently in different apps, for example more formally in your mail app. Each style is one of `clean`, `hindi`, `english` or `formal`, set per app in `~/.config/sayso/config.toml`. Run `sayso styles` to see your table and the app in front now; it records nothing. Styles change the text only with clean-up on [your own server](#clean-up-on-your-own-server) (or a remote speech server that cleans up text). Sayso looks at which app is in front once, when you start speaking, only to pick the style, and it never stores or sends which app it was. The setup is under [Per-app styles](#per-app-styles).

## Privacy

In local mode, which is the default, your audio and text stay on this Mac. The microphone is open only while you dictate: it opens when you press the key and closes when the dictation ends (about 200 ms after you let go), so between dictations nothing is captured and the macOS microphone indicator is off. There is no analytics, no crash report and no update check. Downloading a model sends no audio and no text. Your dictation history is a plain file on your Mac that you can turn off or wipe. The details, including what the optional backends send, are in [PRIVACY.md](PRIVACY.md).

## What it does

- Works in any app. Sayso pastes the text where your cursor is, then puts your previous clipboard back. If no text field has the focus, the text stays on the clipboard and the menu says "Copied. Press Command-V to paste."
- Handles Hinglish. A sentence that mixes Hindi and English keeps each word in its own script, or, if you choose, comes out the way you would text it: Hindi words in Roman letters, English words in English.
- Runs on your Mac by default. Speech is turned into text on your machine with an open speech model. No account, no key, no server.
- Guards against bad output. Sayso catches a sentence the speech model said twice, a stock phrase it made up over silence, and a clean-up step that would drop, add or reorder words. When a guard trips, you get the plain transcript, not a made-up one.
- Takes hints from you. A short vocabulary file gives the speech model your names and terms, and can say which wrong spellings of a name Sayso should put right.

On Apple Silicon, Sayso runs whisper.cpp on the Mac GPU through Metal, which is fast. The app includes it. On an Intel Mac, or from source without the `whispercpp` extra, it falls back to faster-whisper on the CPU, which is much slower. `sayso doctor` says which engine is in use and why.

## Install from source

You need a Mac, Python 3.11 or 3.12, and [uv](https://docs.astral.sh/uv/).

    git clone https://github.com/syahi-labs/sayso.git
    cd sayso
    uv sync --extra whispercpp --extra smart    # on an Intel Mac: plain `uv sync`
    uv run sayso doctor      # checks permissions and models, and prints a fix for anything missing
    uv run sayso run

Open System Settings > Privacy & Security. Under Microphone, Accessibility and Input Monitoring, add the terminal app you run Sayso from. Then restart that terminal app.

The first run downloads the speech model from Hugging Face. After that, dictation works with the network off, apart from two cases with faster-whisper that [PRIVACY.md](PRIVACY.md) describes. The `whispercpp` extra is the fast engine on the Mac GPU and the `smart` extra is the Smart clean-up tier; both need Apple Silicon.

The speech engine, faster-whisper, pulls in PyAV, whose macOS wheel bundles GPL-licensed FFmpeg codecs. Sayso never calls PyAV for decoding, and the Sayso app does not include it.

## The menu bar app

You can also start it from a terminal with `uv run sayso app`. The menu has Paste Last Transcript and Copy Last Transcript (from your history, or with history off, the last dictation since Sayso started), the clean-up tier (Basic or Smart, or a line that says clean-up runs on your own server), where speech runs, Open at Login, Sound Effects (it writes `audio.sound_effects` in the settings file), Check Setup (it does not touch the microphone unless you click Test Microphone), the Setup Guide, Settings… (Command-Comma, it opens [the Sayso window](#the-sayso-window), where the recording bar setting and Open Settings Folder now live), About Sayso, Open Download Page (it opens the latest release in your browser) and Quit Sayso (Command-Q). When something goes wrong the menu says so in plain words and offers the fix. How often you said a dictation again is in `sayso stats`, not the menu.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/report-problems-dark.png">
  <img alt="The Check Setup window listing what needs attention: microphone, Accessibility and Secure Keyboard Entry" src="docs/images/report-problems-light.png" width="480">
</picture>

### Permissions after an update

Sayso is not signed with a paid Apple developer certificate yet. macOS ties each permission to the app's signature, and an unsigned app gets a new signature with every build, so after you install an update macOS may treat it as a different app and forget what you allowed. If dictation stops after an update, open System Settings > Privacy & Security. For Microphone, turn Sayso off and on again in the list, or run `tccutil reset Microphone sh.syahi.sayso` in Terminal. For Accessibility and Input Monitoring, remove Sayso with the minus button and add it again with the plus button. Then choose Setup Guide from the menu to check each step. The first time you open an unsigned build, see [docs/install.md](docs/install.md) for the "Open Anyway" step.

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

Settings live in `~/.config/sayso/config.toml`. Every key and its default is in `src/sayso/config.py`. Type a setting under its section (`enabled = false` under `[history]`, which the starter file has). If the file does not have that section, you can also type it on one line above the first section, the way it is named here: `hotkey.mode = "hold"`. Use one way per section: with both, Sayso cannot read the file. Override one key for a single run with `--set`, for example `--set hotkey.mode=hold`.

## Backends

Sayso has three ways to turn speech into text.

- **Automatic (the default).** `stt.backend = "auto"`. whisper.cpp on the Mac GPU on Apple Silicon, and faster-whisper on the CPU on an Intel Mac or when pywhispercpp does not import. The fallback is logged once and `sayso doctor` explains it. Your audio stays on this Mac either way.
- **Local on the CPU.** `stt.backend = "whisper"`. faster-whisper always. Your audio stays on this Mac.
- **Local on the Mac GPU.** `stt.backend = "whispercpp"`. whisper.cpp always, through Metal on Apple Silicon, and its default model is 574 MB. Your audio stays on this Mac. The Sayso app already includes it; from source, install the extra first:

      uv sync --extra whispercpp
      uv run sayso run --set stt.backend=whispercpp

  The first run downloads the model from the official whisper.cpp repository on Hugging Face (only the model file; no audio or text is sent) and checks it against a pinned SHA256 before using it. Models are kept in `~/Library/Application Support/Sayso/models`; change that with `stt.whispercpp_models_dir` or the `SAYSO_MODELS_DIR` environment variable. `stt.whispercpp_model` picks `large-v3-turbo-q5_0` (the default), `large-v3-turbo` (16-bit, 1.6 GB) or `medium-q5_0`. `stt.whispercpp_gpu = false` keeps it on the CPU. `sayso doctor` says whether the model is there and whether Metal was in use the last time it loaded. It needs Apple Silicon and, from source, Python 3.11 or 3.12. The offline installer carries the default model inside the app, and the app uses that file before it downloads anything. All the same guards run on both local backends. One signal is missing: whisper.cpp does not report a no-speech probability, so the stock-phrase check on silence uses the audio test plus a second one (a stock phrase the model was unsure of, over mostly quiet audio). A stock phrase over loud non-speech is still not caught, on either backend. On both local backends a stock phrase that is the whole transcript of a mostly silent clip is blanked, with one narrow exception for a quiet, short "Thank you." that is really said. It is kept only when all of these hold: the phrase is one a person dictates on its own ("thank you", "thanks", "bye", "धन्यवाद", "शुक्रिया"; never a subtitle outro such as "Thanks for watching", a bare "you" or "Sorry, I didn't catch that"); the clip looks like one short utterance (at most 3 s long and at least 5% of it voiced, counted in 30 ms frames at rms 0.01 or more); the clip has voice (3 or more 30 ms frames at rms 0.005 or more in some 150 ms window, half the usual voiced level so quiet speech counts and a lone click does not); and the model is sure of it (no-speech probability under 0.6, faster-whisper only, and average logprob at or above -1.1). The known gap: a confident dictated phrase (thank you, thanks, bye, धन्यवाद, शुक्रिया) over a clip of 3 s or less with a breath, a keyboard clack or two close clicks that light 5% of it is kept, because short real speech looks the same. A stock phrase at the start or end of a longer dictation follows the same rule per segment, so an outro there is always dropped; a short confident "Thank you." segment over the tail of the last word can be kept. Two accepted limits fall on the safe side, from the 3 s cap: a real closing "Thank you." whose segment the model stretches over a pause longer than 3 s is dropped, and a short, confident "Thank you." alone in a key hold longer than 3 s is blanked when under 10% of the hold is voiced (for example 0.3 s of voice in a 3.5 s hold, or 0.6 s in a hold over 6 s). A normal "Thank you." (about 0.5 to 0.6 s of voice, 14 to 17% of a 3.5 s hold) still pastes. Say it with the rest of the sentence, or keep the key hold short.
- **Syahi API.** `stt.backend = "remote"`. Audio goes to a server you name in `stt.remote_url`. Sayso ships with no server address built in. If you choose this backend and leave the address empty, Sayso refuses to start and tells you why. The Syahi API is invite-only for now.

**Transcribe while talking (off by default).** It turns the finished parts of a long dictation into text while you are still speaking, so after you let go of the key only the last part is left to do. Turn it on under Speech in the Settings page of [the Sayso window](#the-sayso-window): it applies from your next dictation, with no restart, and a recording under way finishes the way it started. In the settings file it is `transcribe_while_talking = true` under `[stt]`, read when Sayso starts. It applies where Sayso already splits a dictation at pauses: 20 s or more, `stt.language` Hindi or auto, on the Mac GPU. Each part done early is first given its language, Hindi or English, the way Sayso picks it after you let go, and is turned into text in that language. It does nothing while speech runs on your server, with an `audio.sample_rate` other than 16000, or with an `audio.max_seconds` of 20 or less. It also does nothing with `stt.chunk_language = "configured"` together with `stt.language = "auto"`, where each part is left to whichever language the speech model picks for it. Where it can do nothing, the switch is dimmed, a note says why, and your choice is kept. A part done early is used only where it matches the final split exactly and was done in the language picked for that part after you let go, so it is the same decode, of the same audio with the same settings, that would run after you let go; anything uncertain is done again after you let go, as today. That is not a promise of the same text: the speech model's default decoding is not fully repeatable (whisper.cpp's beam search draws its candidates at random, and a decode that fails its checks is done again by sampling), so the same dictation can come out a little differently from one run to the next, with the setting on or off. Esc stops the early work at once and throws it away. Nothing extra is kept: no audio goes to disk, the early text is dropped when the dictation ends, and `history.jsonl` gets only counts, timings, one short reason word (`fallback`, such as `boundary_moved` when a part done early did not match the final split) and two yes/no fields (`failed`: an early decode raised; `wait_unused`: Sayso waited for a part and then did not use it), never text. It stays off by default until a maintainer's check with the real model on a Mac passes: with repeatable decoding the text must be exactly the same, and with the default decoding the transcripts with the setting on must be no farther from those with it off than those are from each other, beyond what chance explains (see docs/maintainers.md).

## Clean-up

After speech becomes text, Sayso cleans it up. `refine.backend` picks the tier: Basic, Smart, your own server, or none.

- **Basic (the default).** `refine.backend = "basic"`. Built in, rules only, no model, no download. It does four things, in this order, and nothing else:
  1. Removes standalone filler sounds: um, umm, uh, uhh, erm, hmm, ah, and the Hindi अं, अम्म, उम्म, हम्म. Whole tokens only, in lower case or Capitalised form, with any comma stuck to them. A sound that is also a word or abbreviation (mm, er, hm, हं) or sits next to a digit (`5 mm`) is kept; add such words yourself with `basic_fillers_extra`.
  2. Tidies spacing and punctuation: no space before `, . ? ! ।`, one space after, doubled marks collapsed, and the English word "i" written as "I". A number such as `.5` or a name such as `.env` keeps the space before it, and so do a comma right before a digit (`5 ,600`) and `:30` after a word.
  3. Capitalises the first letter of each sentence when it starts with a plain Latin word. Devanagari is never changed.
  4. Adds a closing mark when there is none: `।` if the last word is Devanagari, otherwise `.` (the same rule the final tidy-up applies). An existing `?`, `!` or `...` is kept, and text that ends in a code call like `run(x)` is left alone.

  Words that are only sometimes fillers (like, you know, matlab, toh, basically, so, na) are left alone, because telling the two uses apart needs a model. Basic cannot add, drop or reorder a word: it checks its own output against the input, and if the words differ in any way it pastes the input unchanged.
- **Smart.** `refine.backend = "smart"`, or choose Smart in the menu. Our own small model (Qwen3-0.6B, about 400 MB), run on this Mac with llama.cpp and the GPU, so it works offline. Choosing Smart for the first time downloads the model once (the menu shows the progress and has a Cancel row); after that nothing is downloaded. It removes filler words that Basic cannot tell from real ones, fixes punctuation, can add a missing question mark, and goes through the same word checks as an answer from [your own server](#clean-up-on-your-own-server): if it drops, adds or reorders a word, changes a number, flips the script, or runs over `refine.timeout_s`, Sayso pastes the Basic clean-up of your words instead. It needs an Apple Silicon Mac and does `mode = clean` only. From source: `uv sync --extra smart`.
- **Your own server.** `refine.backend = "openai"`, in the settings file only. See [Clean-up on your own server](#clean-up-on-your-own-server).
- **Off.** `refine.backend = "none"` pastes what the speech model wrote, with only the small fixes every tier makes: names are corrected, spacing and end marks are tidied, a repetition is trimmed, a long dash becomes a comma, and quotes around the whole text are removed.

In every tier, a full stop after a sentence that ends in Devanagari becomes a danda, unless a closing quote or bracket follows it. The full stop of a common abbreviation (`डॉ.`, `रु.`, `कि.मी.`) stays, but not that of initials (`बी.ए.`). The one after each number of a list that counts up from 1 stays too (`1. दूध 2. ब्रेड`). So a sentence that ends in `रु.` gets no danda, and two sentences that end in 1 and in 2 are taken for a list.

`refine.strength` (`off`, `light` or `polished`, default `light`) is the clean-up strength from the Sayso window's Styles page. `off` runs no clean-up, whatever `refine.backend` says (a speech server that also cleans up is told not to). Check Setup and `sayso doctor` then check and contact no clean-up server, and the `sayso run` ready line says `refine=off`. `light` and `polished` run the tier `refine.backend` names. Choosing a tier in the menu while it is `off` sets it back to `light` (Basic) or `polished` (Smart).

The settings for Basic, in `~/.config/sayso/config.toml`:

    [refine]
    backend = "basic"                        # basic | smart | openai | none
    fallback = "basic"                       # basic | raw, used by smart and openai
    basic_fillers_extra = ["arre", "ehh"]    # more filler tokens to remove
    basic_keep = ["ah"]                      # tokens to never remove, built in or extra

Basic treats every mode as `clean`. The `hindi`, `english` and `formal` modes need a model, so under Basic they get the same four steps and no translation.

Known limits of Basic: a brand typed in lower case (git, iphone) gets a capital at the start of a sentence, a lone "i" in code or a list is written "I", and a full stop after an abbreviation such as `a.m.`, `prof.` or `रु.` is read as part of it.

Known limits of Smart: the model decides which sentence is a question, and it can be wrong both ways. It can miss a question: one that the speech model ended with a full stop or a danda often keeps that mark, in Hindi most of all. It can also put a question mark on a statement, mostly on one with a question word in it ("क्या कमाल का मैच था।"). A dictation of up to about 8 words with no filler word in it skips Smart, so a missing question mark stays missing there. Sayso does not add question marks from a list of question words, because the same words begin and end plain statements ("When you reach home, call me.").

### Clean-up on your own server

Basic and Smart need nothing set up. If you run a language model server yourself, or pay for one, Sayso can use it for the clean-up. Any server that answers `POST {base_url}/chat/completions`, the usual OpenAI-style address, works: [Ollama](https://ollama.com), [LM Studio](https://lmstudio.ai), a llama.cpp server, vLLM or a hosted API. **This sends the text you dictate to that server.**

It is set in the settings file, `~/.config/sayso/config.toml`. For Ollama on this Mac:

    [refine]
    backend = "openai"
    base_url = "http://localhost:11434/v1"   # LM Studio: http://localhost:1234/v1
    model = "your-model-id"                  # as listed by the server; for Ollama, by `ollama list`

Quit and reopen Sayso. The menu then says "Clean-up runs on your server" and ticks neither Basic nor Smart. Choosing one of them in the menu switches to it and sets `backend`; your address and model stay in the file. To go back to your server, set `backend = "openai"` again.

- **The address (`refine.base_url`).** There is no default. A server on this Mac may use `http://`. Any other host must use `https://`, and Sayso refuses to start with `http://` to a host that is not on this Mac. Proxy settings are ignored, and redirects are not followed.
- **The key.** If the server needs one, put it in the `SAYSO_REFINE_API_KEY` environment variable (or name another variable in `refine.api_key_env`; set it to `""` to never use a key). The key is never read from the config file, never printed, and never written to history. A local server needs no key.
- **When it does not answer.** A request that has not finished within `refine.timeout_s` is dropped. Then, or after an error, Sayso pastes the Basic clean-up of your words. Set `refine.fallback = "raw"` to paste the bare text instead. `sayso doctor` lists the server's models to check it is up, without sending any dictation text.
- **A model that thinks first.** Some models think before they answer, and Sayso cannot turn that off yet. Such an answer may come too late or be cut off, and you then get the Basic clean-up. A model that answers at once suits better.
- **The checks.** An answer goes through the same word checks as one from Smart, and an answer that fails is replaced by the Basic clean-up. In `clean` and `formal`, a number, such as a dose, a price or a one-time code, and a name such as `.env` must come back as heard. The check misses a changed mark between two separate numbers (`5 ,600` to `5 600`), a letter said twice beside a single number (`A A 4` to `A 4`), and a number word it does not know, said twice (`dozen dozen` to `dozen`). In `formal`, which may change words, it also misses a number with only one or two number words (`two` to `three`) and a word next to a number (`5 pm` to `5 am`). In `hindi` and `english`, where a model may write a number another way, it does not look at numbers.

Up to now Sayso also had `refine.backend = "ollama"`. It was removed, and Sayso reads it as `basic`, which runs on your Mac. To keep using Ollama, set it up as above. An Ollama on another computer needs an address that starts with `https://`. Ollama itself answers `http://` only, so put a web server such as nginx in front of it. The settings that only Ollama read (`refine.host`, `keep_alive`, `num_ctx`, `ollama_num_parallel`, `refiner_vram_gb_default`, `yield_min_free_margin_gb`, `yield_to_gpu_work`) do nothing any more and can be deleted.

## Hindi words: Devanagari or Roman script

`refine.hindi_script` says how the Hindi words of a dictation are written. English words stay in Latin letters either way.

    [refine]
    hindi_script = "roman"    # devanagari (the default) | roman

- `devanagari`: Hindi words in Devanagari, as the speech model writes them: "कल की मीटिंग कैंसिल हो गई".
- `roman`: Hindi words the way people type Hinglish in chat, with no accents and without the vowels people skip ("milte", not "milate"): "kal ki meeting cancel ho gayi". An English word the speech model wrote in Devanagari (मीटिंग, कैंसिल) comes back in its English spelling (meeting, cancel).

The setup guide asks for this, and the Styles page of the Sayso window changes it (Hindi words in: Roman script, like you text, or Devanagari). It applies from the next dictation, in every clean-up tier, Off included, and to the text a speech server sends back. Sayso writes the words on this Mac after the clean-up, from spelling rules and two word lists in `src/sayso/roman/`: no model, no download, no network. A sentence that starts with a Hindi word gets a capital wherever a clean-up tier had the text, as Basic gives an English word one: after a clean-up, and when Smart or your own server is not asked about a short line because it is already clean. With clean-up Off, whichever tier is kept for when it comes back, or when a failed clean-up pastes the text as it came, no word gets a capital. A danda after a word now in Roman letters becomes a full stop, and so does one after a number that is a sentence of its own next to such a word (Theek hai. 500.). From a speech server, the Roman words get capitals after the server's clean-up or its short-line skip, and none after a server fallback or when the server gave way to other work: its reply does not say whether its Basic tier ran then.

Only the script of a Hindi word changes. Latin words, numbers, punctuation, line breaks, web and email addresses and @handles (a Devanagari part included), everything between a pair of backticks on one line, a word holding a lone backtick, and a fenced code block are copied as they are, and the number of words never changes. Three Devanagari signs take their Roman form: the digits ० to ९ become 0 to 9, the abbreviation sign (डॉ॰) a full stop, and the double danda ॥ a danda, which then becomes a full stop after a Roman word. A name your [vocabulary](#custom-vocabulary) writes in Latin letters stays exactly as written there, and so does a Devanagari word or phrase in your Dictionary with no "heard as" spelling, a hyphen or a dot in it included (the Dictionary page lists it as "kept in Devanagari"). If Sayso cannot write a word cleanly, such as a rare letter it does not know, it pastes the whole dictation in Devanagari rather than guess, and `sayso run` tags the line `devanagari:unknown_letter`. The history keeps how many words were written in Roman script, that reason code, and `original_same` when the words before clean-up, written in Roman script too, are the paste's words but for capitals, punctuation and extra spaces (see below, and [The recording bar](#the-recording-bar) for the marks that do count), never a word.

An English word comes back only when its Devanagari spelling is on the step's own list: about 1,360 everyday words, months, places, acronyms such as OTP and UPI, and some widely known app names people dictate, which come back spelled the usual way. A name that is also an everyday word comes back by the sense people dictate: as the everyday word, in lower case, when that sense is often dictated too, since Sayso cannot tell which one is meant, and otherwise spelled as the name. Nouns come back in their plurals too (meetings, files, OTPs), and common spelling variants are known. Any other word is spelled by rule, as it sounds. A few words are Hindi and English at once, such as बस (bas, or bus), लेट (let, or late) and सर (sar, or sir): they always come out as the Hindi word.

An app whose [style](#per-app-styles) is `hindi` keeps Devanagari: that style asks for every word in Devanagari, and it wins. Show Original on the History page shows the words as the speech model wrote them. [Use Original](#use-original) puts them back the way that dictation wrote its Hindi words, whatever the setting is now: when it wrote them in Roman script, by the same rules, with no capital added, and a danda after a word in Roman letters becomes a full stop, as in the paste. The recording bar compares their words with the paste's in that script, so a capital at the start of a sentence is no reason for it to offer Use Original. When the original is the pasted text itself, there is nothing to put back: Use Original says the original is already in place. That is how it is with clean-up Off, unless a name was corrected, spacing or an end mark was tidied, a repetition was trimmed, a long dash became a comma, or quotes around the whole text were removed.

`uv run python scripts/eval_hindi_script.py` measures it on the made-up lines in `tests/fixtures/hindi_script/`.

## Per-app styles

Pick a clean-up mode for each app. When a dictation starts, Sayso notes which app is in front and uses the mode you set for it, else `refine.mode`. In `~/.config/sayso/config.toml`:

    [refine]
    mode = "clean"

    [refine.apps]
    "com.apple.mail" = "formal"
    "com.tinyspeck.slackmacgap" = "clean"

Keys are macOS bundle ids. Values are `clean`, `hindi`, `english` or `formal`. Apps not in the table use `refine.mode`. A bad key or value is a config error. The app is read when recording starts, so switching windows before the text lands changes nothing. `sayso styles` lists the table and the app in front now, without recording; `sayso styles --wait 5` waits 5 seconds first so you can switch to the app you want to check. Quote each key, since an unquoted `com.apple.mail = ...` is read as nested tables. `sayso once` always uses `refine.mode`, because no app is involved. Basic treats every mode as `clean`, and Smart does `clean` only (in another mode it steps aside and the fallback cleans the text), so styles change the text only with clean-up on your own server (`refine.backend = "openai"`) or a remote server that cleans up the text. `history.jsonl` records the mode that was used, never the app. With [Hindi words in Roman script](#hindi-words-devanagari-or-roman-script), an app whose style is `hindi` keeps Devanagari.

## Custom vocabulary

`~/.config/sayso/vocabulary.txt` holds one word or phrase per line. These words are added to the speech model's prompt. They are a hint: the model can still spell one in another way. Lines starting with `#` are comments.

For a name there is something surer, an alias line. When the speech model writes one of the spellings on the right, Sayso puts the name on the left in its place, also inside a Hindi sentence:

    @Meera Iyer = मीरा अय्यर, मीरा आयर
    @Kavya Labs = काव्य लैब्स !fuzzy

`!fuzzy` also accepts a spelling one edit away. `!before(word)` and `!after(word)` limit an alias to a context. Run `uv run sayso vocab --check` to see problems in the file. Your Dictionary starts empty and Sayso puts no people or companies in it: the list is yours. (The [Roman script step](#hindi-words-devanagari-or-roman-script) has a word list of its own, which knows some common app names.)

The Dictionary page of the Sayso window edits this same file. A word it adds gets a comment line above it, such as `# sayso: added by you 2026-12-21`, so the page can say where the word came from. Remove the comment and the word stays; it is then listed as added by you.

Save the file as plain text in UTF-8. When Sayso cannot read it (it is damaged, saved in another encoding, or Sayso may not open it), Sayso says so and dictates without your words. It leaves the file as it is, and the Dictionary page says what is wrong and what to do. Once the app can read the file, your next dictation uses the words, with no restart.

A new file says `# sayso: format 1` at its top; any other format there means that a newer Sayso wrote the file, and an older one then uses the words it can read, never changes the file, and says so on the Dictionary page.

## Privacy in detail

Short version. The full text is in [PRIVACY.md](PRIVACY.md).

- In local mode, your audio stays on this Mac.
- The microphone is open only while you dictate. Between dictations nothing is captured.
- The paste goes through the clipboard. Your previous clipboard is kept in memory only and put back after the paste, except a password manager's copy, which is never read or put back. Your dictation is marked so clipboard managers skip it, and it is not sent to your other devices through Universal Clipboard.
- No analytics, no crash reports, no update check.
- `~/.local/share/sayso/history.jsonl` holds your dictated text, with file mode 0600. Turn it off with `history.enabled = false`. Wipe it with `sayso wipe`.
- `~/.local/share/sayso/fix-counts.json` holds counts only: how many dictations were pasted and how many you said again within 30 seconds. No text. Zero it with `sayso stats --reset`.
- Recordings are kept for 3 days and history for 90 days on a new config. Change `recordings_days` and `history_days`, or set `keep_audio_days = 0` to save no audio.
- `sayso doctor` prints a `privacy` line that names every server on another machine that your dictation can be sent to.

## Development

    uv sync
    HOME=$(mktemp -d) uv run pytest -q
    uv run python scripts/check_emdash.py
    uv run python scripts/check_private.py
    uv run python scripts/check_private.py --log

Always run the tests with `HOME` pointing at a temp folder, so they never touch your real settings or history. See [CONTRIBUTING.md](CONTRIBUTING.md) for the rules, [AGENTS.md](AGENTS.md) for a short orientation, and [docs/maintainers.md](docs/maintainers.md) for merging and releases.

## Licence

Apache License 2.0. See [LICENSE](LICENSE), [NOTICE](NOTICE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
