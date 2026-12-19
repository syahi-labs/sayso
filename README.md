# Syahi Sayso

Speak in English, Hindi or a mix of both, and type anywhere on your Mac. Everything runs locally by default.

Hold a key, speak, and the text appears at your cursor. Hindi comes out in Devanagari. English stays in Latin letters. By default your voice never leaves your Mac.

Status: early beta, version 0.1.0.dev0. Install with a Mac installer (below) or from source.

## Install the app

Two installers, built by the `build` workflow and attached to each release:

- **Sayso.dmg** (about 65 MB). Downloads the speech model (574 MB) once, on first run, and checks it against a pinned SHA256.
- **Sayso-offline.dmg** (about 605 MB). The model is inside the app, so it works with no network, even the first time.

Open the dmg, drag Sayso to Applications, and follow the first-launch steps in `packaging/README.md` (the app is signed ad hoc, so macOS asks you to allow it once).

If you are on Apple Silicon and never set `stt.backend`, the first run downloads a 574 MB model. Use `Sayso-offline.dmg` to avoid the download, or set `stt.backend = "whisper"` to keep the old engine.

Apple Silicon is recommended. There Sayso runs whisper.cpp on the Mac GPU through Metal, which is fast. An Intel Mac works but falls back to faster-whisper on the CPU, which is much slower. The app tells you in `sayso doctor` which one it is using and why.

## What it does

- Works in any app. Sayso pastes the text where your cursor is.
- Handles Hinglish. A sentence that mixes Hindi and English keeps each word in its own script.
- Runs on your Mac by default. Speech is turned into text on your machine with an open speech model. No account, no key, no server.
- Guards against bad output. Sayso catches a sentence the speech model said twice, a stock phrase it made up over silence, and a clean-up step that would drop, add or reorder words. When a guard trips, you get the plain transcript, not a made-up one.
- Keeps your own spellings. A short vocabulary file teaches it names and terms, and can make a name always come out in Latin letters.

## Install from source

You need a Mac, Python 3.11 or 3.12, and [uv](https://docs.astral.sh/uv/).

    git clone https://github.com/syahi-labs/sayso.git
    cd sayso
    uv sync
    uv run sayso doctor      # checks permissions and models, and prints a fix for anything missing
    uv run sayso run

Open System Settings > Privacy & Security. Under Microphone, Accessibility and Input Monitoring, add the terminal app you run Sayso from. Then restart that terminal app.

The first run downloads the speech model from Hugging Face. After that, dictation works with the network off.

The speech engine, faster-whisper, pulls in PyAV, whose macOS wheel bundles GPL-licensed FFmpeg codecs. Sayso never calls PyAV for decoding, and the Sayso app will not include it.

## The menu bar app

On a Mac, open `Sayso.app`. It puts a small microphone in the menu bar and never needs a Terminal. The icon shows what Sayso is doing: an outline when it is ready, solid with sound arcs while it listens, three dots while it writes what you said, and a line through it when something needs you.

The first time, a short guide asks for the three things macOS wants you to allow (Microphone, Accessibility so Sayso can paste, and Input Monitoring so it can hear the dictation key), downloads the speech model if it is not there yet, and lets you try a dictation. Open it again any time from the menu with Setup guide.

The menu lets you pick the clean-up tier (Basic, Smart or Power), shows which speech model is in use, turns Start at login on or off, runs Check setup (it does not touch the microphone unless you press Test microphone), opens the settings folder and quits. When something goes wrong the menu says so in plain words and offers the fix.

From a terminal, `uv run sayso app` starts the same app, and every command below still works as before.

### Permissions after an update

Sayso is not signed with a paid Apple developer certificate yet. macOS ties each permission to the app's signature, and an unsigned app gets a new signature with every build, so after you install an update macOS may treat it as a different app and forget what you allowed. If dictation stops after an update, open System Settings > Privacy & Security, remove Sayso from Microphone, Accessibility and Input Monitoring, add it again, then choose Setup guide from the menu to check each step. The first time you open an unsigned build, see `packaging/README.md` for the "Open Anyway" step.

## Use it

| Gesture | What happens |
| --- | --- |
| Hold Fn (the Globe key) | Records while you hold. Lets go, and the text is pasted. |
| Tap Fn | Starts a hands-free recording. Tap again to stop and paste. |
| Esc | Cancels the recording. The audio is thrown away. |

On a keyboard without Fn, use the right Option key the same way.

If the Globe key also opens the emoji picker, go to System Settings > Keyboard and set "Press Globe key to" to "Do Nothing".

Other commands:

    uv run sayso last                            # copy your last dictation to the clipboard
    uv run sayso once --file clip.wav --print    # transcribe a file, no microphone, no paste
    uv run sayso vocab                           # show your vocabulary and the prompt built from it
    uv run sayso wipe                            # delete your history and recordings
    uv run sayso run --no-history                # write nothing to disk this session

Settings live in `~/.config/sayso/config.toml`. Every key and its default is in `src/sayso/config.py`. Override one key for a single run with `--set`, for example `--set hotkey.mode=hold`.

## Backends

Sayso has three ways to turn speech into text.

- **Automatic (the default).** `stt.backend = "auto"`. whisper.cpp on the Mac GPU on Apple Silicon, and faster-whisper on the CPU on an Intel Mac or when pywhispercpp does not import. The fallback is logged once and `sayso doctor` explains it. Your audio stays on this Mac either way.
- **Local on the CPU.** `stt.backend = "whisper"`. faster-whisper always. Your audio stays on this Mac.
- **Local on the Mac GPU.** `stt.backend = "whispercpp"`. whisper.cpp always, through Metal on Apple Silicon, and its default model is 574 MB. Your audio stays on this Mac. The Sayso app already includes it; from source, install the extra first:

      uv sync --extra whispercpp
      uv run sayso run --set stt.backend=whispercpp

  The first run downloads the model from the official whisper.cpp repository on Hugging Face (only the model file; no audio or text is sent) and checks it against a pinned SHA256 before using it. Models are kept in `~/Library/Application Support/Sayso/models`; change that with `stt.whispercpp_models_dir` or the `SAYSO_MODELS_DIR` environment variable. `stt.whispercpp_model` picks `large-v3-turbo-q5_0` (the default), `large-v3-turbo` (16-bit, 1.6 GB) or `medium-q5_0`. `stt.whispercpp_gpu = false` keeps it on the CPU. `sayso doctor` says whether the model is there and whether Metal was in use the last time it loaded. It needs Apple Silicon and, from source, Python 3.11 or 3.12. The offline installer carries the default model inside the app, and the app uses that file before it downloads anything. All the same guards run on both local backends. One signal is missing: whisper.cpp does not report a no-speech probability, so the stock-phrase check on silence uses the audio test plus a second one (a stock phrase the model was unsure of, over mostly quiet audio). A stock phrase over loud non-speech is still not caught, on either backend. On both local backends a stock phrase that is the whole transcript is blanked when the clip has no voice (fewer than 3 30 ms frames at rms 0.005 or more in any 150 ms window, half the usual voiced level so quiet speech counts and a lone click does not), or when the audio is mostly silent and the model agrees: its no-speech probability is at or over 0.6 (faster-whisper only), or its average logprob is under -1.1. The known gap: a confident one (no-speech probability under 0.6, logprob at or above -1.1) over any sustained sound that lights 3 frames within 150 ms, such as a breath, keyboard or a loud clack, is kept; so is steady noise at or over rms 0.005, and so are two clicks within 150 ms that together light 3 frames (a key press and release), which then fall to the model-doubt rule. This is kept because short real speech looks the same. A stock phrase at the start or end of a longer dictation follows the same rule per segment.
- **Syahi API.** `stt.backend = "remote"`. Audio goes to a server you name in `stt.remote_url`. Sayso ships with no server address built in. If you choose this backend and leave the address empty, Sayso refuses to start and tells you why. The Syahi API is invite-only for now.

## Clean-up

After speech becomes text, Sayso cleans it up. There are three tiers, picked with `refine.backend`.

- **Basic (the default).** `refine.backend = "basic"`. Built in, rules only, no model, no download. It does four things, in this order, and nothing else:
  1. Removes standalone filler sounds: um, umm, uh, uhh, erm, hmm, ah, and the Hindi अं, अम्म, उम्म, हम्म. Whole tokens only, in lower case or Capitalised form, with any comma stuck to them. A sound that is also a word or abbreviation (mm, er, hm, हं) or sits next to a digit (`5 mm`) is kept; add such words yourself with `basic_fillers_extra`.
  2. Tidies spacing and punctuation: no space before `, . ? ! ।`, one space after, doubled marks collapsed, and the English word "i" written as "I".
  3. Capitalises the first letter of each sentence when it starts with a plain Latin word. Devanagari is never changed.
  4. Adds a closing mark when there is none: `।` if the last word is Devanagari, otherwise `.` (the same rule the final tidy-up applies). An existing `?`, `!` or `...` is kept, and text that ends in a code call like `run(x)` is left alone.

  Words that are only sometimes fillers (like, you know, matlab, toh, basically, so, na) are left alone, because telling the two uses apart needs a model. Basic cannot add, drop or reorder a word: it checks its own output against the input, and if the words differ in any way it pastes the input unchanged.
- **Smart.** `refine.backend = "smart"`, or choose Smart in the menu. Our own small model (Qwen3-0.6B, about 397 MB), run on this Mac with llama.cpp and the GPU, so it works offline. Choosing Smart for the first time downloads the model once (the menu shows the progress and has a Cancel row); after that nothing is downloaded. It removes filler words that Basic cannot tell from real ones, fixes punctuation and question marks, and goes through the same word checks as Power: if it drops, adds or reorders a word, flips the script, or runs over `refine.timeout_s`, Sayso pastes the Basic clean-up of your words instead. It needs an Apple silicon Mac and does `mode = clean` only. From source: `uv sync --extra smart`.
- **Power.** A language model cleans the text. Two ways to run it, both with the same prompt and the same word checks. When a check rejects a model reply, or the model times out or errors, Sayso pastes the Basic clean-up of your words instead of the bare text. Set `refine.fallback = "raw"` to paste the bare text instead.
  - **Ollama.** `refine.backend = "ollama"`. If you run [Ollama](https://ollama.com), pick a model with `refine.model`.
  - **Any OpenAI-compatible server.** `refine.backend = "openai"`. Works with [LM Studio](https://lmstudio.ai) (start its local server, default `http://localhost:1234/v1`), a llama.cpp server, vLLM, or a hosted API: anything that answers `POST {base_url}/chat/completions`. Set `refine.base_url` and `refine.model` to the model id the server lists; Sayso refuses to start while `refine.model` is still the Ollama default tag. There is no default address. A server on this Mac may use `http://`; any other host must use `https://`, and Sayso refuses to start with `http://` to a host that is not on this Mac. **This sends the text you dictate to that server.** If it needs a key, put it in the `SAYSO_REFINE_API_KEY` environment variable (or name another variable in `refine.api_key_env`; set it to `""` to never use a key). The key is never read from the config file, never printed, and never written to history. A local server needs no key. Proxy settings are ignored. A request that has not finished within `refine.timeout_s` is dropped and the plain text is pasted. `sayso doctor` lists the server's models to check it is up, without sending any dictation text.
- **Off.** `refine.backend = "none"` pastes what the speech model wrote, plus spacing fixes and the repetition trim.

The settings for Basic, in `~/.config/sayso/config.toml`:

    [refine]
    backend = "basic"                        # basic | smart | ollama | openai | none
    fallback = "basic"                       # basic | raw, used by the smart, ollama and openai tiers
    basic_fillers_extra = ["arre", "ehh"]    # more filler tokens to remove
    basic_keep = ["ah"]                      # tokens to never remove, built in or extra

An LM Studio setup, for the Power tier:

    [refine]
    backend = "openai"
    base_url = "http://localhost:1234/v1"    # no default; https:// is required off this Mac
    model = "your-model-id"                  # as listed by the server
    api_key_env = "SAYSO_REFINE_API_KEY"     # the NAME of the variable; empty variable = no key

Basic treats every mode as `clean`. The `hindi`, `english` and `formal` modes need a model, so under Basic they get the same four steps and no translation.

Known limits of Basic: a brand typed in lower case (git, iphone) gets a capital at the start of a sentence, a lone "i" in code or a list is written "I", and a full stop after an abbreviation such as `a.m.` or `prof.` is read as part of it. When the Power tier yields to other GPU work, Basic cleans the text too (unless `refine.fallback = "raw"`).

## Per-app styles

Pick a clean-up mode for each app. When a dictation starts, Sayso notes which app is in front and uses the mode you set for it, else `refine.mode`. In `~/.config/sayso/config.toml`:

    [refine]
    mode = "clean"

    [refine.apps]
    "com.apple.mail" = "formal"
    "com.tinyspeck.slackmacgap" = "clean"

Keys are macOS bundle ids. Values are `clean`, `hindi`, `english` or `formal`. A bad key or value is a config error. The app is read when recording starts, so switching windows before the text lands changes nothing. `sayso styles` lists the table and the app in front now, without recording; `sayso styles --wait 5` waits 5 seconds first so you can switch to the app you want to check. Quote each key, since an unquoted `com.apple.mail = ...` is read as nested tables. `sayso once` always uses `refine.mode`, because no app is involved. Basic treats every mode as `clean`, so styles change the text only with the Power tier (`refine.backend = "ollama"`) or a remote server that cleans up the text. `history.jsonl` records the mode that was used, never the app.

## Custom vocabulary

`~/.config/sayso/vocabulary.txt` holds one word or phrase per line. These words are added to the speech model's prompt, so it spells them the way you do. Lines starting with `#` are comments.

To make a name always come out in Latin letters, even inside a Hindi sentence, use an alias line:

    @Meera Iyer = मीरा अय्यर, मीरा आयर
    @Kavya Labs = काव्य लैब्स !fuzzy

`!fuzzy` also accepts a spelling one edit away. `!before(word)` and `!after(word)` limit an alias to a context. Run `uv run sayso vocab --check` to see problems in the file. Sayso ships with no built-in list of people or companies. The list is yours.

## Privacy

Short version. The full text is in [PRIVACY.md](PRIVACY.md).

- In local mode, your audio stays on this Mac.
- No analytics, no crash reports, no update check.
- `~/.local/share/sayso/history.jsonl` holds your dictated text, with file mode 0600. Turn it off with `history.enabled = false`. Wipe it with `sayso wipe`.
- Recordings are kept for 3 days and history for 90 days on a new config. Change `recordings_days` and `history_days`, or set `keep_audio_days = 0` to save no audio.
- `sayso doctor` prints a `privacy` line that names every machine your dictation can be sent to.

## Development

    uv sync
    HOME=$(mktemp -d) uv run pytest -q
    uv run python scripts/check_emdash.py
    uv run python scripts/check_private.py

Always run the tests with `HOME` pointing at a temp folder, so they never touch your real settings or history. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Licence

Apache License 2.0. See [LICENSE](LICENSE), [NOTICE](NOTICE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
