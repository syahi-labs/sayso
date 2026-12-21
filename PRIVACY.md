# Privacy

This page describes what Syahi Sayso stores, where it stores it, and what can leave your Mac. It matches the code in this repository.

## In short

- In local mode, your audio stays on your Mac.
- There is no analytics, no telemetry, no crash reporting and no update check.
- Sayso has no built-in server address and no built-in key.
- Your history is a plain file with file mode 0600. You can turn it off and wipe it.

## 1. What is stored on your Mac

### History file

`~/.local/share/sayso/history.jsonl` (or the path in `history.path`) holds one JSON line per dictation. Each line has the time, the raw transcript, the text that was pasted, the language and mode, timings, a status, and the path to the recording if one was saved. The file is plain text and has mode 0600, so only your user can read it. Nothing in the code sends it anywhere.

Turn it off with `history.enabled = false`, or run with `--no-history`. With history off, the menu bar app still keeps the text of your last dictation in memory, only so Copy Last Transcript and Paste Last Transcript work. It is never written to disk and is gone when Sayso quits.

### Recordings

`~/.local/share/sayso/recordings/` sits beside the history file. It has mode 0700 and holds one 16 kHz mono WAV per dictation, each with mode 0600. Empty and failed takes are saved too, because they often explain a bad transcript later. `sayso once --file` saves nothing.

To save no audio at all, set `keep_audio_days = 0` under `[history]`.

### Fix counts

`~/.local/share/sayso/fix-counts.json` sits beside the history file, with mode 0600, and a small `fix-counts.json.lock` beside it stops two Sayso processes from writing at once. The file holds numbers only: per week, how many dictations were pasted and how many of them you said again, split by clean-up tier (for example `smart`) and speech engine (for example `whispercpp`). A dictation counts as said again when you start another one within 30 seconds of its paste. Sayso tells this from timings alone and never reads your text to decide. The file holds no transcript, no pasted text, no app name and no audio, and nothing sends it anywhere. `sayso stats` prints them; the menu bar app does not show them. It keeps the last 26 weeks and a running total.

With `history.enabled = false` or `--no-history`, nothing is counted. Zero the counts with `sayso stats --reset`.

### Vocabulary

`~/.config/sayso/vocabulary.txt` holds the words you add. Nothing deletes it.

### Per-app styles

If you set a `[refine.apps]` table (see the README), Sayso asks macOS which app is in front when a recording starts and reads its bundle id, for example `com.apple.mail`. This needs no permission. The bundle id is used on your Mac only, to pick a clean-up mode from your table. It is not written to `history.jsonl`, not printed in the terminal line, and not sent anywhere. With no table, the front app is not read at all. What can travel onward is the chosen mode and nothing else about the app. A remote server you configured gets it as the mode word (for example `formal`) in the request described below. An Ollama server, or an OpenAI-compatible server such as LM Studio, gets the transcript with a clean-up prompt written for that mode. `history.jsonl` keeps that mode, as it always has, but not the app.

### Clipboard

Sayso pastes through the system clipboard. With `inject.restore_clipboard = false` (the default) the text stays on the clipboard. With `true`, your previous clipboard is put back after the paste.

### Microphone

While Sayso runs (the menu bar app or `sayso run`), the microphone stream stays open, so the macOS microphone indicator stays on. Audio that arrives between dictations is discarded inside the audio callback. It is never written to disk and never sent anywhere. The stream closes when Sayso quits.

## 2. How long it is kept

Two settings under `[history]` in `~/.config/sayso/config.toml`:

| Setting | Meaning | New-config value |
|---|---|---|
| `recordings_days` | Days to keep recordings. 0 keeps them forever. | 3 |
| `history_days` | Days to keep history lines. 0 keeps them forever. | 90 |

`sayso init` writes this starter config if none exists. `sayso run` writes it on the very first run, when no config, history file or data folder exists yet. `sayso run` never seeds a path you give with `--config`.

An older config with no `history_days` keeps history forever. One with no `recordings_days` falls back to `keep_audio_days`, which is 3 by default. `keep_audio_days = 0` is the master off switch for audio: no new recordings are saved. Recordings already on disk stay until you run `sayso wipe`.

`sayso run` prunes once at start-up and then every hour while it runs. Pruning only deletes regular files that carry a name the recorder wrote, inside a real `recordings/` folder, and history lines it can date. A recording changed in the last hour is never deleted, so a dictation still in progress is safe. A history line with no usable date is kept as it is. A symbolic link, a folder, or any other file is left alone. A symlinked `recordings/` folder is never followed. Pruning never touches files outside the data folder.

A small `history.jsonl.lock` file sits beside the history file. It stops two Sayso processes from writing at once. If the lock cannot be taken, a new dictation is still appended after a short wait so it is never lost. Pruning and wiping are skipped and say so.

## 3. What can leave your Mac

### Local mode (the default)

Nothing about your dictation leaves your Mac.

One library Sayso uses, onnxruntime (it runs the voice-activity model for faster-whisper), has Microsoft usage telemetry built in. Sayso switches it off before the library loads, by setting `ORT_DISABLE_TELEMETRY=1` in its own process, in the app and in a pip install alike. So onnxruntime writes no device id and sends nothing to Microsoft.

The speech model is downloaded from Hugging Face the first time you need it. Only the model files are downloaded. None of your audio or text is sent. After that, dictation works offline.

With whisper.cpp (the default on Apple Silicon, or `stt.backend = "whispercpp"`) the model is a single ggml file from the official whisper.cpp repository on Hugging Face (`ggerganov/whisper.cpp`), fetched with a plain request that carries no user data and checked against a pinned SHA256 before it is used. It is kept in `~/Library/Application Support/Sayso/models` (or `stt.whispercpp_models_dir`, or `SAYSO_MODELS_DIR`) beside a small `whispercpp-last-load.json` that records only the model name and whether the GPU was in use. `sayso doctor` reads that file. `Sayso-offline.dmg` carries this model inside the app, so nothing is downloaded at all.

### Smart clean-up (optional)

If you choose Smart (`refine.backend = "smart"`), Sayso downloads one model file, about 400 MB, the first time: a plain request to `https://models.syahi.sh/sayso-smart-v3-q4_k_m.gguf`, our own domain, served by Cloudflare. Like any website, the host sees the request itself: your IP address, the time, and the `sayso-model-fetch` User-Agent. No audio and no text is sent, and Syahi does not turn on request logging for this host. The file is checked against a pinned SHA256 and size before it is used. It is kept in the same folder as the speech models. After that the clean-up runs on your Mac and your text goes nowhere. Choosing Smart again is not a download if the file is there.

### Clean-up with Ollama (optional)

If you set `refine.backend = "ollama"`, the raw transcript is sent to the Ollama server at `refine.host`. The default is `http://127.0.0.1:11434`, which is your own Mac. If you point it at another machine, your text goes to that machine.

### Clean-up with an OpenAI-compatible server (optional)

If you set `refine.backend = "openai"`, the raw transcript is sent to the server at `refine.base_url`, in a `POST /chat/completions` request that also carries the model name and the clean-up prompt. There is no default address. A server on your own Mac (`localhost`, `127.0.0.1`, `::1`) can use plain `http`. Any other host is your explicit choice, must use `https`, and receives your dictated text; Sayso refuses `http` to such a host. How that server stores or uses your text is its operator's choice, so read their policy first (a hosted API is a third party).

If the server needs a key, Sayso reads it from the environment variable named in `refine.api_key_env` (default `SAYSO_REFINE_API_KEY`) and sends it as a bearer token to that server only. The key is never read from the config file, never printed, and never written to `history.jsonl`. Proxy settings (environment variables and macOS system proxies) are ignored, and redirects are not followed, so the text and the key cannot be sent on to another host. Only the exact name `localhost` and the loopback addresses count as this Mac. `sayso doctor` asks the server for its model list (`GET /models`) and sends no dictation text. Warming up sends one token ("ok") to a server on your Mac and only the model list to any other.

### A remote backend (optional)

If you set `stt.backend = "remote"`, your audio goes to the server named in `stt.remote_url`. That is the Syahi API if you were given an invite, or any server you choose. The request carries your audio, the language, the clean-up mode, whether clean-up is wanted, the model name, and the transcription prompt. The prompt contains your vocabulary words, apart from Latin-only aliases, which stay on your Mac.

With a remote backend, how long the server keeps your audio and text is that server's choice. Read the privacy policy of whoever runs it before you use it. `refine.backend` and `stt.backend` can point at different machines.

Sayso has no default server. If `stt.remote_url` is empty, the remote backend refuses to start.

### How to check

`sayso doctor` prints a `privacy` line that names every machine your dictation can be sent to. In local mode with no Ollama or OpenAI-compatible server on another machine it says `none: local only`.

## 4. Deleting it

`sayso wipe` deletes the history file and every recording that carries a name the recorder wrote. It asks first. Use `--yes` to skip the question. It prints only counts. It does not touch your config, vocabulary or the said-again counts. Stop `sayso run` first. `sayso stats --reset` zeroes those counts.

To keep less to begin with: set `history.enabled = false`, use `--no-history`, set `keep_audio_days = 0`, or lower `recordings_days` and `history_days`.

## 5. Contact

Questions or concerns: open an issue in this repository.
