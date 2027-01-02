# Privacy

This page describes what Syahi Sayso stores, where it stores it, and what can leave your Mac. It matches the code in this repository.

## In short

- In local mode, your audio stays on your Mac.
- There is no analytics, no telemetry, no crash reporting and no update check. Open Download Page in the menu opens a page in your browser, only when you choose it.
- Sayso has no built-in server for your audio or text, and no built-in key.
- Your history is a plain file with file mode 0600. You can turn it off and wipe it.

## Every connection Sayso can make

This is the whole list. A test in this repository compares it with the code and fails when a new function can open a connection and nobody has said which row it belongs to. [Section 3](#3-what-can-leave-your-mac) says more about each one.

| What | Where to | When | What is sent | How to keep it off |
|---|---|---|---|---|
| Speech model download | `models.syahi.sh`, our own host | When the default speech model is not on your Mac yet: in the app, after you click Download in the setup guide, and from a terminal, as soon as Sayso needs it | The request for the file | Install `Sayso-offline.dmg`, which has the model inside |
| Other speech models | Hugging Face (`huggingface.co` and its file servers) | In the same way, but only with faster-whisper (when you choose it, or when whisper.cpp is not installed or does not load), with a speech server, for the times when it does not answer, and if you name another model in `stt.whispercpp_model`. Section 3 names two cases in which faster-whisper asks again later | The requests for the files. A Hugging Face token saved on your Mac is not sent | Keep the default engine and model and, from source, install the `whispercpp` extra. With a speech server, set `stt.remote_fallback = false` |
| Polished clean-up model download | `models.syahi.sh`, our own host | Only after you choose Polished in the app, or click Download… in Settings, and the model is not on your Mac yet | The request for the file | Keep Light, the default |
| Speech on a server | The address you enter (`stt.remote_url`). None is built in | Only if you choose Your Server in Settings, or set `stt.backend = "remote"` in the settings file or with `--set`: at each start, at each dictation, and in Check Setup | Your audio, the words in your Dictionary, the language, the clean-up mode and the model name. A server that cleans up the text too does it with this one request | Leave Speech at On This Mac, the default. In the settings file, leave `stt.backend` at `"auto"` |
| Clean-up on your own server | The address you enter (`refine.base_url`). None is built in | Only if you set `refine.backend = "openai"` in the settings file or with `--set`: at each start, at each dictation, and in Check Setup | The words of your dictation, the clean-up prompt, the model name, and your key if you set one. At a start and in Check Setup, none of your words | Do not set it. If it is set, choose Light or Polished on This Mac in the menu. If Polished has to download its model first, your server goes on until the model is there |
| Learn More in the setup guide | Our page on `github.com`, in your browser | When you click it | What your browser sends to every website. Nothing from Sayso | Do not click it |
| Open Download Page in the menu | The page of the latest version on `github.com`, in your browser | When you choose it | What your browser sends to every website. Nothing from Sayso | Do not choose it |
| Analytics, usage data and crash reports | Nowhere | Never | Nothing | There is nothing to turn off |
| A check for a new version | Nowhere | Never | Nothing | There is nothing to turn off |

`sayso doctor` asks the same servers as Check Setup. Transcribe Again in the Sayso window asks the same servers as a dictation.

If your Mac uses a web proxy, requests to other machines can go through it. A server on your own Mac, at an address such as `http://127.0.0.1:8000`, is always reached directly. There is [more about this below](#if-your-mac-uses-a-web-proxy).

## 1. What is stored on your Mac

### History file

`~/.local/share/sayso/history.jsonl` (or the path in `history.path`) holds one JSON line per dictation. Each line has the time, the raw transcript, the text that was pasted, the language and mode, timings (among them how long the paste came after you let go of the key), a status, and the path to the recording if one was saved. When the microphone was interrupted while you spoke, the line has one more short word that says how (`interrupted`). With `stt.transcribe_while_talking` on, a long dictation's line also has a `live` entry of numbers and one short reason word: how many parts the dictation was split into, how many were turned into text while you spoke, how many of those were used and how many parts were done after you let go, the CPU time spent finding finished parts, whether the early work failed, whether the end of the dictation waited for a part it then did not use, and why a part done early was not used (for example `boundary_moved`). It never holds text. The file is plain text and has mode 0600, so only your user can read it. Nothing in the code sends it anywhere.

Transcribe Again in the Sayso window adds a line of its own for the new text, with the status `again` and the path to the same recording, and with the same short word when the microphone was interrupted then. The days of that line are counted from the second reading and not from when you spoke, so its words can stay longer than the line of the dictation.

Turn it off with `history.enabled = false`, or run with `--no-history`. When you choose Off in the Sayso window while a dictation is being turned into text, that dictation gets no line, and the recording Sayso had just made of it is deleted. With history off, the menu bar app still keeps your last dictation in memory, its text and the words before clean-up, only so Copy Last Transcript, Paste Last Transcript and Use Original work (see Use Original below). It is never written to disk and is gone when Sayso quits.

### Recordings

`~/.local/share/sayso/recordings/` sits beside the history file. It has mode 0700 and holds one 16 kHz mono WAV per dictation, each with mode 0600. Empty and failed takes are saved too, because they often explain a bad transcript later. `sayso once --file` saves nothing.

Transcribe Again in the Sayso window reads a recording in this folder once more. It makes no copy of it and does not keep it any longer: its days are counted from when you spoke.

To save no audio at all, set `keep_audio_days = 0` under `[history]`.

### Fix counts

`~/.local/share/sayso/fix-counts.json` sits beside the history file, with mode 0600, and a small `fix-counts.json.lock` beside it stops two Sayso processes from writing at once. The file holds numbers only: per week, how many dictations were pasted and how many of them you said again, split by clean-up level (for example `smart`, which is Polished) and speech engine (for example `whispercpp`). A dictation counts as said again when you start another one within 30 seconds of its paste. Sayso tells this from timings alone and never reads your text to decide. The file holds no transcript, no pasted text, no app name and no audio, and nothing sends it anywhere. `sayso stats` prints them; the menu bar app does not show them. It keeps the last 26 weeks and a running total.

With `history.enabled = false` or `--no-history`, nothing is counted. Turning history off in the Sayso window stops the counting at once, not at the next start. Zero the counts with `sayso stats --reset`.

### Settings file

`~/.config/sayso/config.toml` holds your settings, with file mode 0600: only your account can open it. It can name a server you use, the apps you gave a style, and your other choices. For a server that needs a key it names only the variable that holds it. Earlier versions made it with mode 0644, which the other accounts on a Mac can read; Sayso changes that one to 0600 the next time it starts. Any other mode stays. So does the mode of a file that you keep in a folder of your own, named with `--config` or reached by a link in the place of the file, of `~/.config/sayso` or of `~/.config`. If such a link leads nowhere, because the file has moved or its disk is not connected, Sayso does not start and says that it cannot open your settings file. It does not go on with its own settings, which would keep your history.

### Vocabulary

`~/.config/sayso/vocabulary.txt` holds the words you add, with file mode 0600: only your account can open it. Earlier versions made it with mode 0644, which the other accounts on a Mac can read; Sayso changes that one to 0600 the next time it starts. Any other mode stays. So does the mode of a file that you keep in a folder of your own, reached by `stt.vocabulary_path` or by a link in the place of the file, of `~/.config/sayso` or of `~/.config`: who may read it there is up to you. Nothing deletes the file, and Sayso never writes over one that it cannot read or that is from a newer version of Sayso. A word added from the Dictionary page of the Sayso window gets a comment line above it with the date it was added (for example `# sayso: added by you 2026-12-21`), in the same file and nowhere else. Removing a word there deletes its line and that comment.

### The Sayso window

The window shows your history and Dictionary from the files above; it reads them on your Mac and keeps nothing of its own. Its numbers (words this week, time saved, dictations) are counted from `history.jsonl` each time and never stored. The line that says what clean-up removed or changed is never stored either: Sayso works it out from the two texts of the dictation in `history.jsonl`, and from your Dictionary, when it shows the page. macOS keeps the window's size and place in Sayso's own preferences (`~/Library/Preferences/sh.syahi.sayso.plist`, under the name "Sayso Home"): numbers only, no text. The settings it changes are written to `~/.config/sayso/config.toml`, as the menu does. Choosing History Off there writes `history.enabled = false` and stops the running Sayso at once: from the next dictation nothing is saved to `history.jsonl` and nothing is counted in `fix-counts.json`, with no restart. Choosing a number of days turns both back on. The line at the bottom of its sidebar names every server your audio or text goes to, including one the running Sayso still uses after you chose On This Mac, until Sayso is reopened. Closing the window lets go of the dictations it read. Its Copy button, and Use Original when it copies, put the text on the clipboard the way a copy you make yourself does: not marked for clipboard managers (see Clipboard), and offered to your other Apple devices through Universal Clipboard when Handoff is on.

### Setup guide

`~/Library/Application Support/Sayso/guide-seen` and `guide-state.json` record only that you closed or finished the setup guide and which of its steps you finished or skipped. They hold no text and no audio. The Try it step only counts dictations, in memory, to tell that one landed; it never looks at or keeps their text. While the guide window is open it reads two macOS settings, the "Press Globe key to" setting and whether macOS Dictation is on, to say whether they get in the way of the Fn key. Check Setup and `sayso doctor` read the same two when you run them, and only when your shortcut uses Fn. When Sayso starts without the guide, nothing reads them, and nothing ever changes them.

### Per-app styles

If you set a `[refine.apps]` table (see [Settings](docs/settings.md#a-different-style-for-each-app)), Sayso asks macOS which app is in front when a recording starts and reads its bundle id, for example `com.apple.mail`. This needs no permission. The bundle id is used on your Mac only, to pick a clean-up mode from your table. It is not written to `history.jsonl`, not printed in the terminal line, and not sent anywhere. With no table, the front app is not read for styles. (The paste reads it once to check for a remote-desktop app, and Use Original reads it to check for a terminal; see Clipboard and Use Original.) What can travel onward is the chosen mode and nothing else about the app. A remote server you configured gets it as the mode word (for example `formal`) in the request described below. A clean-up server of your own, such as LM Studio, gets the transcript with a clean-up prompt written for that mode. `history.jsonl` keeps that mode, as it always has, but not the app.

### Clipboard

Sayso pastes through the system clipboard: it puts your dictation on the clipboard and presses Command-V.

Every dictation Sayso puts on the clipboard carries the markers that clipboard managers read (`org.nspasteboard.TransientType`, `ConcealedType` and `AutoGeneratedType`, from nspasteboard.org), so managers that honour them do not save it to their history. Sayso writes it for this Mac only, so Universal Clipboard does not offer it to your other Apple devices.

With `inject.restore_clipboard = true` (the default), Sayso first keeps a copy of what was on the clipboard (every item and every type, such as text, rich text and images) in memory only, and puts it back 750 ms after the paste (`inject.paste_delay_ms`), which gives the app time to read the paste. The copy is never written to disk and never sent anywhere, and the restore is also for this Mac only. If anything is copied in those 750 ms, Sayso sees that the clipboard changed and leaves the new copy alone.

In these cases nothing is copied or put back, and your dictation stays on the clipboard (still marked):

- The clipboard holds a password manager's copy, or an earlier Sayso dictation that is still there, that is, an item marked `ConcealedType` or `TransientType`. Sayso does not read it at all, and your new dictation replaces it, so the password does not stay on the clipboard. Because every Sayso dictation carries these markers, an earlier dictation is never put back either.
- The clipboard holds more than 64 MB.
- The clipboard could not be read.
- A remote-desktop, screen-sharing or virtual-machine app is in front (for example Screen Sharing, Apple Remote Desktop, Microsoft Remote Desktop and Windows App, Citrix Viewer, Jump Desktop, Parsec, Royal TSX, NoMachine, TeamViewer, AnyDesk, VMware Fusion, Parallels, UTM, VirtualBox). These apps send your Mac's clipboard to the other machine on their own schedule, so a restore could reach it before the dictation does. To tell, Sayso reads the front app's bundle id at paste time; it is compared with a built-in list and not kept, logged or sent anywhere. An app missing from the list is treated like any other app.
- No text field has the keyboard focus (below).
- macOS does not let Sayso paste (from macOS 27.3 on, below).
- `inject.restore_clipboard = false`.

From macOS 27.3 on, a permission can be for chosen apps only, and macOS then drops Command-V without a word. So Sayso first asks macOS whether it may paste in every app. That is a question about Sayso's own permission, and nothing shows on the screen. When the answer is no, Sayso asks nothing about the app in front and sends no Command-V. The dictation stays on the clipboard and is kept like any other, the menu bar app says why and leads to the setup guide, and the history line records it (`code: copied_limited`, or `copied_not_allowed` when Sayso is not allowed at all; `sayso run` prints `copied:limited` or `copied:not-allowed`).

Before pasting, Sayso asks macOS about the element that has the keyboard focus, with the permission it has for pasting. (That is Accessibility, called Device Control and Data Access in macOS 27.0 to 27.2, and System & App Protection Override from macOS 27.3 on.) It reads four things: the element's role (for example "text area" or "list"), its text selection range, if it reports one, whether its value can be set, and the number that macOS gives to the app it belongs to (see Recording bar). It never reads the text. Where that selection range begins is a number, a count of characters: Sayso keeps it only so that Use Original (below) knows where the paste ended, hands it over right after Command-V and keeps it nowhere else, and `sayso run` drops it at once. It is not kept for an element whose role is a password field. Most password fields say so only in their subrole, which this question does not read: for those it is dropped half a second later, when Use Original names the field (below). (Use Original is the one time Sayso reads text in another app, and only when you ask.) Only when the answer is certain (the focused element is clearly not a place to type, such as a list or a button) does Sayso treat it as "no text field". Command-V is still sent, the dictation stays on the clipboard so you can paste it yourself, the menu bar app says "Copied. Press Command-V to paste." (Paste Last Transcript says the same), and the history line records it (`code: copied_no_field`; `sayso run` prints `copied:no-field`). An unclear answer (no answer within 0.2 s, an app that does not describe itself to Accessibility, an error) pastes and restores as usual. Turn the check off with `inject.detect_text_field = false`.

When Sayso runs from source without PyObjC, it falls back to `pbcopy`. That path cannot mark the text or tell whether you copied something, so it never puts the old clipboard back.

### Use Original

The menu bar app keeps your last paste in memory for [Use Original](docs/guide.md#use-original): the text it pasted, the words before clean-up, when it pasted them, and, when those words differ from the pasted text at all, if only in a capital letter or a full stop, where the paste ended (where the selection began right before the paste, from the question above, plus the length of the paste), which text field of which app had the keyboard focus half a second after the paste, once the app had taken it (or when you ask for the original, if that is sooner), and its insertion point then, kept only when it was exactly where the paste ended: the field and the app as macOS names them to Accessibility, where the paste ended and the insertion point as numbers, never the field's text. When the insertion point was anywhere else, or was not read, where the paste ended is dropped too. It keeps this with history off too. It is never written to disk, never logged and never sent anywhere, and it is gone when the next paste replaces it, when you delete that dictation or all of your history in the Sayso window (also after its original went in), and when Sayso quits. After `sayso wipe` in the terminal, Sayso does not use it again and drops it as soon as you ask for an original. One case is left: if the folder of the history does not exist, as when history has been off since before your first dictation, `sayso wipe` makes none and does not reach the running app. Quit Sayso to drop it. `sayso run` has no Use Original and keeps none of this.

Apart from the question before every paste (above), the one right after it (see Recording bar) and, half a second later, naming that field, reading its role and subrole (to leave a password field alone) and where its insertion point is (not even that for a password field, see below), Sayso reads nothing from the app until you ask for the original (its shortcut, Control-Command-Z unless you changed it, the recording bar's Use Original button, or Use Original in History). With a terminal in front (Terminal, iTerm2 and the like, told by the front app's bundle id) it reads nothing and only copies. When it does not know where the paste ended, it reads nothing either and only copies. Otherwise, through Accessibility, it asks whether the same field still has the keyboard focus and where the insertion point is, and, only when the insertion point is exactly where the paste ended, what the characters just before it are: exactly as many as it pasted, never the rest of the field. A field that macOS reports as a password field, or a field whose role or subrole it cannot read, is never read. Sayso compares those characters with what it pasted, in memory, and drops them. When they are the same, nothing is selected and the paste was less than a minute ago (time the Mac spent asleep counts), Sayso selects that text, checks once more right before Command-V that the same field has it selected, and pastes the original over it, by the same clipboard rules as a dictation (above). In every other case it changes nothing in the app: the original goes on the clipboard, marked like a dictation and for this Mac only, and Sayso says "Copied. Press Command-V to paste." Use Original in History copies the original the way its Copy button copies (see The Sayso window), unless it steps back to replace your last paste as above.

The shortcut is registered with macOS for Sayso alone, which needs no permission; macOS tells Sayso only that it was pressed, never any other key. While Sayso is ready, those keys go to Sayso in every app. To wait until you have let go of the shortcut before it pastes, Sayso reads which of Control, Option, Shift and Command are held down, and nothing else about the keyboard. Turn the shortcut off with `hotkey.use_original = ""`, or under Use Original shortcut in the Settings page of the Sayso window.

### Recording bar

After a paste, the recording bar says where your words went, for example "Pasted in Mail". It names an app only when Sayso is sure. The text field has said before the paste which app it belongs to, as a number that macOS gives to every running app (see Clipboard). Right after Command-V, Sayso asks through Accessibility once more which element has the keyboard focus, and takes only that number from it. For a web page, or the text of a message in Mail, it also asks which window the page is in, because macOS runs pages apart from their app. Your text is not read, and this needs no new permission. When both numbers are the same, the bar asks macOS for the name that belongs to it, in the language of your Mac. The name is shown and forgotten: it is not in `history.jsonl`, not in the counts and not in any log, and it is not sent anywhere. The number is never written down either. It stays in memory until the next paste, because Use Original goes into the same app. When the numbers differ, one of the two questions gets no answer, macOS has no name for the app, or the name is too long for the bar, the bar says only "Pasted". With `inject.detect_text_field = false` Sayso does not ask at all, so it names no app. With the recording bar off there is nothing to show, so Sayso does not ask again after the paste.

### Microphone

The microphone is open only while you dictate, or for half a second when you start a microphone check yourself: Test Microphone in Check Setup, or `sayso doctor` in the terminal. A check works out how loud the sound was and keeps no sound. (`sayso record-fixture`, a command for developers, opens the microphone after you press Enter and saves what it hears as a file.) For a dictation, Sayso opens the microphone when you press the key and closes it when the dictation ends: about 200 ms after you let go of the key (a 150 ms tail, `audio.post_release_ms`, plus the 50 ms release grace, so the end of your last word is kept), right after you stop a hands-free dictation, or at once when you press Esc or reach the time limit. When you let go or stop, it closes once the sound that is on its way has arrived: about 20 ms later with a MacBook's microphone, up to 0.15 s with a headset, about 0.3 s at the most. Between dictations no audio is captured at all and the macOS microphone indicator is off. In rare cases macOS does not let go of the microphone after a recording, and the indicator stays on. Sayso records nothing then. It says what happened and offers [Restart Sayso](docs/guide.md#restart-sayso). At start-up Sayso loads the audio library but opens no microphone. If the microphone has not opened and sent sound within about `audio.stall_seconds` of the key press (3 s, one limit for both), or you press Esc first, Sayso gives up on that press; a microphone that finishes opening after that is closed again at once, so it does not stay on between dictations. A Bluetooth headset is free to stay in its music mode between dictations.

In the menu bar app, a click on the recording bar opens the microphone too: it starts a hands-free dictation exactly as a tap on the key does, and the same rules apply (× or Esc cancels, Done or the key finishes). While you dictate, the bar works out how loud each block of audio is to draw its bars: one level, or a few for a long block. The levels are plain numbers in memory, replaced many times a second; they are never written to disk, never put in the history and never sent anywhere, and no audio is kept for them. With the bar set to Off (`recording_bar.show = "off"`) they are not computed at all.

To keep your first word, recording is armed before the microphone starts, so the very first sound the microphone delivers is kept. A recording stays in memory until it is transcribed; whether it is also saved to disk is covered under Recordings above. With `stt.transcribe_while_talking` on (Transcribe while talking in the Settings page of the Sayso window, off by default), a background thread also reads the recording in memory while you speak, to turn its finished parts into text early. It writes nothing to disk, and what it made is dropped when the dictation ends, transcribed or not. Turning it off there applies from your next dictation.

## 2. How long it is kept

Two settings under `[history]` in `~/.config/sayso/config.toml`:

| Setting | Meaning | New-config value |
|---|---|---|
| `recordings_days` | Days to keep recordings. 0 keeps them forever. | 3 |
| `history_days` | Days to keep history lines. 0 keeps them forever. | 90 |

`sayso init` writes this starter config if none exists. The app and `sayso run` write it on the very first run, when no config, history file or data folder exists yet. If the app could not, it writes it with your first choice in it. `sayso run` never seeds a path you give with `--config`.

An older config with no `history_days` keeps history forever. So does Sayso after you delete the settings file, until you choose again in Settings how long to keep it or run `sayso init`. A config with no `recordings_days` falls back to `keep_audio_days`, which is 3 by default. `keep_audio_days = 0` is the master off switch for audio: no new recordings are saved. Recordings already on disk stay until you run `sayso wipe`.

Sayso, the app as well as `sayso run`, prunes once when it is ready to dictate, and then every hour while it runs. As long as something keeps it from getting ready, for example a missing permission, it deletes nothing by itself. Pruning only deletes regular files that carry a name the recorder wrote, inside a real `recordings/` folder, history lines it can date, and the leftover file of a rewrite of the history that was interrupted (see [Deleting it](#4-deleting-it) below). A recording changed in the last hour is never deleted, so a dictation still in progress is safe. A history line with no usable date is kept as it is. A symbolic link, a folder, or any other file is left alone. A symlinked `recordings/` folder is never followed. Pruning never touches files outside the data folder.

A small `history.jsonl.lock` file sits beside the history file. It stops two Sayso processes from writing at once. Its date is when the history was last wiped or its file was made anew, so that the app can forget a text from before that. If the lock cannot be taken, a new dictation is still appended after a short wait so it is never lost. Pruning and wiping are skipped and say so.

## 3. What can leave your Mac

### Local mode (the default)

Nothing about your dictation leaves your Mac.

Sayso asks nobody whether there is a newer version. Open Download Page in its menu opens `https://github.com/syahi-labs/sayso/releases/latest` in your browser when you choose it, and at no other time. That is an ordinary visit to GitHub by your browser: Sayso sends nothing and adds nothing to the address.

One library Sayso uses, onnxruntime (it runs the voice-activity model for faster-whisper), has Microsoft usage telemetry built in. Sayso switches it off before the library loads, by setting `ORT_DISABLE_TELEMETRY=1` in its own process, in the app and in a pip install alike. So onnxruntime writes no device id and sends nothing to Microsoft.

The speech model is downloaded the first time you need it: the default whisper.cpp model from `models.syahi.sh`, our own domain, and the other speech models from Hugging Face (`huggingface.co`), as described below. Only the model files are downloaded. None of your audio or text is sent. After that, dictation works offline, apart from the two cases below in which a faster-whisper model already on your Mac makes Sayso ask Hugging Face again.

With whisper.cpp (the default, or `stt.backend = "whispercpp"`) the model is a single ggml file, one of the files of the official whisper.cpp repository on Hugging Face (`ggerganov/whisper.cpp`). It is fetched with a plain request that carries no user data and checked against a pinned SHA256 before it is used.

- The default model, `large-v3-turbo-q5_0`, comes from `https://models.syahi.sh/ggml-large-v3-turbo-q5_0.bin`, our own domain, served by Cloudflare. It is the official file, unchanged. Like any website, the host sees the request itself: your IP address, the time, which file you asked for (and, when a download resumes, from which byte) and the `sayso-model-fetch` User-Agent. Syahi does not turn on request logging for this host. If the download fails, Sayso says so and does not try another host, and it does not follow a redirect to one.
- The two other models you can choose in `stt.whispercpp_model`, `large-v3-turbo` and `medium-q5_0`, are not on our host. They come from the official repository on Hugging Face, at a pinned commit. Hugging Face, and the storage host it redirects to, see the same things about the request.

The model is kept in `~/Library/Application Support/Sayso/models` (or `stt.whispercpp_models_dir`, or `SAYSO_MODELS_DIR`) beside a small `whispercpp-last-load.json` that records only the model name and whether the GPU was in use. `sayso doctor` reads that file. `Sayso-offline.dmg` carries this model inside the app, so nothing is downloaded at all.

With faster-whisper (`stt.backend = "whisper"`; `"auto"` when whisper.cpp is not installed or does not load; and the local fallback of `"remote"`), the model is downloaded from Hugging Face once and then stays on your Mac. Hugging Face sees your internet address, the time, which model it was and the versions of the download tools. It does not get your voice, your text or your Hugging Face login. After that, Sayso loads the model from your Mac.

- The model is the Hugging Face repository that faster-whisper names for `stt.whisper_model`, for example `Systran/faster-whisper-medium`, or `mobiuslabsgmbh/faster-whisper-large-v3-turbo` for `large-v3-turbo`. It is kept in the Hugging Face cache, `~/.cache/huggingface/hub`, or where you have moved that cache with `HF_HUB_CACHE` (or its older name `HUGGINGFACE_HUB_CACHE`), `HF_HOME` or `XDG_CACHE_HOME`. Sayso looks for the model where huggingface_hub keeps it.
- The download tools are huggingface_hub and Python; each request names their versions. For files that Hugging Face keeps in its Xet storage, the helper hf_xet also sends its own version and a random number for that download session. Nothing about you.
- No Hugging Face login saved on your Mac goes along with any request: Sayso sets `HF_HUB_DISABLE_IMPLICIT_TOKEN=1`, and its model downloads pass `token=False` as well. huggingface_hub's own telemetry is off too: Sayso sets `HF_HUB_DISABLE_TELEMETRY=1`. A value you have set yourself for either variable is left alone.

A model that is already on your Mac still makes Sayso ask Hugging Face in two cases:

- **The model has no `tokenizer.json`**, the file that turns the model's numbers into words: a folder you named in `stt.whisper_weights`, or a repository you named in `stt.whisper_model`, without that file. faster-whisper then asks for the tokenizer of `openai/whisper-tiny` (`openai/whisper-tiny.en` for an English-only model) each time the model loads, and downloads it once. To avoid this, put the model's `tokenizer.json` in its folder. When you convert a model, `ct2-transformers-converter --copy_files tokenizer.json preprocessor_config.json` copies it, together with a second file that a large-v3 or turbo model needs.
- **The copy on your Mac does not load**, for example because a file in it is missing or damaged, or because a setting asks for something this Mac cannot do. Sayso then asks Hugging Face for the model again each time it tries to load it: when it starts or, with `stt.backend = "remote"`, each time the server does not answer. It downloads what is missing or newer there, which can be the whole model. It cannot repair a damaged file or change the setting.

<a name="smart-clean-up-optional"></a>

### Polished clean-up (optional)

If you choose Polished in the app, Sayso downloads one model file, about 400 MB, the first time: a plain request to `https://models.syahi.sh/sayso-smart-v3-q4_k_m.gguf`, our own domain, served by Cloudflare. Like any website, the host sees the request itself: your IP address, the time, and the `sayso-model-fetch` User-Agent. No audio and no text is sent, and Syahi does not turn on request logging for this host. The file is checked against a pinned SHA256 and size before it is used. It is kept in the same folder as the speech models. After that the clean-up runs on your Mac and your text goes nowhere. Choosing Polished again is not a download if the file is there. Writing `refine.backend = "smart"` into `config.toml` yourself downloads nothing: until the file is there, Sayso uses Light.

### Clean-up on your own server (optional)

If you set `refine.backend = "openai"` in the settings file or with `--set`, the raw transcript is sent to the server at `refine.base_url`, in a `POST /chat/completions` request that also carries the model name and the clean-up prompt. There is no default address. A server on your own Mac (`localhost`, `127.0.0.1`, `::1`) can use plain `http`. Any other host is your explicit choice, must use `https`, and receives your dictated text; Sayso refuses `http` to such a host. How that server stores or uses your text is its operator's choice, so read their policy first (a hosted API is a third party). A server on your own Mac can also send the text on by itself: Ollama does that with its cloud models. Sayso knows such a model only by its name, when the part after the last colon is `cloud` or ends in `-cloud`, as in `gpt-oss:120b-cloud`. Then `sayso doctor`, Check Setup and the Sayso window say that your dictations go to the cloud that runs it. For any other model they say that Sayso sends only to a server on this Mac: what that server does with your text, Sayso cannot see.

If the server needs a key, Sayso reads it from the environment variable named in `refine.api_key_env` (default `SAYSO_REFINE_API_KEY`) and sends it as a bearer token to that server only. The key is never read from the config file, never printed, and never written to `history.jsonl`. Proxy settings (environment variables and macOS system proxies) are ignored, and redirects are not followed, so the text and the key cannot be sent on to another host. Only the exact name `localhost` and the loopback addresses count as this Mac. `sayso doctor` asks the server for its model list (`GET /models`) and sends no dictation text. Warming up sends one token ("ok") to a server on your Mac and only the model list to any other.

### A remote backend (optional)

If you choose Your Server in Settings, or set `stt.backend = "remote"` in the settings file (the default is `"auto"`) or with `--set`, your audio goes to the server named in `stt.remote_url`. That is the Syahi API if you were given an invite, or any server you choose. The request carries your audio, the language, the clean-up mode, whether clean-up is wanted, the model name, and the transcription prompt. The prompt contains your vocabulary words, apart from Latin-only aliases, which stay on your Mac. A server that cleans up the text too, as the Syahi API does, sends back the finished text, and then no other clean-up runs.

Transcribe Again in the Sayso window sends the recording of that one dictation to the server you use now, in the same request as a dictation. That is so too for a dictation from before you chose the server. When the server gives no text, History says so and nothing else is tried.

At each start, in Check Setup and `sayso doctor`, and while Sayso waits for a server that is starting again, it also asks the server whether it is ready (`GET /health`). That request holds nothing of yours. If the server does not answer, the speech model on your Mac does the work instead, and `sayso run` first downloads it from Hugging Face if it is not there. `stt.remote_fallback = false` turns that off.

With a remote backend, how long the server keeps your audio and text is that server's choice. Read the privacy policy of whoever runs it before you use it. `refine.backend` and `stt.backend` can point at different machines.

Sayso has no default server. If `stt.remote_url` is empty, the remote backend refuses to start.

The address must use `https://`, unless the server is on your Mac (`localhost` or a loopback address such as `127.0.0.1` or `::1`), where plain `http://` is fine. Another computer on your home or office network needs `https://` too, and so does `0.0.0.0`. With `http://` to another computer, a user name or password inside the address, or a `?` or `#` in it, Sayso does not start: it says what is wrong and sends nothing. The server cannot move your audio to an unencrypted address: a redirect is followed only to `https://`, never from your Mac to another computer, and the recording is not sent on with it.

### Links

Two links open a page of ours on `github.com` in your browser: Learn More in the setup guide, and Open Download Page in the menu. Sayso adds nothing to them. GitHub sees what your browser sends to every website.

### If your Mac uses a web proxy

A web proxy is a machine that web requests go through. Offices often have one. It is set in System Settings or in the environment (`http_proxy`).

**A speech server on your own Mac**, at an address such as `http://127.0.0.1:8000` or `http://localhost:8000`: Sayso goes straight to it and never through the proxy. If the server answers with a redirect, Sayso does not follow it. This holds for every address that `sayso doctor` counts as local. Your Mac's own name on the network, such as `meera-mac.local`, does not count as local.

**A speech server on another machine:** its address uses `https://`, and Sayso uses the proxy that is set for `https`. Sayso may use the proxy even for a machine that System Settings lists as an exception, but not for one named in `no_proxy` in the environment. `sayso doctor` names the server and not the proxy.

Clean-up on your own server never goes through a proxy, on your Mac or elsewhere, and never follows a redirect.

### How to check

`sayso doctor` prints a `privacy` line that names every server on another machine that your dictation can be sent to. In local mode with no clean-up server it says `none: local only`. With a server on this Mac it says that Sayso sends only to that server, unless the clean-up model is one of Ollama's cloud models by its name: then it names the cloud that runs it.

## 4. Deleting it

In the Sayso window, Delete on one dictation removes that one line from `history.jsonl` (the file is rewritten with mode 0600 and every other line kept as it was) and the recording it names, if that recording is in the `recordings/` folder. A dictation and what Transcribe Again made of it name the same recording: it goes with the last of them. If that recording cannot be deleted, the window says so. Delete All History… in its Settings page does what `sayso wipe` does, after asking. If a file or folder could not be deleted, or a sound file among the recordings is not one that Sayso made, the window says how many files or folders stayed and where to look.

`sayso wipe` deletes the history file and every recording that carries a name the recorder wrote. If the Mac or Sayso stopped while Sayso was rewriting the history, a file with a name such as `history.jsonl.prune-tmpab12cd34` can be left beside it, with dictations in it: `sayso wipe` deletes that too, also when nothing else is there. It asks first. Use `--yes` to skip the question. It prints only counts. It does not touch your config, vocabulary or the said-again counts. Stop `sayso run` first. `sayso stats --reset` zeroes those counts.

After Delete, Delete All History… or `sayso wipe`, Copy Last Transcript, Paste Last Transcript and Use Original no longer offer what was deleted, even with history off, when they take the text from memory. ([Use Original](#use-original) above names the one case that `sayso wipe` does not reach.)

To keep less to begin with: set `history.enabled = false`, use `--no-history`, set `keep_audio_days = 0`, or lower `recordings_days` and `history_days`.

## 5. Contact

Questions or concerns: open an issue in this repository.
