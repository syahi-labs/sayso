# Settings

Most settings are in the [Sayso window](guide.md#the-sayso-window): choose Settings… in the menu. This page is about the settings file behind it, and about the choices that only the file has.

- [The settings file](#the-settings-file)
- [If you dictate only in English](#if-you-dictate-only-in-english)
- [A different style for each app](#a-different-style-for-each-app)
- [Your Dictionary file](#your-dictionary-file)
- [Where speech becomes text](#where-speech-becomes-text)
- [Transcribe while talking](#transcribe-while-talking)
- [Privacy settings](#privacy-settings)

Clean-up and the script of Hindi words have a page of their own: [Clean-up and Hindi words](clean-up.md).

## The settings file

Settings live in `~/.config/sayso/config.toml`. Sayso makes it so that only your account on the Mac can open it ([the exceptions](../PRIVACY.md#settings-file)). Every key and its default is in `src/sayso/config.py`.

Type a setting under its section (`enabled = false` under `[history]`, which the starter file has). If the file does not have that section, you can also type it on one line above the first section, the way it is named here: `hotkey.mode = "hold"`.

Use one way per section: with both, Sayso cannot read the file.

Override one key for a single run with `--set`, for example `--set hotkey.mode=hold`.

Some common settings:

| Setting | Default | What it does |
| --- | --- | --- |
| `hotkey.chord` | `"<fn>\|<alt_r>"` | The shortcut you hold or tap: Fn, or the right Option key. |
| `hotkey.mode` | `"auto"` | `auto`: hold to talk, or tap for hands-free. `hold`: only while you hold. `toggle`: press to start, press again to stop. |
| `audio.max_seconds` | `120.0` | The longest dictation. Sayso warns you 10 seconds before. |
| `audio.sound_effects` | `true` | The start and stop sounds. |
| `recording_bar.show` | `"always"` | `always`, `while_dictating` or `off`. |
| `refine.backend` | `"basic"` | The [clean-up](clean-up.md) level: `basic` is Light, `smart` is Polished, `none` is Off, and `openai` means your own server. Off in the Sayso window sets `refine.strength = "off"` instead, and that [wins over this setting](clean-up.md#off). |
| `refine.hindi_script` | `"devanagari"` | `devanagari` or `roman`. |
| `history.enabled` | `true` | `false` saves no text and no recordings. |
| `stt.language` | `"hi"` | `hi`: Hindi, English and a mix of both. `en`: [only English](#if-you-dictate-only-in-english). `auto`: the speech model guesses the language of every dictation. |
| `stt.backend` | `"auto"` | [Where speech becomes text](#where-speech-becomes-text). |

## If you dictate only in English

Sayso expects Hindi and English together. A very short English phrase, such as "Good night", can then come out in Hindi letters. If you never dictate in Hindi, set the language to English:

1. In the Sayso menu choose Settings…, open the Settings page and click Open Settings Folder.
2. Open the file `config.toml` with TextEdit.
3. Look for a line that says only `[stt]`. If there is one, type `language = "en"` on a new line right below it. If there is none, type `stt.language = "en"` on a new line at the very top of the file. If the file already has a line that begins with `language =` or `stt.language =`, change that one instead: Sayso cannot read a file that has two.
4. Save the file, then quit and reopen Sayso.

To go back to Hindi and English, delete that line, then quit and reopen Sayso.

## A different style for each app

You can tell Sayso to clean up differently in different apps, for example more formally in your mail app. When a dictation starts, Sayso looks at which app is in front and uses the style you set for it, else `refine.mode`. Styles change the text only with clean-up on [your own server](clean-up.md#clean-up-on-your-own-server) (`refine.backend = "openai"`) or a remote speech server that cleans up text.

In `~/.config/sayso/config.toml`:

    [refine]
    mode = "clean"

    [refine.apps]
    "com.apple.mail" = "formal"
    "com.tinyspeck.slackmacgap" = "clean"

- Keys are macOS bundle ids. Quote each key, since an unquoted `com.apple.mail = ...` is read as nested tables.
- Values are `clean`, `hindi`, `english` or `formal`. A bad key or value is a config error.
- Switching windows before the text lands does not change the style.
- `sayso styles` lists the table and the app in front now, without recording; `sayso styles --wait 5` waits 5 seconds first so you can switch to the app you want to check.
- `sayso once` always uses `refine.mode`, because no app is involved.
- Light treats every mode as `clean`, and Polished does `clean` only (in another mode it steps aside and the fallback cleans the text).
- Sayso uses the app only to pick the style, and never stores or sends which app it was. `history.jsonl` records the mode that was used.
- With [Hindi words in Roman script](clean-up.md#hindi-words-devanagari-or-roman-script), an app whose style is `hindi` keeps Devanagari.

## Your Dictionary file

`~/.config/sayso/vocabulary.txt` holds one word or phrase per line. These words are added to the speech model's prompt. They are a hint: the model can still spell one in another way. Lines starting with `#` are comments.

The model can read only so much of a hint: about 35 single names in English letters, or about 20 first and last names. In Hindi letters about half as many fit, and a name that also has a Hindi spelling takes the room of three or four. When your list is longer, the words at the end of the file count, so the ones you added last, and the starter words at the top are the first to go. A word that stands twice counts at its first place, so to bring an old name back, move its line to the end. `uv run sayso vocab` shows how many words and spellings are left out.

A name you write in English letters is the same name in Hindi ones. With `Sagar` in the file, "सागर को call करो" comes out as "Sagar को call करो". A name that the speech model wrote in pieces counts too: with `Rampur` in the file, राम पुर becomes Rampur. It works for names of up to three words that are spelled the way they sound, and for many English words, however long the file is. How to write them:

- One capital for each word: `Ravi`, not `RAVI`. Up to four capitals are read as letters, such as `GST` and `KPI`, which come back from जीएसटी and केपीआई. `PC` (पीसी), `CD` (सीडी), `CT` (सीटी), `PT` (पीटी), `PK` (पीके), `GK` (जीके), `BV` (बीवी) and `TK` (टीके) do not: that spelling counts as an everyday Hindi word. Nor does `JW` (जेडब्ल्यू), which begins like a Z (जेड). Letters written apart count too (जी एस टी), unless they are words as well: पी के आई can mean "came after a drink", so `PKI` comes back from पीकेआई only.
- First and last name on one line, then the whole name changes: with `Asha Sharma`, आशा शर्मा becomes Asha Sharma. A full name counts as a whole, so add the first name on its own line too if you say it alone.
- When a word changes and should not, add it in Hindi letters too: with both `Vishal` and `विशाल` in the file, विशाल stays as the speech model wrote it.

These stay as the speech model wrote them:

- An everyday Hindi word that sounds like a name: रही with `Rahi` in the file, and also खुशी, आशा, पूजा, सीमा or विकास, which people say for the thing as well as for the person. When जी follows, it is the person: "खुशी जी" becomes "Khushi ji". Only family words such as नाना and दादा stay with जी too. Names that hardly anybody says for anything else, such as सागर, ज्योति or विजय, do change.
- A name in a fixed phrase, where it names nobody: "हार्दिक शुभकामनाएँ", "पूजा अर्चना", "भविष्य निधि", "विशाल रैली". So does a god's name in a greeting or a festival: "जय श्री राम", "राम नवमी". And so does a card or a city where it is an everyday word: with `Aadhaar` in the file, "के आधार पर" (on the basis of) stays and "आधार कार्ड" changes.
- A word that sounds like two names in the file: मीरा with both `Meera` and `Mira`.
- A word that only reads like a short word in capitals: ईद with `ID`, or गेट with `GATE`.
- A word with an ending written on it (सागरको), and one whose English spelling has another sound: बनर्जी and `Banerjee`, वर्मा and `Verma`, कृष्ण and `Krishna`, शिव and `Shiva`, टेम्पलेट and `template`.
- Every word in an app whose [style](#a-different-style-for-each-app) is `hindi`.

When one of them should change all the same, write an alias line. When the speech model writes one of the spellings on the right, Sayso puts the name on the left in its place every time: `@Khushi = खुशी` changes every खुशी.

    @Meera Iyer = मीरा अय्यर, मीरा आयर
    @Kavya Labs = काव्य लैब्स !fuzzy

`!fuzzy` also accepts a spelling one edit away. `!before(word)` and `!after(word)` limit an alias to a context. Run `uv run sayso vocab --check` to see problems in the file.

The Dictionary page starts empty: the list is yours. A new file already holds 11 starter words, everyday ones such as payment and meeting and our own name, Syahi. They are only hints, and you can delete them. (The [Roman script step](clean-up.md#hindi-words-devanagari-or-roman-script) has a word list of its own, which knows some common app names.)

The Dictionary page of the Sayso window edits this same file. A word it adds gets a comment line above it, such as `# sayso: added by you 2026-12-21`, so the page can say where the word came from. Remove the comment and the word stays; it is then listed as added by you.

Save the file as plain text in UTF-8. When Sayso cannot read it (it is damaged, saved in another encoding, or Sayso may not open it), Sayso says so and dictates without your words. It leaves the file as it is, and the Dictionary page says what is wrong and what to do. Once the app can read the file, your next dictation uses the words, with no restart.

A new file says `# sayso: format 1` at its top; any other format there means that a newer Sayso wrote the file, and an older one then uses the words it can read, never changes the file, and says so on the Dictionary page.

## Where speech becomes text

Sayso runs whisper.cpp on the Mac GPU through Metal, which is fast. The app includes it. From source without the `whispercpp` extra, it falls back to faster-whisper on the CPU, which is much slower. `sayso doctor` says which engine is in use and why.

`stt.backend` picks the way.

- **Automatic (the default).** `stt.backend = "auto"`. whisper.cpp on the Mac GPU, and faster-whisper on the CPU when pywhispercpp does not import. The fallback is logged once and `sayso doctor` explains it. Your audio stays on this Mac either way.
- **Local on the CPU.** `stt.backend = "whisper"`. faster-whisper always. Your audio stays on this Mac. History has no Transcribe Again with it, and does not list [dictations that went wrong](guide.md#history): faster-whisper cannot stop part way when you start a new dictation.
- **Local on the Mac GPU.** `stt.backend = "whispercpp"`. whisper.cpp always, through Metal, and its default model is 574 MB. Your audio stays on this Mac. The Sayso app already includes it; from source, install it first:

      uv sync --extra whispercpp --extra smart
      uv run sayso run --set stt.backend=whispercpp

- **Syahi API.** `stt.backend = "remote"`. Audio goes to a server you name in `stt.remote_url`, which must use `https://` unless it is on this Mac. The server's certificate has to come from a public authority. One you made yourself is refused. Sayso ships with no server address built in. If you choose this backend and leave the address empty, Sayso refuses to start and tells you why. The Syahi API is invite-only for now.

### The speech model on the Mac GPU

The first run downloads the default model from `models.syahi.sh` (only the model file; no audio or text is sent) and checks it against a pinned SHA256 before using it. It is the file of the official whisper.cpp repository, passed on unchanged.

Models are kept in `~/Library/Application Support/Sayso/models`; change that with `stt.whispercpp_models_dir` or the `SAYSO_MODELS_DIR` environment variable.

`stt.whispercpp_model` picks `large-v3-turbo-q5_0` (the default), `large-v3-turbo` (16-bit, 1.6 GB) or `medium-q5_0`; those last two are downloaded from the official whisper.cpp repository on Hugging Face. `stt.whispercpp_gpu = false` keeps it on the CPU.

`sayso doctor` says whether the model is there and whether Metal was in use the last time it loaded.

The offline installer carries the default model inside the app, and the app uses that file before it downloads anything.

All the same guards run on both local backends.

How Sayso drops a stock phrase that the speech model made up over silence is in [For developers](developers.md#stock-phrases-over-silence).

## Transcribe while talking

Off by default. It turns the finished parts of a long dictation into text while you are still speaking, so after you let go of the key only the last part is left to do.

Turn it on under Speech in the Settings page of [the Sayso window](guide.md#the-sayso-window): it applies from your next dictation, with no restart, and a recording under way finishes the way it started. In the settings file it is `transcribe_while_talking = true` under `[stt]`, read when Sayso starts.

It applies where Sayso already splits a dictation at pauses: 20 s or more, `stt.language` Hindi or auto, on the Mac GPU. Each part done early is first given its language, Hindi or English, the way Sayso picks it after you let go, and is turned into text in that language.

It does nothing while speech runs on your server, with an `audio.sample_rate` other than 16000, or with an `audio.max_seconds` of 20 or less. It also does nothing with `stt.chunk_language = "configured"` together with `stt.language = "auto"`, where each part is left to whichever language the speech model picks for it.

Where it can do nothing, the switch is dimmed, a note says why, and your choice is kept.

A part done early is used only where it matches the final split exactly and was done in the language picked for that part after you let go, so it is the same decode, of the same audio with the same settings, that would run after you let go; anything uncertain is done again after you let go, as today.

That is not a promise of the same text: the speech model's default decoding is not fully repeatable (whisper.cpp's beam search draws its candidates at random, and a decode that fails its checks is done again by sampling), so the same dictation can come out a little differently from one run to the next, with the setting on or off.

Esc stops the early work at once and throws it away. Nothing extra is kept: no audio goes to disk, the early text is dropped when the dictation ends, and `history.jsonl` gets only counts, timings, one short reason word (`fallback`, such as `boundary_moved` when a part done early did not match the final split) and two yes/no fields (`failed`: an early decode raised; `wait_unused`: Sayso waited for a part and then did not use it), never text.

It stays off by default until a maintainer's check with the real model on a Mac passes: with repeatable decoding the text must be exactly the same, and with the default decoding the transcripts with the setting on must be no farther from those with it off than those are from each other, beyond what chance explains (see docs/maintainers.md).

## Privacy settings

In local mode, which is the default, your audio and text stay on this Mac. The microphone is open only while you dictate or test it. For a dictation it opens when you press the key and closes when the dictation ends (about 0.2 s after you let go, up to 0.35 s with a headset), so between dictations nothing is captured and the macOS microphone indicator is normally off ([when it stays on](guide.md#restart-sayso)). A test takes half a second. There is no analytics, no crash report and no update check. Downloading a model sends no audio and no text. Your dictation history is a plain file on your Mac that you can turn off or wipe. The details, including what the optional backends send, are in [PRIVACY.md](../PRIVACY.md).

- In local mode, your audio stays on this Mac.
- The microphone is open only while you dictate or test it. Between dictations nothing is captured.
- The paste goes through the clipboard. Your previous clipboard is kept in memory only and put back after the paste, except a password manager's copy, which is never read or put back. Your dictation is marked so clipboard managers skip it, and it is not sent to your other devices through Universal Clipboard.
- No analytics, no crash reports, no update check.
- `~/.local/share/sayso/history.jsonl` holds your dictated text, with file mode 0600. Turn it off with `history.enabled = false`. Wipe it with `sayso wipe`.
- `~/.local/share/sayso/fix-counts.json` holds counts only: how many dictations were pasted and how many you said again within 30 seconds. No text. Zero it with `sayso stats --reset`.
- Recordings are kept for 3 days and history for 90 days on a new config. Change `recordings_days` and `history_days`, or set `keep_audio_days = 0` to save no audio. [Transcribe Again](guide.md#history) in History needs the recording.
- `sayso doctor` prints a `privacy` line that names every server on another machine that your dictation can be sent to.
