<div align="center">

<img src="docs/images/icon-1024.png" alt="" width="96">

# Syahi Sayso

**Hold a key, speak, and your words appear where you are typing.**<br>
A free Mac app for English, Hindi and Hinglish. It works on your Mac, not on a server.

English · [हिन्दी](README.hi.md)

<picture>
  <source media="(prefers-reduced-motion: reduce) and (prefers-color-scheme: dark)" srcset="docs/images/hero-still-dark.png">
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/images/hero-still-light.png">
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/hero-dark.gif">
  <img alt="Someone holds the Fn key and says: um, kal ki meeting chaar baje shift kar do aur client ko mail kar dena. A small bar shows that Sayso is listening. They let go, and the sentence appears in a note, without the um." src="docs/images/hero-light.gif" width="680">
</picture>

<sub>A drawing with the app's own recording bar. The note stands for any app you type in.</sub>

<a href="https://github.com/syahi-labs/sayso/releases/latest"><img src="docs/images/download.png" alt="Download Sayso for Mac" width="260"></a>

For Macs with an M1 chip or newer, macOS 14 or later.

</div>

<!-- At v0.1.0: take out this comment and the last two lines of the box below. The version line stays (docs/maintainers.md, "Version bump"). -->
> Early beta, version 0.1.0.dev0.
>
> **The first download is not out yet.** Until then the button opens an empty page.

## Start in three steps

1. **Download and install.** Click the button above. On the page that opens, under Assets, click `Sayso.dmg` (about 68 MB). Open the file and drag Sayso to Applications.
2. **Open it, and allow it once.** Apple has not checked Sayso yet, so your Mac stops it the first time. Close the message with Done or Cancel, never with Move to Trash. Then open System Settings > Privacy & Security, scroll down, click **Open Anyway** and confirm.
3. **Follow the guide.** Sayso asks for the Microphone, Accessibility and Input Monitoring, and says why it needs each. (In macOS 27.0 to 27.2, Accessibility is called "Device Control and Data Access". From macOS 27.3 on, it is called "System & App Protection Override".) It downloads its speech model once (574 MB) and lets you try it.

Now hold the **Fn** key (the Globe key), speak, and let go. No Fn key? Use the right Option key. To speak without holding, tap the key, and tap again when you are done. Esc cancels.

No internet on your Mac? `Sayso-offline.dmg` (about 609 MB) has the speech model inside. [Every step in detail](docs/install.md)

## What you get

- **It works where you type:** mail, chat, notes, your browser.
- **It tidies up.** "Um" and "uh" go. Capitals, spaces and full stops are put right. Your own words stay.
- **Hindi your way:** in Devanagari, or in Roman script, the way you text.
- **Your original is safe.** Press Control-Command-Z to get back the words before the clean-up.
- **It can learn names.** Add them to the Dictionary, so Sayso gets them right more often.
- **You can find it again.** History keeps what you said, on your Mac.

| | What Sayso hears | What it writes |
| --- | --- | --- |
| English | um, can you send me the uh pricing sheet before lunch? i have a call at three | Can you send me the pricing sheet before lunch? I have a call at three. |
| Hindi | उम्म आज शाम को पानी नहीं आएगा, टंकी भर लेना | आज शाम को पानी नहीं आएगा, टंकी भर लेना। |
| Hinglish | um, कल की meeting चार बजे shift कर दो और client को mail कर देना | कल की meeting चार बजे shift कर दो और client को mail कर देना। |
| Hinglish, in Roman script | um, कल की meeting चार बजे shift कर दो और client को mail कर देना | Kal ki meeting chaar baje shift kar do aur client ko mail kar dena. |

<sub>Made-up sentences. They show the tidying, when Sayso has heard every word right.</sub>

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/history-dark.png">
  <img alt="The Sayso window with History open: a search box and a list of dictations in English and Hinglish, each with Copy, Paste, Show Original and Delete" src="docs/images/history-light.png" width="760">
</picture>

</div>

## Your privacy

Your voice becomes text on your Mac, and both stay there unless you set up a server. The microphone is open only while you dictate or test it, and there is no account, no advertising and no tracking. Sayso keeps your text for 90 days and the recordings for 3 days, in files on your Mac, and you can delete them or turn this off. [Read the full privacy page](PRIVACY.md)

## What you need

- A Mac with an M1 chip or newer. Sayso does not run on [Intel Macs](docs/install.md#intel-macs).
- macOS 14 or later.
- Internet once, for the speech model. After that Sayso works offline. `Sayso-offline.dmg` has the model inside.

## Good to know

Sayso is young. Today:

- It mishears sometimes, most of all names and noisy rooms. Read your text before you send it.
- With Hindi in Devanagari, an English word can come out in Devanagari too, such as मीटिंग for "meeting". Roman script brings back many common ones, and so does your [Dictionary](docs/settings.md#your-dictionary-file) for many words you add to it.
- Sayso expects Hindi and English together, so a very short English phrase can come out in Hindi letters. If you dictate only in English, [tell Sayso so](docs/settings.md#if-you-dictate-only-in-english).
- A question can end with a full stop instead of a question mark.
- After an update, your Mac may ask you to [allow Sayso again](docs/install.md#after-an-update).
- One dictation can be up to two minutes long.

## Help and questions

- Something does not work? Click the small microphone at the top of your screen and choose **Check Setup**. It says what to do. Sayso does not open at all? [Look here](docs/install.md#4-open-anyway).
- Want to know more? [Using Sayso](docs/guide.md) · [Clean-up and Hindi words](docs/clean-up.md) · [Settings](docs/settings.md)
- Found a mistake, or have an idea? [Tell us here](https://github.com/syahi-labs/sayso/issues/new/choose), with a free GitHub account. Everyone can read what you write there, so leave out private text and recordings.

## For developers

Sayso is written in Python. Speech runs on whisper.cpp, on the Mac's graphics chip. [Run it from source](docs/developers.md) · [Contribute](CONTRIBUTING.md) · [Changes](CHANGELOG.md) · [Report a security problem](SECURITY.md)

## Licence

Free and open source, under the [Apache License 2.0](LICENSE), with a short [NOTICE](NOTICE). Parts made by others are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
