# Changes

What is new in each version of Sayso, in plain words. The newest version is at the top.

## 0.1.0 (not released yet)

The first version for everyone.

### What it does

- Hold Fn (or the right Option key), speak, let go, and your words are pasted where you are typing. Tap for hands-free. Esc cancels.
- English, Hindi and Hinglish. Hindi words come out in Devanagari or in Roman script, as you choose.
- Speech becomes text on your Mac. After the speech model is there, no internet is needed.
- Three levels of clean-up: Off, Light, which is built in, and Polished, an optional download.
- Ranges and minus signs stay in numbers: 5-6, -5.
- A name in your Dictionary keeps its spelling in a Hindi sentence too: सागर becomes Sagar. [Which words stay](docs/settings.md#your-dictionary-file).
- Use Original brings back the words before the clean-up.
- The Sayso window: History with search, your Dictionary, Styles and Settings.
- Transcribe Again in History: Sayso listens once more to a dictation it got wrong, or could not turn into text, with the settings you have now.
- A recording bar that shows when Sayso listens, works, and is done.
- A setup guide, and Check Setup for when something does not work.
- When macOS does not let go of the microphone after a recording, Sayso says so and offers [Restart Sayso](docs/guide.md#restart-sayso).
- When the microphone is interrupted while you speak, by a headset that disconnects or another app that changes its settings, Sayso ends the recording, pastes what it has and says that some of the text may be missing or wrong.

### Good to know

- Apple has not checked this version (it is not notarised), so the first open needs [Open Anyway](docs/install.md#4-open-anyway).
- Sayso needs an Apple Silicon Mac (M1 or later). It does not run on [Intel Macs](docs/install.md#intel-macs).
- After an update, macOS may ask for the permissions again.
- Clean-up with `refine.backend = "ollama"`, which test versions had, is gone. [Your own server](docs/clean-up.md#clean-up-on-your-own-server) does the same job.
- With a long Dictionary the words at the end of the file count, the ones you added last. A file that a test version made still says the opposite at its top, so move the names that matter most to the end.
- A speech server on another computer needs an address that starts with `https://`. Plain `http://` is for a server on this Mac.
- The Mac app's default speech model is downloaded from `models.syahi.sh`. It is the official whisper.cpp file, checked before it is used.
- [PRIVACY.md](PRIVACY.md#every-connection-sayso-can-make) has one table of every connection Sayso can make, and how to keep each one off.
