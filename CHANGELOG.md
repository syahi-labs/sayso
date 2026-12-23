# Changes

What is new in each version of Sayso, in plain words. The newest version is at the top.

## 0.1.0 (not released yet)

The first version for everyone.

### What it does

- Hold Fn (or the right Option key), speak, let go, and your words are pasted where you are typing. Tap for hands-free. Esc cancels.
- English, Hindi and Hinglish. Hindi words come out in Devanagari or in Roman script, as you choose.
- Speech becomes text on your Mac. After the speech model is there, no internet is needed.
- Clean-up in two tiers: Basic, built in, and Smart, an optional download for Apple Silicon Macs.
- Ranges and minus signs stay in numbers: 5-6, -5.
- Use Original brings back the words before the clean-up.
- The Sayso window: History with search, your Dictionary, Styles and Settings.
- A recording bar that shows when Sayso listens, works, and is done.
- A setup guide, and Check Setup for when something does not work.

### Good to know

- Apple has not checked this version (it is not notarised), so the first open needs [Open Anyway](docs/install.md#4-open-anyway).
- The installers are for Apple Silicon Macs. On an Intel Mac, [run Sayso from source](docs/developers.md#install-from-source).
- After an update, macOS may ask for the permissions again.
- Clean-up with `refine.backend = "ollama"`, which test versions had, is gone. [Your own server](docs/clean-up.md#clean-up-on-your-own-server) does the same job.
- A speech server on another computer needs an address that starts with `https://`. Plain `http://` is for a server on this Mac.
- The Mac app's default speech model is downloaded from `models.syahi.sh`. It is the official whisper.cpp file, checked before it is used.
- [PRIVACY.md](PRIVACY.md#every-connection-sayso-can-make) has one table of every connection Sayso can make, and how to keep each one off.
