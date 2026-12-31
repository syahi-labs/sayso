# Using Sayso

How to dictate, what the bar and the menu show, and what is in the Sayso window. New here? [Install Sayso](install.md) first.

- [Dictate](#dictate)
- [The menu bar icon](#the-menu-bar-icon)
- [The menu](#the-menu)
- [The recording bar](#the-recording-bar)
- [Restart Sayso](#restart-sayso)
- [Use Original](#use-original)
- [The Sayso window](#the-sayso-window)
- [When a change applies](#when-a-change-applies)

## Dictate

| Gesture | What happens |
| --- | --- |
| Hold Fn (the Globe key) | Records while you hold. Let go, and the text is pasted. |
| Tap Fn | Starts a hands-free recording. Tap again to stop and paste. |
| Esc | Cancels the recording. The audio is thrown away. |

On a keyboard without Fn, use the right Option key the same way.

If the Globe key also opens the emoji picker, go to System Settings > Keyboard and set "Press Globe key to" to "Do Nothing".

Sayso pastes the text where your cursor is, then puts your previous clipboard back. If no text field has the focus, the text stays on the clipboard and the menu says "Copied. Press Command-V to paste." From macOS 27.3 on, macOS can also refuse the paste, when Sayso is allowed for chosen apps only or not at all. The text is on the clipboard then too, the dictation is kept like any other, and the menu says "Copied, not pasted" and leads to the [setup guide](install.md#5-the-setup-guide).

A sentence that mixes Hindi and English usually keeps each word in its own script, or, if you choose, comes out the way you would text it: Hindi words in Roman letters, English words in English. See [Hindi words](clean-up.md#hindi-words-devanagari-or-roman-script).

Sayso catches a sentence the speech model said twice, a stock phrase it made up over silence, and a clean-up step that would drop, add or reorder words. When a guard trips, you get the plain transcript, not a made-up one.

## The menu bar icon

Sayso has no Dock icon. It lives in the menu bar as a small microphone.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/icons-dark.png">
  <img alt="The five menu bar icons, left to right: outline, solid with sound arcs, outline with three dots, outline with a dot at its top right, outline with a line through it" src="images/icons-light.png" width="390">
</picture>

- Outline: ready. Hold the key to talk.
- Solid with sound arcs: listening.
- Three dots: transcribing.
- A dot at the top right: setup is not finished. Open the menu and choose Finish Setup.
- A line through it: something needs you. Open the menu and it says what.

A soft sound plays when recording starts and another when it stops. A dictation that heard no speech makes no sound, and the menu says "No speech detected".

The sounds play at your Mac's alert volume; turn them off with Sound Effects in the menu. If "Play user interface sound effects" is off in System Settings > Sound, Sayso's sounds are off too.

## The menu

The menu has, from top to bottom:

- What Sayso is doing now. When something goes wrong the menu says so in plain words and offers the fix.
- Paste Last Transcript and Copy Last Transcript: from your history. With history off, or when your last dictation could not be saved there, it is the last one since Sayso started.
- The clean-up level: Light or Polished, or a line that says clean-up runs on your own server. See [Clean-up](clean-up.md).
- Where speech runs.
- Open at Login.
- Sound Effects.
- Check Setup. It does not touch the microphone unless you click Test Microphone.
- The Setup Guide.
- Settings… (Command-Comma). It opens [the Sayso window](#the-sayso-window).
- About Sayso, Open Download Page (it opens the [latest release](https://github.com/syahi-labs/sayso/releases/latest) in your browser) and Quit Sayso (Command-Q).

How often you said a dictation again is in `sayso stats` ([commands](developers.md#command-line)), not in the menu.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/check-setup-dark.png">
  <img alt="The Check Setup window. No microphone was found and another app has Secure Keyboard Entry on. Accessibility, Input Monitoring and Speech are fine." src="images/check-setup-light.png" width="480">
</picture>

## The recording bar

A small dark bar sits at the bottom of the screen the pointer is on, just above the Dock. At rest it is a thin sliver; point at it to see the shortcut. While you dictate it grows and shows:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/bar-dark.png">
  <img alt="The recording bar in six states: a thin sliver at rest; bars and a timer while listening; the same with a cancel button and Done in hands-free mode; Transcribing; Pasted in Mail, 13 words, with a Use Original button; Copied. Press Command-V to paste." src="images/bar-light.png" width="480">
</picture>

- Listening: bars that follow your voice, so a silent microphone shows at once, and a timer. Point at it for a cancel button (×).
- Hands-free mode: the same, with × to cancel and Done to finish.
- Transcribing…, then where the text went and the number of words, for example "Pasted in Mail" and "12 words", and it shrinks back. It says only Pasted when Sayso is not sure which app got the text (you changed apps in that moment, for example, or the app did not say which field has the focus), or when the name is too long for the bar. When clean-up changed your words, this stays a little longer with a Use Original button (see [Use Original](#use-original)).
  A change to capital letters, punctuation such as the end mark, or extra spaces alone does not count. A question mark that is new or gone does, and so do a number's point, minus or percent sign and a full stop right before a word, as in `.env`. For a change that does not count, the Use Original shortcut still puts the original back.
- No speech detected, when it heard only silence, or Nothing pasted, when it heard only filler words or was too unsure of what it heard to paste it.
- Copied. Press Command-V to paste, when no text field had the focus. The dictation stays on the clipboard.
- The microphone was interrupted. Some of the text may be missing or wrong. Sayso says this when the microphone stops giving the right sound while you speak: your headset disconnects, for example, or another app changes the microphone's settings. It ends the recording there and pastes what it has. The menu and History say it too.
- No original to use, Original already in place, or Could not use the original, for a moment after a [Use Original](#use-original) that had nothing to do or failed.
- A problem, such as No microphone found, with one Fix… button. "Copied, not pasted" is one too: macOS did not let Sayso paste, and the dictation is on the clipboard. When macOS did not let go of the microphone, the button is [Restart Sayso](#restart-sayso).

### Click it and move it

Click the resting bar to start hands-free mode. Esc or × cancels, Done or the shortcut finishes. Drag the bar to the left or right of the bottom edge, or back to the centre, and Sayso remembers where.

The bar never takes the keyboard focus from the app you are typing in, and it stays out of apps in full screen.

With Reduce Motion on (System Settings > Accessibility > Display), the bars stand still.

VoiceOver reads out each change once the microphone has closed (Transcribing…, Pasted, a problem), never while it is listening, so it is not recorded; the bar's buttons are in its Actions.

### Hide it

To hide it, right-click the resting bar and choose Hide for 1 Hour (it still appears while you dictate), or, under Recording bar and sound effects in the Settings page of the Sayso window, choose Only While Dictating or Off. Off removes it completely.

The setting is `recording_bar.show` (`always`, `while_dictating` or `off`) in the settings file, where the bar's place is `recording_bar.position` (`centre`, `left` or `right`). Set `recording_bar.hide_from_screen_sharing = true` to leave it out of screen sharing and screen recordings.

The bar reads the microphone level only to draw it: the level is worked out on this Mac and never saved.

## Restart Sayso

In rare cases macOS does not let go of the microphone after a recording. The microphone light stays on, and Sayso can't hear you any more. A few seconds after that recording Sayso says so, in the menu and on the recording bar, and offers one button: Restart Sayso. It also says when your last dictation is safe, because it was pasted or is on the clipboard for you to paste, and when it is still being transcribed. If no speech was heard, something went wrong, or Sayso was not sure what you said, the menu says so.

Click Restart Sayso, and Sayso closes and opens again. A dictation that is still being transcribed is finished and pasted first. If it fails, or Sayso is not sure what you said, Sayso says why and stays open, and you can click Restart Sayso again. Your settings and your history stay as they are. A download that was running stops: start it again, and it goes on from where it was. Only your click does this: Sayso never restarts by itself.

When a dictation is still not finished after several minutes, Sayso says so, and your next click restarts it without that dictation. It is not pasted then, and History lists it only if it finished while Sayso was closing. Its recording stays on your Mac [as long as any other](settings.md#privacy-settings).

If macOS lets go of the microphone after all, the message goes away and you can dictate again. If you pressed your key in between, the menu says that it heard nothing, "No sound from the microphone", until your next dictation.

## Use Original

When clean-up changed your words, you can have them back as you said them. Press Control-Command-Z, or click Use Original on the recording bar right after the paste.

Sayso knows where its paste ended: right before every paste it already asks Accessibility where the selection in the field begins, and the paste ends there plus its own length. It first checks, through Accessibility, that the insertion point is exactly there, with the text it just pasted right before it and nothing selected, in the same field of the same app, and that the paste was less than a minute ago (time the Mac spends asleep counts). Only then does it select that text, check once more that the same field has it selected, and paste the original over it.

If anything has changed (you typed, clicked somewhere else, even just after the same words earlier in the text, or moved to another app), Sayso changes nothing in the app: the original goes on the clipboard and Sayso says "Copied. Press Command-V to paste."

In a terminal (Terminal, iTerm2, Warp, Ghostty and the like) it always copies, because there a paste goes in at the prompt instead of replacing anything. It also only copies when it could not tell where the selection began, for example with `inject.detect_text_field = false`, which turns that question off.

It never removes text by sending Delete or Backspace, and it never reads a field that macOS reports as a password field.

When there is nothing to use (no original, or it is already in place), or it could not be used, the recording bar says so for a moment.

History has it too: click Show Original on a dictation, then Use Original under the original. For your last paste it works as above; for any other dictation it copies the original, the way Copy does. A dictation that wrote its Hindi words in Roman script gets its original back in Roman script too: see [Hindi words: Devanagari or Roman script](clean-up.md#hindi-words-devanagari-or-roman-script).

### The shortcut

Control-Command-Z is not in Apple's list of Mac keyboard shortcuts. Command-Z is Undo and Shift-Command-Z is Redo, and the Control key keeps this one apart from both.

Sayso registers the shortcut with macOS for itself, which needs no permission, and only while it is ready to dictate. While Sayso is ready, Control-Command-Z goes to Sayso in every app: an app's own Control-Command-Z, in its menus or set under App Shortcuts in System Settings, stops working, and Sayso cannot tell.

If an app you use has its own Control-Command-Z, choose Control-Shift-Command-Z or Off. Change it or turn it off under Use Original shortcut on the Settings page of the Sayso window, or with `hotkey.use_original` in the settings file (for example `"<ctrl>+<shift>+<cmd>+z"`, or `""` for none). A change applies at once.

If another app has already registered the same shortcut for itself, Sayso leaves it to that app and the Settings page says so. A setting Sayso cannot use, or one that is also your dictation shortcut, only leaves Use Original without a shortcut, and the Settings page says why; dictation works as before.

The shortcut is part of the menu bar app; `sayso run` has none and does not read the setting.

## The Sayso window

Choose Settings… in the menu (Command-Comma), or open Sayso again from Finder or Spotlight while it runs, and the Sayso window opens. It is a normal Mac window: resize it and move it, and it opens the same size and in the same place next time. Command-1 to Command-4 switch between its four pages.

### History

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/history-dark.png">
  <img alt="The History page: words, time saved and dictations this week, a search box, and dictations from today. The first one shows its original, in Devanagari, under the pasted Roman text." src="images/history-light.png" width="760">
</picture>

This week's numbers (words, time saved and dictations, all counted on this Mac from your history file), a search box, and your dictations grouped by day.

Each one has Copy, Paste (Sayso steps back so the text goes to the app you were in), Show Original (the words before clean-up, when the history has them, with [Use Original](#use-original) under them) and Delete.

When clean-up took words out, a line under the text names up to five of them, for example "Clean-up removed: um, matlab"; when it changed words, the line says "Clean-up changed some words". Punctuation, capital letters, Roman script and names spelled your way from the Dictionary do not count as changes.

Transcribe Again is there while the recording of a dictation is still on your Mac, which is three days unless you [changed that](settings.md#privacy-settings). Use it when Sayso heard something wrong, for example after you added a name to your Dictionary. Sayso listens to the recording once more with the settings you have now (language, Dictionary and clean-up) and puts the new text at the top, marked "Transcribed again". Nothing is pasted and your clipboard stays as it is: copy or paste the new text from there. The old text stays too, and the numbers count the dictation once.

A new dictation always goes first. When you press your key meanwhile, Sayso stops transcribing the recording and History says so. Choose Transcribe Again once more when you are done. With [a speech server](settings.md#where-speech-becomes-text), Sayso closes the connection at that moment. A server that does not notice goes on with the recording, and your dictation may have to wait until it is done.

A dictation that Sayso could not turn into text is listed too while its recording is there, with a line that says so, Transcribe Again and Delete. So is one of three seconds or more in which Sayso heard no words. A shorter one is mostly a key pressed by accident. A dictation that Sayso turned into text but could not paste is listed with its text, so you can copy it, and with a line that says so. One that is only on the clipboard, because no text field had the focus or macOS did not let Sayso paste, is listed like any other.

With [faster-whisper](settings.md#where-speech-becomes-text), or when Sayso keeps no recordings (`keep_audio_days = 0`), History has neither Transcribe Again nor these entries. That is so too while older recordings are still on your Mac.

Time saved is the time typing the words would take at 40 words a minute, less the time you spent speaking them.

With history off the page says so and shows nothing else.

### Dictionary

The words and names in your [Dictionary file](settings.md#your-dictionary-file). Type one and press Add: Sayso uses it from your next dictation, with no restart and no file to edit. A name in English letters comes out that way in a Hindi sentence too: with Sagar in the list, सागर को becomes Sagar को ([which words stay](settings.md#your-dictionary-file)). The speech model can keep about 35 single names in mind, or about 20 first and last names (about half as many in Hindi letters), so with a longer list the ones you added last count. To bring an old one back, remove it and add it again, or, if it has other spellings in the file, move its line to the end there. Remove takes one away, and Remove All Words… takes away every word listed (it asks first). The starter words Sayso puts in a new file are not listed and stay.

### Styles

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/styles-dark.png">
  <img alt="The Styles page: Language display, with Hindi words in Roman script or Devanagari, clean-up Off, Light or Polished, and per-app styles" src="images/styles-light.png" width="760">
</picture>

Language display: Hindi words in Roman script, like you text (kal milte hain), or in Devanagari (कल मिलते हैं, the default); see [Hindi words: Devanagari or Roman script](clean-up.md#hindi-words-devanagari-or-roman-script).

Then the clean-up level and the [per-app styles](settings.md#a-different-style-for-each-app) you have set, each under the app's name (point at a name to see its bundle id).

[Off, Light and Polished](clean-up.md#off-light-and-polished-in-short): Off runs no clean-up at all. To turn it back on, choose Light or Polished, here or in the menu. Light is built in. Polished downloads its model once if needed.

If [your own server](clean-up.md#clean-up-on-your-own-server) does the clean-up, this page shows Polished, and choosing Polished again after Off brings the server back. Choosing Light here, or a level in the menu, replaces the server.

### Settings

The shortcut key and how it works, the Use Original shortcut, where speech runs (On This Mac, or Your Server… with its address), Transcribe while talking (off by default, see [Where speech becomes text](settings.md#where-speech-becomes-text)), the Polished clean-up download (not offered while your own server does the clean-up), the recording bar and sound effects, Open at Login, how long history is kept, Delete All History… (it asks first, and says so if something stayed) and Open Settings Folder.

The line at the bottom of the sidebar says where your audio and text go: it names every server in use now or after the next start, so it changes when you choose a server and keeps naming the old one until Sayso is reopened.

## When a change applies

Every change is written to `~/.config/sayso/config.toml` at once, keeping your comments and the way you typed each setting.

Clean-up, how Hindi words are written, the recording bar, sound effects, the Use Original shortcut, the Dictionary and history (off, or how long it is kept) apply at once: History Off stops saving dictations, and counting them in `sayso stats`, from the next one, and also for one that is being turned into text at that moment.

Transcribe while talking applies from your next dictation.

The shortcut and where speech runs are read when Sayso starts, and the window says "Quit and reopen Sayso to use this." until the Sayso that runs uses them.

A server on another computer needs an address that starts with `https://`, in the window and in the settings file. A server on this Mac may use `http://`.

If the settings file has a mistake or cannot be opened, the Styles and Settings pages say so and offer only Open Settings Folder until it is fixed.

If the file can no longer be read while Sayso is running (a quote or a bracket is missing, or a section is there twice), your next change to it here or in the menu is not saved: Sayso says so and leaves the file as it was.

A misspelled setting or a wrong value shows only at the next start.
