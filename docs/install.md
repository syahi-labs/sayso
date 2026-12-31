# Install Sayso on a Mac

This page walks you through the download, the one-time "Open Anyway" step, and setup. It also says where Sayso keeps its files and how to remove it.

- [What you need](#what-you-need)
- [Pick a download](#1-pick-a-download), [drag it to Applications](#2-drag-sayso-to-applications)
- [The first open is blocked](#3-the-first-open-is-blocked), [Open Anyway](#4-open-anyway)
- [The setup guide](#5-the-setup-guide)
- [After an update](#after-an-update)
- [Where Sayso keeps things](#where-sayso-keeps-things)
- [Uninstall](#uninstall)
- [Intel Macs](#intel-macs)
- [If something does not work](#if-something-does-not-work)

## What you need

- macOS 14 or later.
- An Apple Silicon Mac (M1 or later). Sayso does not run on [Intel Macs](#intel-macs).
- Room for the app and the speech model (574 MB). `Sayso.dmg` is about 68 MB. The offline installer is about 609 MB and needs no other download.
- A microphone. The built-in one is fine.

## 1. Pick a download

Go to the [latest release](https://github.com/syahi-labs/sayso/releases/latest) and download one file.

| File | Size | Pick it when |
| --- | --- | --- |
| `Sayso.dmg` | about 68 MB | You are online. Sayso downloads its speech model once during setup, and checks it against a known checksum. |
| `Sayso-offline.dmg` | about 609 MB | The Mac has no internet, or you want no download during setup. The model is inside the app. |

Both install the same app and work the same way after setup.

## 2. Drag Sayso to Applications

1. Double-click the dmg you downloaded. A window opens with `Sayso` and an `Applications` shortcut.
2. Drag `Sayso` onto `Applications`.
3. Eject the dmg.

<!-- screenshot: the dmg window with Sayso and the Applications shortcut, light mode -->

## 3. The first open is blocked

Sayso is signed ad hoc. Apple has not checked it (it is not "notarised", which needs a paid developer account). So macOS blocks the first open. This is expected.

1. Open `Sayso` from Applications (double-click it).
2. macOS shows a message. In recent versions its title is **“Sayso.app” Not Opened**, and it says: "Apple could not verify “Sayso.app” is free of malware that may harm your Mac or compromise your privacy." Every app that Apple has not checked gets this message. It does not mean that something was found. Close it with Done or Cancel; the name of the button depends on your macOS. Never choose Move to Trash.

<!-- screenshot: the Gatekeeper dialog shown on first open of Sayso, with its buttons -->

## 4. Open Anyway

This is Apple's own way to open an app from a developer it does not know. Apple describes it on its support pages [Safely open apps on your Mac](https://support.apple.com/en-us/102445) and [Open a Mac app from an unknown developer](https://support.apple.com/guide/mac-help/open-a-mac-app-from-an-unknown-developer-mh40616/mac).

1. Open System Settings from the Apple menu.
2. Click Privacy & Security in the sidebar, then scroll down to the Security section.
3. Next to the message about Sayso, click `Open Anyway`.
4. macOS asks once more. Click `Open Anyway` again (in some versions the button is `Open`), and confirm that it is you. The two can come in either order. If macOS asks for Touch ID, use your finger and not the button Use Password (see the note below). A Mac without Touch ID asks for your login password right away.

<!-- screenshot: System Settings > Privacy & Security > Security section with the Sayso message and the Open Anyway button -->
<!-- screenshot: the last question, with its Open Anyway button -->

Notes:

- The `Open Anyway` button only shows up after you have tried to open the app once. Apple says it stays for about an hour. If it is gone, open Sayso again to bring it back.
- On macOS 15 (Sequoia) and later, Control-click then Open no longer works for this. Use `Open Anyway`.
- After you do this once, you can open Sayso by double-clicking it as normal.
- **If no Sayso window has opened a minute after this step, or macOS says that Sayso is "not responding",** macOS's own check of the app is probably stuck. On macOS 27 a click on Use Password in the Touch ID window can do that: macOS takes your password, but loses the answer. Choose Lock Screen from the Apple menu (or press Control-Command-Q) and unlock your Mac with your finger. On our test Mac, Sayso opened by itself right after such an unlock. If that does not help, or your Mac has no Touch ID, restart it and open Sayso again. If macOS asks for Touch ID then, use your finger.
- If your account is not an administrator of this Mac, macOS asks for the name and password of one: when you drag Sayso to Applications, here, and again for steps 3 and 4 of the setup guide.

## 5. The setup guide

Sayso has no Dock icon. A small microphone appears in the menu bar, and a window called Set Up Sayso opens the first time.

The guide shows one step at a time. The list on the left gets a green check for each step that is done. Each step has one blue button: press Return or click it. Back goes to the step before. You can close the window at any point. While Sayso still needs something, the guide opens again where you stopped the next time you start Sayso. Once Sayso runs, the guide stays closed after you close it. If you closed it earlier, during the download for example, it stays closed as soon as a dictation has worked, except when you have not chosen yet how Sayso writes Hindi words. If Sayso can't read your settings file, the guide says so before anything else, and Try Again goes on with it.

1. **Welcome.** What Sayso does, with an example. Click Continue.
2. **Microphone.** So Sayso can hear you. Click Allow Microphone, then Allow in the macOS prompt. The microphone is open only while you dictate or test it, so between dictations nothing is captured and the macOS microphone indicator is normally off ([when it stays on](guide.md#restart-sayso)).
3. **Accessibility.** So Sayso can paste your words where your cursor is. macOS 27 calls this permission something else, and from 27.3 on you give it in another way. The guide uses the name that your Mac has for it.
   - **macOS 26 and earlier:** Accessibility. Click Allow Accessibility. In the list, turn on Sayso.
   - **macOS 27.0 to 27.2:** Device Control and Data Access. Click Allow Device Control and Data Access. In the list, turn on Sayso.
   - **macOS 27.3 and later:** System & App Protection Override. Click Allow System & App Protection Override, and System Settings opens. Click the plus button, choose Sayso (macOS may list it under Recently Requested), then choose Override System Protections, not Choose Apps. macOS shows several warnings, because this permission covers your whole Mac. Confirm each one, then confirm that it is you. macOS 27.3 also has a list called Accessibility. That one is for assistive apps, and Sayso is not in it.

     With Choose Apps, Sayso cannot paste, not even in the apps you chose. If you chose that, remove Sayso with the minus button and add it again. If you chose Override System Protections and the guide does not go on, quit and reopen Sayso.

     If you allowed Sayso before your Mac was updated to 27.3, there is usually nothing to do. If the setup guide opens again, remove Sayso with the minus button, add it again with the plus button and choose Override System Protections.
4. **Input Monitoring.** So Sayso can tell when you press your shortcut. Sayso never records or keeps what you type. Turn on Sayso in the list. From macOS 27.3 on, add it with the plus button if it is not there. Your Mac may ask to quit and reopen Sayso. That is fine: the guide opens again when Sayso still needs something. If Sayso still shows as off, quit and reopen it yourself.
5. **Speech model.** With `Sayso.dmg`, click Download. The window shows the progress and has a Cancel button, and Try Again if it fails. While it downloads you can click Continue and answer the next steps; Try it waits for the download. With `Sayso-offline.dmg` this step is already done: the model is inside. That also helps where an office network does not let the download through.
6. **Globe key.** macOS can use the Fn (Globe) key for its own emoji picker, input source or Dictation. If yours does, click Open Keyboard Settings and set "Press Globe key to" (on some keyboards "Press fn key to") to "Do Nothing". If macOS Dictation is on, the step also says so and has an Open Dictation Settings button: give Dictation a shortcut other than "Press Globe key twice", or two taps of Fn start macOS Dictation as well. Sayso only reads these settings and never changes them for you. The step ticks itself when "Press Globe key to" is right. You can skip it, but then the Fn (Globe) key may open emoji when you start a dictation. This step is left out if your shortcut does not use Fn.
7. **Language display.** How Sayso writes Hindi words: Devanagari, or Roman script, like you text. Choose one and click Continue. You can change it later on the Styles page of the Sayso window.
8. **Try it.** Hold your shortcut, by default the Fn (Globe) key, say something, and let go. Your words appear in the box in the window. With the default settings, tap it once for hands-free mode and tap again to finish; Esc cancels. The step is done after a dictation lands while the window shows this step. You can skip it. If Sayso could not start, because memory is low for example, the step says so and has a Try Again button.
9. **Ready.** Click Done.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/guide-dark.png">
  <img alt="The Set Up Sayso window at step 7 of 9, Language display. It asks how Sayso should write Hindi words: Devanagari, or Roman script, like you text." src="images/guide-light.png" width="560">
</picture>

You can open the guide again at any time from the menu bar icon, under Setup Guide, or with the Setup Guide button in Check Setup. Check Setup in the same menu lists what still needs attention. Until setup is finished, the menu bar microphone has a dot at its top right.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/check-setup-dark.png">
  <img alt="The Check Setup window. No microphone was found and another app has Secure Keyboard Entry on. Accessibility, Input Monitoring and Speech are fine." src="images/check-setup-light.png" width="480">
</picture>

## After an update

There is no update check: Sayso does not look for new versions by itself. For a newer version, choose Open Download Page in the Sayso menu. It opens the [latest release](https://github.com/syahi-labs/sayso/releases/latest) in your browser. Download the new file, quit Sayso from its menu, drag the new Sayso to Applications and choose Replace. Your settings, Dictionary and history stay.

Sayso is not signed with a paid Apple developer certificate yet. macOS ties each permission to the app's signature, and an unsigned app gets a new signature with every build. So after you install an update, macOS may treat Sayso as a different app and forget what you allowed. The setup guide then opens again and shows what is missing.

To allow Sayso again, open System Settings > Privacy & Security:

1. Microphone: turn Sayso off and on again in the list, or run `tccutil reset Microphone sh.syahi.sayso` in Terminal.
2. Accessibility (macOS 27.0 to 27.2: Device Control and Data Access, from 27.3 on: System & App Protection Override): remove Sayso with the minus button and add it again with the plus button. From macOS 27.3 on, choose Override System Protections, not Choose Apps.
3. Input Monitoring: the same, with the minus and the plus button.
4. Look at the setup guide: every step with a green check is done. It is in the Sayso menu too.

macOS also blocks the first open of the new version, because to macOS it is a new app. Use [Open Anyway](#4-open-anyway) once more.

## Where Sayso keeps things

| What | Where | Size |
| --- | --- | --- |
| The app | `/Applications/Sayso.app` | larger than the dmg it came in, which is compressed (the offline app also holds the 574 MB speech model) |
| Speech model, downloaded (once from `models.syahi.sh`, checked against a pinned SHA256) | `~/Library/Application Support/Sayso/models/ggml-large-v3-turbo-q5_0.bin` | 574 MB |
| Polished clean-up model, only if you choose Polished (downloaded once from `models.syahi.sh`, checked against a pinned SHA256) | `~/Library/Application Support/Sayso/models/sayso-smart-v3-q4_k_m.gguf` | about 400 MB |
| Setup guide marker and progress (which steps you finished or skipped, no text or audio) | `~/Library/Application Support/Sayso/guide-seen`, `guide-state.json` | tiny |
| Settings and your vocabulary | `~/.config/sayso/` (`config.toml`, `vocabulary.txt`) | tiny |
| History and recordings | `~/.local/share/sayso/` (`history.jsonl`, `recordings/`) | grows with use |

The offline installer keeps its speech model inside the app, so that file is not in the models folder. The `~` is your home folder. In Finder, choose Go > Go to Folder to open these paths.

Sayso keeps recordings for 3 days and history for 90 days on a new settings file. [PRIVACY.md](../PRIVACY.md) has the details.

## Uninstall

1. If you turned on Open at Login, turn it off first from the Sayso menu.
2. Quit Sayso from its menu.
3. Optional: delete your history and recordings with Sayso itself. Open Terminal and run `/Applications/Sayso.app/Contents/MacOS/Sayso wipe`. It asks before it deletes. You can also delete the folder in step 5.
4. Delete `/Applications/Sayso.app` (drag it to the Trash).
5. Delete the folders you no longer want:
   - `~/Library/Application Support/Sayso` (the models and the guide's files)
   - `~/.config/sayso` (your settings and vocabulary)
   - `~/.local/share/sayso` (history and recordings)
6. Open System Settings > Privacy & Security. In Accessibility (macOS 27.0 to 27.2: Device Control and Data Access, from 27.3 on: System & App Protection Override) and in Input Monitoring, select Sayso if it is listed and click the minus button. In Microphone, turn Sayso off, or run `tccutil reset Microphone sh.syahi.sayso` in Terminal to remove the entry.

## Intel Macs

Sayso does not run on Intel Macs. The app is built for Apple Silicon (M1 or later). Installing from source does not work either: the version of onnxruntime that Sayso uses (the library that finds the speech in a recording) is not made for Intel Macs.

To see which chip your Mac has, open the Apple menu and click About This Mac. If the chip's name starts with "Apple", such as "Apple M1", your Mac is Apple Silicon. If you see "Processor" and an Intel name instead, Sayso does not run on it.

## If something does not work

- If Sayso does not open at all, see the notes under [Open Anyway](#4-open-anyway).
- Open Check Setup from the menu bar icon. It says in plain words what needs attention.
- If the dictation key does nothing, another app may have Secure Keyboard Entry turned on. Check Setup says so. Turn it off in that app. It is often Terminal or a password manager.
- If the Globe key opens the emoji picker, go to System Settings > Keyboard and set "Press Globe key to" to "Do Nothing". The Globe key step in the setup guide has a button that opens this page.
- Open an issue on the [project page](https://github.com/syahi-labs/sayso/issues) with what Check Setup says. Do not paste your dictation.
