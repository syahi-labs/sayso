"""Every word the Sayso window shows, in one place, so the wording rules (title case for buttons
and pop-up values, sentence case for labels and descriptions, "…" on a button that asks before it
acts, no model names, and a file name only where the person has to find that file) can be read and
tested together."""
from __future__ import annotations

WINDOW_TITLE = "Sayso"

# The sidebar.
TAB_HISTORY, TAB_DICTIONARY, TAB_STYLES, TAB_SETTINGS = "history", "dictionary", "styles", "settings"
TABS = (TAB_HISTORY, TAB_DICTIONARY, TAB_STYLES, TAB_SETTINGS)
TAB_TITLES = {TAB_HISTORY: "History", TAB_DICTIONARY: "Dictionary", TAB_STYLES: "Styles",
              TAB_SETTINGS: "Settings"}

# The privacy line. The first is the canonical one (the About panel and the setup guide carry its
# second half); the others replace it while a server is chosen, on this Mac or another computer.
PRIVACY_LOCAL = ("Runs on this Mac. No account needed. Your audio and text stay on this Mac "
                 "unless you set up a server.")
PRIVACY_SERVER_HERE = ("No account needed. Sayso sends your audio or text only to the server you "
                       "chose on this Mac.")
PRIVACY_SERVER = ("No account needed. Your audio or text goes to {hosts}, the server you chose. "
                  "Everything else stays on this Mac.")
PRIVACY_SERVERS = ("No account needed. Your audio or text goes to {hosts}, the servers you "
                   "chose. Everything else stays on this Mac.")
PRIVACY_CLOUD = ("No account needed. Your audio or text goes to {hosts}. Everything else stays on "
                 "this Mac.")

# History.
HISTORY_TITLE = "History"
HISTORY_SUBTITLE = "Your recent dictations. Copy one again, or see the original."
SEARCH_PLACEHOLDER = "Search History"
STAT_WORDS = "Words this week"
STAT_TIME_SAVED = "Time saved"
STAT_DICTATIONS = "Dictations this week"
DAY_TODAY, DAY_YESTERDAY = "Today", "Yesterday"
COPY, PASTE, DELETE = "Copy", "Paste", "Delete"
SHOW_ORIGINAL, HIDE_ORIGINAL = "Show Original", "Hide Original"
ORIGINAL = "Original"
# Under a dictation whose words are not the ones that were heard (history_view.clean_up_note).
CLEAN_UP_REMOVED = "Clean-up removed: {words}"
CLEAN_UP_REMOVED_MORE = "Clean-up removed: {words} and {count} more"
CLEAN_UP_CHANGED = "Clean-up changed some words"
# Inside an open original: the original in place of Sayso's last paste, or on the clipboard.
USE_ORIGINAL = "Use Original"
ORIGINAL_COPIED = "Copied. Press Command-V to paste."
ORIGINAL_IN_PLACE = "The original is already in place."
# On a dictation whose recording is still on this Mac, and on the button while it is at work.
AGAIN, AGAIN_WORKING = "Transcribe Again", "Transcribing…"
# Beside the time of a text that came from Transcribe Again.
AGAIN_MARK = "Transcribed again"
# In place of the text of a dictation that failed, and under one that only the paste failed.
HISTORY_FAILED = "Sayso could not transcribe this dictation."
HISTORY_SILENT = "Sayso heard no words in this dictation."
HISTORY_NOT_PASTED = "Sayso could not paste this dictation."
AGAIN_DONE = "Transcribed again. The new text is at the top of History."
AGAIN_DONE_BELOW = "Transcribed again. The new text is in History, marked \"Transcribed again\"."
AGAIN_DONE_SEARCH = "Transcribed again. Clear the search to see the new text."
AGAIN_WHILE_DICTATING = "A dictation is in progress. Choose Transcribe Again when it is done."
# Why there is no new text (sayso/again.py).
AGAIN_SAYS = {
    "dictation": "Stopped, because you started to dictate. Choose Transcribe Again to start over.",
    "not_ready": "Sayso is not ready, so it cannot transcribe now.",
    "busy": "Sayso is still transcribing another recording.",
    "entry_gone": "This dictation is no longer in History.",
    "history_off": "",   # the page says so itself
    "no_recording": "The recording is no longer on this Mac.",
    "no_words": "Sayso heard no words in this recording.",
    "no_answer": "Sayso got no text from your speech server. Try again in a moment.",
    "not_saved": "Sayso could not save the new text. Try again in a moment.",
    "disk_full": ("Sayso could not save the new text, because the disk is full. Free some space, "
                  "then try again."),
    "failed": "Sayso could not transcribe this recording.",
}
HISTORY_OFF = "History is off. Sayso does not save your dictations."
HISTORY_OFF_HOW = "To keep them, choose how long under History in Settings."
HISTORY_EMPTY = "No dictations yet. Hold {keys} and speak, and they appear here."
HISTORY_NO_MATCH = "No dictations match your search."
HISTORY_MORE = "Showing the newest {shown}. Search to find older ones."
HISTORY_LOADING = "Loading…"
COPIED = "Copied."
DELETED_ONE = "Deleted."
# "may": Sayso cannot tell when it cannot read the recordings folder.
DELETED_BUT_RECORDING = ("The text is deleted, but its recording may still be there. To look, choose "
                         "Go > Go to Folder in Finder, type {folder} and press Return.")
DELETE_FAILED = "Sayso could not delete that dictation. Try again in a moment."
PASTE_NOT_RUNNING = "Sayso is not running, so it cannot paste. Copy the text instead."
DELETE_ALL = "Delete All History…"
DELETE_ALL_TITLE = "Delete All History?"
DELETE_ALL_TEXT = ("This deletes every saved dictation and recording on this Mac. It cannot be "
                   "undone.")
DELETE_ALL_BUTTON = "Delete All History"
DELETED_ALL = "Your history is deleted."
# When something could not be deleted, or is not a file that Sayso made.
NOT_ALL_DELETED = ("Not everything was deleted: {stayed} stayed. To look, choose Go > Go to Folder in "
                   "Finder, type {folder} and press Return. Recordings are in the recordings folder "
                   "there.")
DELETE_ALL_FAILED = ("Something went wrong, so part of your history may still be there. Try again in "
                     "a moment. To look, choose Go > Go to Folder in Finder, type {folder} and press "
                     "Return.")
DELETE_ALL_BUSY = "Sayso could not delete your history right now. Try again in a moment."

# Dictionary.
DICTIONARY_TITLE = "Dictionary"
DICTIONARY_SUBTITLE = ("Names and words Sayso should know. It listens for them, in a long list for "
                       "the newest, but they can still come out wrong.")
ADD_PLACEHOLDER = "Add a word or name, like Koramangala"
ADD = "Add"
REMOVE = "Remove"
REMOVE_ALL = "Remove All Words…"
REMOVE_ALL_TITLE = "Remove All Words?"
REMOVE_ALL_TEXT = ("This removes all {count} from your Dictionary. Sayso will stop using them. "
                   "It cannot be undone.")
REMOVE_ALL_BUTTON = "Remove All"
ADDED_BY_YOU = "Added by you"
ADDED_FROM_FIX = "Added from your fix · {date}"
HEARD_AS = "heard as {aliases}"
KEPT_IN_DEVANAGARI = "kept in Devanagari"
DICTIONARY_EMPTY = "No words yet. Add a name or a word Sayso gets wrong."
WORD_ADDED = "Added {word}. Sayso uses it from your next dictation."
WORD_REMOVED = "Removed {word}."
WORDS_REMOVED = "Removed {count}."
WORD_EXISTS = "{word} is already in your Dictionary."
WORD_EMPTY = "Type a word or name first."
WORD_TOO_LONG = "Keep it to one word or a short name."
WORD_BAD_CHARACTERS = "Use letters, numbers, spaces and ' . - & + only."
WORD_NOT_FOUND = "{word} is not in your Dictionary any more."
DICTIONARY_WRITE_FAILED = "Sayso could not change your Dictionary. Try again in a moment."
DICTIONARY_RELOAD_FAILED = ("Your Dictionary is saved. Quit and reopen Sayso to use the "
                            "change.")
# On the page in place of the words, when Sayso cannot read the file they are in. A Sayso that read
# the file before it was damaged still has the words, so this does not say that they are not used.
DICTIONARY_NOT_TEXT = (
    "Sayso cannot read {file}, the file with your words. It is damaged or not saved as plain "
    "text (UTF-8). Dictation still works, but Sayso cannot use the words in this file. Sayso does "
    "not change it.\n\n"
    "Open the folder and save the file as plain text (UTF-8) in a text editor, or move it out of "
    "the folder to start a new Dictionary. Then come back to this page.")
DICTIONARY_CANNOT_OPEN = (
    "Sayso cannot open {file}, the file with your words. Dictation still works, but Sayso cannot "
    "use the words in this file. Sayso does not change it.\n\n"
    "If it is on a disk that is not connected, connect the disk. If you are not allowed to read "
    "it, open the folder, select the file, choose File > Get Info and allow yourself to read it "
    "under Sharing & Permissions. If it is a folder, or a link that leads nowhere, move it "
    "somewhere else to start a new Dictionary. Then come back to this page.")
OPEN_FOLDER = "Open Folder"
DICTIONARY_NOT_CHANGED = "Nothing was changed, because Sayso cannot read your Dictionary."
DICTIONARY_BACK = ("Sayso can read your Dictionary again. It uses your words from your next "
                   "dictation.")
# On the page above the words, when their file says that a newer Sayso wrote it.
DICTIONARY_NEWER = (
    "Your Dictionary is from a newer version of Sayso, so its words cannot be changed here. "
    "Dictation uses the words that this version can read. To change them, install the latest "
    "version of Sayso.\n\n"
    "In {file}, the file with your words, the line that begins with \"# sayso: format\" names a "
    "format that this version does not know.")
DICTIONARY_NEWER_NOT_CHANGED = ("Nothing was changed, because your Dictionary is from a newer "
                                "version of Sayso.")

# Styles.
STYLES_TITLE = "Styles"
STYLES_SUBTITLE = "Choose how your words are written in each app."
LANGUAGE_DISPLAY = "Language display"   # the setup guide has a step of this name
SCRIPT_ROMAN_EXAMPLE, SCRIPT_ROMAN_NOTE = "kal milte hain", "Roman script, like you text"
SCRIPT_DEVANAGARI_EXAMPLE, SCRIPT_DEVANAGARI_NOTE = "कल मिलते हैं", "Devanagari for Hindi words"
SCRIPT_APPLIES = "How Sayso writes Hindi words. Applies to new dictations."
CLEANUP = "Clean-up"
STRENGTH_TITLES = {"off": "Off", "light": "Light", "polished": "Polished"}
STRENGTH_NOTES = {
    "off": "Your words as the speech model wrote them, with no clean-up.",
    "light": ("Removes umm and uh, fixes spacing and punctuation, and starts sentences with a "
              "capital. Never changes your words."),
    # What Polished does until the grammar step ships: the on-device model, held to the same
    # word checks.
    "polished": ("Also removes harder filler words and can add a missing question mark. Runs on "
                 "this Mac. Never changes your words."),
}
# Polished on a server of the person's own: the text goes there, so not "on this Mac".
STRENGTH_POLISHED_SERVER = ("Also removes harder filler words and can add a missing question mark. "
                            "Clean-up goes through your server. Never changes your words.")
# Behind a note on the Styles page and on the Settings page, and in the menu, until the person
# chooses.
OLLAMA_REMOVED = "Ollama was removed. Sayso uses Light now."
STRENGTH_DOWNLOADING = "Polished needs a one-time download. {progress}"
BY_APP = "By app"
BY_APP_NONE = "Sayso uses the same style in every app."
BY_APP_ONLY_SERVER = "These styles change the text only when your own server does the clean-up."
APP_STYLE_TITLES = {"clean": "Default", "formal": "Formal", "hindi": "Hindi", "english": "English"}

# Settings.
SETTINGS_TITLE = "Settings"
RESTART_NOTE = "Quit and reopen Sayso to use this."
SHORTCUT = "Shortcut"
SHORTCUT_KEY_LABEL = "Shortcut key"
SHORTCUT_MODE_LABEL = "How the shortcut works"
SHORTCUT_AUTO = "Hold {keys} to talk. Tap it for hands-free mode. Press Esc to cancel."
SHORTCUT_HOLD = "Hold {keys} to talk. Press Esc to cancel."
SHORTCUT_TOGGLE = "Press {keys} to start and again to finish. Press Esc to cancel."
SHORTCUT_CANNOT = "That shortcut cannot work that way. Choose another key first."
USE_ORIGINAL_SHORTCUT = "Use Original shortcut"
USE_ORIGINAL_DESC = ("Press {keys} to bring back the original, before clean-up, in place of the "
                     "text Sayso just pasted. If that text has changed, Sayso copies the original "
                     "instead.")
USE_ORIGINAL_OFF_DESC = ("No shortcut. Use Original on the recording bar and in History still "
                         "brings back the original, before clean-up.")
USE_ORIGINAL_TITLES = {"ctrl_cmd_z": "Control-Command-Z",
                       "ctrl_shift_cmd_z": "Control-Shift-Command-Z", "off": "Off"}
USE_ORIGINAL_CANNOT = "That is your dictation shortcut. Choose another."
USE_ORIGINAL_UNUSABLE = "Sayso cannot use the shortcut set in its settings file. Choose one here."
# Why the shortcut is not working (app/global_shortcut.py), under its description.
USE_ORIGINAL_PROBLEMS = {
    "taken": "Another app uses this shortcut, so Sayso did not take it. Choose another.",
    "refused": "macOS did not accept this shortcut. Choose another.",
    "unavailable": "Sayso could not set up this shortcut. Quit and reopen Sayso to try again.",
}
KEY_TITLES = {"fn_or_right_option": "Fn (Globe) or Right Option", "fn": "Fn (Globe)",
              "right_option": "Right Option"}
MODE_TITLES = {"auto": "Hold to Talk, Tap for Hands-Free", "hold": "Push to Talk",
               "toggle": "Hands-Free Mode"}
SPEECH = "Speech"
SPEECH_LOCAL_DESC = "Runs on this Mac and works offline. Cloud speech is invite-only for now."
SPEECH_SERVER_DESC = "Speech runs on your server at {host}. Your audio is sent there."
SPEECH_LOCAL, SPEECH_SERVER, SPEECH_SERVER_ASK = "On This Mac", "Your Server", "Your Server…"
SERVER_ASK_TITLE = "Use Your Server for Speech"
SERVER_ASK_TEXT = ("Sayso sends your audio to this server to turn it into text. Enter its "
                   "address. A server on another computer must use https://.")
SERVER_ASK_PLACEHOLDER = "https://speech.example.com"
SERVER_ASK_BUTTON = "Use Server"
SERVER_BAD = ("Enter an address that starts with https://, with no user name, password, ? or # in "
              "it. Only a server on this Mac may use http://.")
TALKING = "Transcribe while talking"
TALKING_DESC = ("In dictations of 20 seconds or more, the text can appear sooner after you finish, "
                "because the earlier parts are already done. This is new and still being tested.")
# Why it can do nothing here (live.ruled_out_by), under its description. The settings file is read
# only when Sayso starts, so a note that sends people there says what to do afterwards.
_EDITED = "After a change there, quit and reopen Sayso."
TALKING_RULED_OUT = {
    "server": "Works only when speech runs on this Mac.",
    "graphics": "Works only when speech uses this Mac's graphics chip.",
    "language": "Does not work with the language settings in your settings file. " + _EDITED,
    "audio": "Does not work with the audio settings in your settings file. " + _EDITED,
    "length": ("Does not work when your settings file limits a dictation to 20 seconds or less. "
               + _EDITED),
}
SMART = "Polished clean-up"
SMART_DESC = "Better punctuation and fewer filler words, on this Mac. One download of {size}."
SMART_DOWNLOAD = "Download…"
SMART_DOWNLOADED = "Downloaded"
SMART_CANCEL = "Cancel"
SMART_PROGRESS = "Downloading… {percent}%"
SMART_VERIFYING = "Verifying download…"
SMART_SERVER = "Not needed while your server does the clean-up."
BAR_AND_SOUNDS = "Recording bar and sound effects"
BAR_AND_SOUNDS_DESC = ("When the recording bar shows at the bottom of the screen, and soft "
                       "start and stop sounds.")
BAR_LABEL = "Recording bar"
SOUND_EFFECTS_SWITCH = "Sound effects"
LOGIN = "Open at Login"
LOGIN_DESC = "Start Sayso when you log in to this Mac."
LOGIN_NEEDS_APPROVAL = ("To finish, turn on Sayso in System Settings > General > Login Items & "
                        "Extensions.")
LOGIN_UNAVAILABLE = "Not available in this version of Sayso."
HISTORY_SETTING = "History"
HISTORY_KEPT = "Kept on this Mac only."
HISTORY_SETTING_OFF = "Sayso does not save your dictations."
RECORDINGS_NOT_KEPT = "Audio is not kept."
RECORDINGS_KEPT_DAYS = "Recordings of your voice are kept for {days} days."
RECORDINGS_KEPT_FOREVER = "Recordings of your voice are kept until you delete them."
RETENTION_TITLES = {"off": "Off", "7": "7 days", "30": "30 days", "90": "90 days",
                    "forever": "Forever"}
RETENTION_OTHER = "{days} days"
OPEN_SETTINGS_FOLDER = "Open Settings Folder"
# {help} may end with "then choose Try Again", and this window has no such button.
CONFIG_BROKEN = ("{title}, so these settings cannot be changed here. {help} Try Again is in the Sayso "
                 "menu.")
