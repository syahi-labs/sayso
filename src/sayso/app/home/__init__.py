"""The Sayso window: History, Dictionary, Styles and Settings.

`text.py` holds every word it shows, `history_view.py` and `dictionary.py` read and change the
files the engine keeps, `model.py` turns the settings into rows, and `home.py` is the one object the
window talks to: every click becomes a named action that is checked before anything is written.
None of these import AppKit, so all of it is tested headless. `window.py` is the AppKit side and
is imported only by `app/ui.py`."""
