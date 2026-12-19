"""The Sayso menu bar app.

Everything that decides something (the state machine, the menu, the first-run guide, the model
download, the plain-English errors) is plain Python in this package and is tested with fakes.
`ui.py` is the only module that talks to AppKit, and it is imported only when the app really
runs or when `selftest --ui` builds the objects without showing them.
"""
