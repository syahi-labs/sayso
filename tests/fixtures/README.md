# Fixture audio

The default test run uses no audio files. The slow integration test (`uv run pytest -m slow`) reads three short clips that you record yourself, so no one else's voice is in this repository:

    uv run sayso record-fixture english-10s
    uv run sayso record-fixture hindi-10s
    uv run sayso record-fixture hinglish-10s

Each clip is about 10 seconds:

- `english-10s.wav`: plain English, one or two sentences, normal pace.
- `hindi-10s.wav`: pure Hindi, one or two sentences.
- `hinglish-10s.wav`: natural code-switching, for example "kal ki meeting mein client ne budget approve kar diya", written the way you would say it.

Each clip has a sidecar `NAME.txt`:

    latin_ratio=0.4     (optional first line: expected fraction of Latin-script tokens)
    meeting             (then one expected keyword per line, in the script it should appear in)
    budget

Keywords and transcripts are NFC-normalised before matching, so a nukta typed as one code point matches a model's two-code-point output and the other way round. The slow test asserts every keyword is present in the raw transcript. `sayso bench` reports `latin_ratio` next to `latin_ratio_expected` so script drift is visible.

WAV files are gitignored. Never commit a recording of a real dictation.
