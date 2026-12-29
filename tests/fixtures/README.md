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

## Statements and questions

`question_lines.tsv` holds 43 made-up dictations in English, Hindi and Hinglish: 25 statements with a word that questions often have too, such as "when", "have", "right", क्या or ना, 13 questions, and 5 questions that neither model marked. Each has two texts: the line as it comes from the speech model, and a made-up answer of the clean-up model. The real model can answer differently: this is not a measure of how good it is. None comes from a real dictation. `tests/test_smart_refiner.py` takes each one from the speech model's text to the paste, with a stand-in for the clean-up model, and holds it to one thing: the marks of the answer are the marks that get pasted.

## What has to survive a clean-up

`meaning_lines.tsv` holds 240 made-up dictations: 80 in English, 80 in Hinglish and 80 in Hindi, the last two in both scripts, written the way the speech model writes them. Most of the first 156 are clean already. The last 84 give the model more to do: filler words, stutters, amounts in words, no punctuation, and doubled words that mean something (4 4 8 2, "do do", two each). A row is the language, a tab and the line, with a mark around each thing that has to survive: `{name Meera}`, `{number ₹1,250}` (amounts too), `{time 4 baje}` (dates too) and `{no nahi}`. Each kind is on more than 130 lines. No line comes from a real dictation. The people and companies are made up, and a phone number starts with 1, so that it cannot be somebody's mobile number in India.

`uv run --extra smart python scripts/eval_meaning.py` has the Polished clean-up model clean each line and counts what is lost, changed or added: see [the check before a release](../../docs/maintainers.md#does-clean-up-keep-the-meaning). `tests/test_meaning_check.py` holds the Light clean-up to the same bar, on every line, in each test run. A new line needs a mark on every number and every "no" in it. Do not change a line because a model gets it wrong.

## Hindi words in Roman script

`hindi_script/` holds made-up Hinglish lines for the Roman script step (`src/sayso/roman/`), written the way the speech engine outputs them: Hindi in Devanagari, English mostly in Latin letters, some English words in Devanagari. None comes from a real dictation or a real person.

- `dev.tsv` (150 lines) and `heldout.tsv` (100 lines): tab-separated id, the line, and a hand-written Roman reference. In a reference, `|` separates accepted spellings (`hoon|hun`), and `{...}` marks an English word the engine wrote in Devanagari, which should come back in its English spelling. The word lists were built while reading `dev.tsv`. `heldout.tsv` was written separately, without sight of the word lists, and scored once before any word was added for it; the words it found missing are in the lists now, so it is no longer a blind set. A fresh blind set is the honest measure of a change to the lists. No line names a real company or product: the lines use made-up names (`@kavya_labs`) and everyday words.
- `hindi_words.txt`: everyday Hindi words (over a thousand) that must never come back as English, including the ones that sound like an English word or an acronym (जिंस, सीटी).

`uv run python scripts/eval_hindi_script.py` prints, for each set, the word accuracy, how many English words came back in English, and the time per line. `tests/test_roman.py` holds each set to today's miss counts: four on `dev.tsv` (the look-alikes left Hindi on purpose) and none on `heldout.tsv`.

## Lines with numbers

`number_lines.txt` holds 150 made-up lines, one per line, written the way the speech engine outputs them: 50 in English, 50 in Hinglish and 50 in Hindi. They have doses, prices, times, dates, phone numbers, one-time codes, versions, percentages and file names, and about half have a decimal point, a comma, a minus or a percent sign. None comes from a real dictation, and every number is invented. A phone number starts with 1, so that it cannot be somebody's mobile number in India.

`uv run --extra smart python scripts/eval_number_check.py --set refine.backend=smart` has the Polished clean-up model clean each line and prints how many answers the check on numbers rejects. It prints counts only; `--show` adds the rejected lines. `tests/test_number_check.py` holds the lines to one thing: the check accepts Light's clean-up of each.
