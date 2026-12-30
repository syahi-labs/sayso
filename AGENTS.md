# AGENTS.md

The entry point for anyone, person or software agent, who works on this repository. Everything you need is in the repository itself. You do not need any outside notes, tools or accounts beyond a clone, Python and uv.

## What this is

Syahi Sayso is a Mac dictation app. Hold a key, speak English, Hindi or a mix, and the text is pasted at the cursor. Hindi comes out in Devanagari, or in Roman script if the user chooses (`refine.hindi_script`), English in Latin letters. Speech is turned into text on the Mac by default. The Python package is `sayso` (distribution `syahi-sayso`, command `sayso`), licensed Apache-2.0.

Users install the app from a DMG. Developers run it from source. An optional remote backend sends audio to a speech server the user names, such as the invite-only Syahi API. No server is part of this repository; [docs/maintainers.md](docs/maintainers.md) describes the API contract the app speaks.

## Read these, in this order

1. [README.md](README.md): what the app is, for the people who use it. The details are in [docs/guide.md](docs/guide.md) (using it), [docs/clean-up.md](docs/clean-up.md) (clean-up and Hindi words), [docs/settings.md](docs/settings.md) (the settings file) and [docs/developers.md](docs/developers.md) (source install and commands). A change to what the app does updates the page that describes it.
2. [CONTRIBUTING.md](CONTRIBUTING.md): commit format, house style, gates, branches, reviews, merges. The rules there are binding.
3. [PRIVACY.md](PRIVACY.md): what stays on the Mac and what can leave it. A change that alters any of it must update this file in the same PR.
4. [docs/maintainers.md](docs/maintainers.md): merging, releases, release checks, the private-details gate, the server backend, where the backlog lives.
5. [packaging/README.md](packaging/README.md): how `Sayso.app` and the DMGs are built and checked.

## Layout

| Path | What it holds |
| --- | --- |
| `src/sayso/` | The engine and the Mac client. `cli.py` is the entry point, `pipeline.py` and `session.py` the dictation flow, `config.py` every setting and its default. |
| `src/sayso/stt/` | Speech to text: whisper.cpp, faster-whisper, the remote backend, and the guards against made-up output. |
| `src/sayso/refine/` | The clean-up levels (Light, Polished, and a server of the person's own) and the word checks every one passes through. The code and the settings file call Light `basic` and Polished `smart`. |
| `src/sayso/roman/` | Hindi words in Roman script: the spelling rules, the Hindi and English word lists, and the guard that keeps a dictation in Devanagari when a word cannot be written cleanly. Also the sounds and the everyday words by which `names.py` tells a Dictionary word written in Hindi letters. |
| `src/sayso/app/` | The menu bar app and the first-run guide (PyObjC). |
| `tests/` | The pytest suite. Hardware, network and models are faked. |
| `scripts/` | The house-style and private-details gates, the script that draws the pictures in the docs, a check of Restart Sayso with the built app, and speed and accuracy benchmarks. |
| `packaging/` | The PyInstaller spec, the DMG build script and the bundle check. |
| `.github/workflows/` | `tests` (every PR and push to main), `build` (tags and manual runs), two manual speed jobs. |

## Set up

You need an Apple Silicon Mac with macOS 14 or later, Python 3.11 or 3.12, and [uv](https://docs.astral.sh/uv/).

    uv sync --extra whispercpp --extra smart

The test suite needs no model download. Running the app does: the speech model is 574 MB from `models.syahi.sh`, and the optional Polished clean-up model is about 400 MB.

## Gates

Run all of these before you push. CI runs the same steps (see `.github/workflows/tests.yml`).

    HOME=$(mktemp -d) uv run pytest -q
    uv run python scripts/check_emdash.py
    uv run python scripts/check_private.py
    uv run python scripts/check_private.py --log

`HOME` must point at a temp folder for the tests, every time. The suite must never touch the network, the microphone, the clipboard, a global key listener or a real user's settings and history.

## Hard rules

- **No em dash** (U+2014) anywhere: code, comments, docs, commit messages, PR text. Use a comma, a colon or " - ".
- **No trailer** and no "generated with" line in commits, PR descriptions or merge messages. No tool or assistant credit anywhere.
- **No private data.** Never put a real dictation, a voice recording of a real person, a real person's or company's name, an address, an email, a key, an internal host name or a personal path in code, tests, docs, commit messages or GitHub text. Use made-up examples such as "Meera Iyer" or "Kavya Labs". One exception: the word list that writes Hindi in Roman script (`src/sayso/roman/english.py`) may include the names of widely known public apps and products that people dictate, so they come back spelled the usual way. Only those: never the name of a company as such (a bank, for example), a client, a partner, a private company or a person. People can add any other name to their own Dictionary. The names stay in that word list: tests, fixtures, examples, PR text and comments never name them, and use made-up names instead. A name that is also an everyday word is written by the sense people dictate. When the everyday sense is often dictated too, Sayso cannot tell which one is meant, so the list gives the everyday word, in lower case; otherwise the name keeps its own spelling. Each of these decisions is recorded in `EVERYDAY_SENSE` or `NAME_SENSE` in that file, and a test holds the list to it. Make test audio with the macOS `say` command.
- **Do not start the app on a machine where nobody wants it listening.** `sayso run`, `sayso app` and opening `Sayso.app` open the microphone and install a global key listener. Headless checks are `sayso --help` and `sayso selftest`, always with `HOME` in a temp folder. `sayso doctor` is not one of them: it records 0.5 s from the microphone, which can raise the macOS microphone prompt, so run it only on a machine whose owner expects that.
- **Never read or change the real `~/.config/sayso/` or `~/.local/share/sayso/`** of the machine you run on.
- **Licences.** Every dependency and model must be open and free for commercial use. A new one is named in `THIRD_PARTY_NOTICES.md` (and its licence text added under `licenses/` if the package ships none) in the same PR.
- **Heavy model work** (training, large benchmarks) does not belong on a laptop or in the test suite. Benchmarks that download models are manual workflows.
- **Never merge from the context that wrote the PR.** The merge is done by a separate maintainer or a separate merging agent, never by the author's own working context. Do not tag or publish a release either. CONTRIBUTING.md says who does.

## How work flows

1. Pick an [open issue](https://github.com/syahi-labs/sayso/issues), or open one first for anything larger than a small fix. During the beta, outside pull requests are closed: outside contributors open issues only, until CONTRIBUTING.md says pull requests are open.
2. Branch from `main` as `<type>/<short-topic>`. If you are an agent working in a shared clone, use a git worktree under `.worktrees/`.
3. Make the change with tests. Run the gates.
4. Open a PR against `main`. Its title is the future commit subject, in the commit format.
5. Two independent reviews follow, a code reviewer and a validator, each in a separate context from the author. Fix or answer every finding.
6. A maintainer merges, locally, as described in CONTRIBUTING.md.
