<!--
During the beta we do not take pull requests from outside yet. Please open an issue instead: it helps us just as much.
Maintainers: CONTRIBUTING.md has the full rules. Delete the comments before you send.
-->

## What and why

<!-- What changes for the person who uses Sayso, and why. Name the issue it closes. -->

## How it was checked

<!-- What you ran and what you saw. Say what you did not check. -->

- [ ] `HOME=$(mktemp -d) uv run pytest -q`
- [ ] `uv run python scripts/check_emdash.py`
- [ ] `uv run python scripts/check_private.py` and again with `--log`

## Before review

- [ ] The title is `<type>: <subject>`, under 72 characters.
- [ ] New behaviour has a test, and the docs say what the code does now.
- [ ] PRIVACY.md is up to date if this changes what is stored or what can leave the Mac.
- [ ] No private text, recordings, real names or private addresses. Examples are made up.
- [ ] The commits and this text carry no trailer (see CONTRIBUTING.md, Process).
