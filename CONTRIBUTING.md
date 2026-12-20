# Contributing to Sayso

## During the beta

We are not taking outside pull requests yet. Issues are welcome: bug reports, ideas, and notes about words Sayso gets wrong. When we open the project to pull requests, this file will say so.

Everything below is how the maintainers work. It is also the contract the `/pr-loop` command reads.

## PR-loop contract

**Commit format.** `<type>: <subject>` in lower case, imperative, no trailing period. Types: `feat`, `fix`, `test`, `docs`, `chore`, `tune` (model or prompt defaults changed on evidence), `refactor`. Subject under 72 characters. Body optional, wrapped at 80, says why and not what.

**Trailers.** Commits, pull request descriptions and merge messages carry no trailer and no "generated with" line.

**House style.** No em dash (U+2014) anywhere in code, comments, tests, docs, commit messages or PR text. The only permitted places are the constant in `src/sayso/textnorm.py` and its test inputs. Short sentences. Devanagari is compared with NFC normalisation and never with `\w` or `\b` regexes. Searching Devanagari with `grep` can silently miss words that contain a nukta, so check Hindi text with Python.

**Local gates, all green before pushing:**

```
HOME=$(mktemp -d) uv run pytest -q
uv run python scripts/check_emdash.py
uv run python scripts/check_private.py
```

`uv run` installs the `dev` and `build` groups by default (`[tool.uv] default-groups`), so the bundle-check tests that build real PyInstaller archives always run. Always run the tests with `HOME` in a temp folder. The suite must not touch the network, the microphone, the clipboard, a global listener, `~/.config/sayso/` or `~/.local/share/sayso/`. Anything that does is marked `slow` and stays out of the default run.

**Required CI.** The `tests` workflow (`.github/workflows/tests.yml`) runs the three gates on a macOS runner. A PR is mergeable when that check is green, both reviews are clean, and the branch is up to date with `main`.

**Branches.** Branch from `main` as `<type>/<short-topic>`, for example `feat/mic-readiness-gate`. Agents work in a git worktree under `.worktrees/`, which is gitignored.

**Reviews.** Two independent reviews per PR, each in a separate context from the author: a code reviewer (security, correctness, concurrency, maintainability) and a validator that runs the gates and tests the PR's claims. Every finding is fixed or answered in the PR, nits included. Three review rounds at most, then a human decides.

**Clean** means each reviewer's latest report is on the PR's current head commit, approves with zero actionable items, and every earlier finding is fixed or answered. Any push after that, including an update from `main`, needs CI green again and a new review round.

**Merge mechanics.** Squash merge only, with the PR title as the commit subject:

```
gh pr merge <n> --squash --subject "<PR title>" --body "<edited body>" --match-head-commit <reviewed sha> --delete-branch
```

`--match-head-commit` makes the merge fail if anything was pushed after the clean reviews. Check the merge with `gh pr view <n> --json state,mergeCommit` before reporting it, then update `main` with `git pull --ff-only`.

**Merge authority.** A maintainer merges. A PR that touches a paid API backend, a model download larger than the cached set, or the network behaviour of a backend is merged by a maintainer only.

**Privacy rule for contributors.** Never put a real dictation, a real person's name, a real company name, an address, a key or a personal path in code, tests or docs. Use made-up examples such as "Meera Iyer" or "Kavya Labs". `scripts/check_private.py` helps catch slips.
