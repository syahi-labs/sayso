# Contributing to Sayso

## During the beta

We are not taking outside pull requests yet. Issues are welcome: bug reports, ideas, and notes about words Sayso gets wrong. The [forms](https://github.com/syahi-labs/sayso/issues/new/choose) ask what we need to know, and our [code of conduct](CODE_OF_CONDUCT.md) applies there. For a security problem, read [SECURITY.md](SECURITY.md) first. When we open the project to pull requests, this file will say so.

Everything below is how the maintainers work. It is written as plain process, so any person or software agent can follow it from this repository alone. [AGENTS.md](AGENTS.md) is the short entry point; [docs/maintainers.md](docs/maintainers.md) covers merging, releases and the release checks in full.

## Roles

Every PR passes through four roles. The author holds no other role on the same PR, and the two reviewers are never the same person or session. The merge is done by a separate maintainer or a separate merging agent, never by the author's own working context.

- **Author.** Writes the change, its tests and its docs, runs the gates, opens the PR, and fixes or answers every review finding.
- **Code reviewer.** Reads the diff for security, correctness, concurrency and maintainability. Changes nothing, merges nothing, and reports findings on the PR.
- **Validator.** Runs the gates on the PR's head commit and tests the PR's claims by trying them. Changes nothing, merges nothing, and reports results and findings on the PR.
- **Merger.** A separate maintainer or a separate merging agent, never the author's own working context. Checks that the PR is clean, then squash-merges it locally (see [Merge mechanics](#merge-mechanics)).

The two reviewers work in separate contexts from the author and from each other: a separate person, or a separate agent session that has not seen the author's working notes. Each reads the PR and the repository, not the author's reasoning.

## Process

**Commit format.** `<type>: <subject>` in lower case, imperative, no trailing period. Types: `feat`, `fix`, `test`, `docs`, `chore`, `tune` (model or prompt defaults changed on evidence), `refactor`. Subject under 72 characters. Body optional, wrapped at 80, says why and not what.

**Trailers.** Commits, pull request descriptions and merge messages carry no trailer and no "generated with" line.

**House style.** No em dash (U+2014) anywhere in code, comments, tests, docs, commit messages or PR text. The only permitted places are the constant in `src/sayso/textnorm.py` and its test inputs. Short sentences. Devanagari is compared with NFC normalisation and never with `\w` or `\b` regexes. Searching Devanagari with `grep` can silently miss words that contain a nukta, so check Hindi text with Python.

**Local gates, all green before pushing:**

```
HOME=$(mktemp -d) uv run pytest -q
uv run python scripts/check_emdash.py
uv run python scripts/check_private.py
uv run python scripts/check_private.py --log
```

`uv run` installs the `dev` and `build` groups by default (`[tool.uv] default-groups`), so the bundle-check tests that build real PyInstaller archives always run. Always run the tests with `HOME` in a temp folder. The suite must not touch the microphone, the clipboard, a global listener, `~/.config/sayso/` or `~/.local/share/sayso/`. Anything that does is marked `slow` and stays out of the default run.

Tests never reach the network, the slow ones included. A test that tries fails with a message that says what it tried and how to use a stand-in (`tests/no_network/sitecustomize.py`).

**Required CI.** The `tests` workflow (`.github/workflows/tests.yml`) runs the gates on a macOS runner. A PR is mergeable when that check is green, both reviews are clean, and the branch is up to date with `main`. Once the repository is public, the check must be green: a red or missing check blocks the merge.

The one exception is when CI cannot run at all, which is the case while the repository is private. Then the validator runs the exact steps of `tests.yml` locally on a Mac, with `uv sync --locked --python 3.11 --extra whispercpp` first, and says so in its report; the merger runs them again on the squashed commit before pushing; and the close comment records that the merge was made on local gates (see [Merge mechanics](#merge-mechanics)).

**Branches.** Branch from `main` as `<type>/<short-topic>`, for example `feat/mic-readiness-gate`. Agents work in a git worktree under `.worktrees/`, which is gitignored.

**Reviews.** Two independent reviews per PR, each in a separate context from the author: a code reviewer (security, correctness, concurrency, maintainability) and a validator that runs the gates and tests the PR's claims. Every finding is fixed or answered in the PR, nits included. Three review rounds at most, then a human decides.

**Clean** means each reviewer's latest report is on the PR's current head commit, approves with zero actionable items, and every earlier finding is fixed or answered. Any push after that, including an update from `main`, needs CI green again and a new review round.

**Reporting a review.** Each reviewer posts one PR comment per round that names the head commit it reviewed (the full sha), lists each finding with a severity and a file and line, and ends with a verdict: approve, or changes needed. A report on an older commit does not count.

## Merge mechanics

Squash merge only, done locally. Never use GitHub's merge button or `gh pr merge`: they write the merger's personal GitHub name and email into the public history. Every commit on `main` is authored and committed by `Syahi Labs <noreply@syahi.sh>`, and `scripts/check_private.py --log` (run by CI on every push) checks it: it reads the author and committer email of every non-merge commit reachable from `HEAD` and fails on any address other than `noreply@syahi.sh` or one at `example.com`. Merge commits are skipped.

Set the identity once in your clone (repo-local, so it never touches your global git config):

```
git config user.name "Syahi Labs"
git config user.email "noreply@syahi.sh"
```

Then, for PR `<n>` whose clean reviews are on `<reviewed sha>`, run this block as it is. It runs in a subshell with `set -e`, so a failed check stops everything after it:

```
(
  set -e
  git checkout main
  git pull --ff-only
  git fetch origin pull/<n>/head:pr-<n>
  test "$(git rev-parse pr-<n>)" = "<reviewed sha>" || { echo "STOP: pushed after the reviews"; exit 1; }
  git merge --squash pr-<n>
  git commit --author="Syahi Labs <noreply@syahi.sh>" -m "<PR title> (#<n>)" -m "<edited body>"
  test "$(git rev-parse HEAD^{tree})" = "$(git rev-parse pr-<n>^{tree})" || { echo "STOP: branch not up to date"; exit 1; }
  git log -1 --format='%an <%ae> | %cn <%ce>'
)
```

If it stops anywhere after the fetch, run `git reset --hard origin/main` and do not push. The last line must show `Syahi Labs <noreply@syahi.sh>` twice.

**In a worktree.** `git checkout main` fails when `main` is already checked out in another worktree (`git worktree list` shows where). Either run the block in that worktree, or make a throwaway one with `main` detached and drop the `git checkout main` and `git pull --ff-only` lines from the block:

```
git fetch origin
git worktree add --detach .worktrees/merge-<n> origin/main
cd .worktrees/merge-<n>
```

then push with `git push origin HEAD:main` instead of `git push origin main`, and remove it afterwards with `git worktree remove .worktrees/merge-<n>`.

Run the local gates on the squashed commit, then:

```
git push origin main
gh pr close <n> --comment "Merged as <merge sha>."
git push origin --delete <branch>                 # skip for a PR from a fork
git branch -D pr-<n>
```

When CI could not run, the close comment says so: `Merged as <merge sha>, on local gates (CI could not run).`

The sha check plays the part of a guarded merge: if anything was pushed after the clean reviews, stop and start a new review round. The tree check proves the squash is exactly the reviewed branch, which is only true when the branch was up to date with `main`. The body is the PR description, edited to say why, with no trailer. Before deleting a branch that another open PR is based on, retarget that PR to `main`, or GitHub closes it. Check that `main` on GitHub shows the new commit before reporting the merge.

**Merge authority.** A maintainer merges. A PR that touches a paid API backend, a model download larger than the cached set, or the network behaviour of a backend is merged by a maintainer only.

## Outside contributors

This is the path once pull requests are open (see [During the beta](#during-the-beta)).

1. Open or pick an [issue](https://github.com/syahi-labs/sayso/issues) and say you are working on it. For anything larger than a small fix, agree the approach in the issue first.
2. Fork the repository and branch from `main` as `<type>/<short-topic>`.
3. Make the change with tests, keep to the house style above, and run the local gates. You do not need any Syahi account, server or key: the suite fakes every model and device.
4. Open a PR from your fork against `main`. Its title follows the commit format. Describe what changed, why, and how you tested it.
5. CI runs the `tests` workflow on your PR. On a first contribution a maintainer may need to approve the run before it starts.
6. A code reviewer and a validator review it. Push fixes to the same branch; do not force-push over commits a reviewer has already seen unless asked.
7. A maintainer squash-merges it locally as described above. The commit on `main` is authored as Syahi Labs and carries the PR number, so the PR on GitHub stays the record of your work.

By opening a pull request you agree that your contribution is licensed under the Apache License 2.0, as section 5 of [LICENSE](LICENSE) says.

**Privacy rule for contributors.** Never put a real dictation, a real person's name, a real company name, an address, a key or a personal path in code, tests or docs. Use made-up examples such as "Meera Iyer" or "Kavya Labs". One exception: the word list that writes Hindi in Roman script (`src/sayso/roman/english.py`) may include the names of widely known public apps and products that people dictate, so they come back spelled the usual way. Only those: never the name of a company as such (a bank, for example), a client, a partner, a private company or a person. People can add any other name to their own Dictionary. The names stay in that word list: tests, fixtures, examples, PR text and comments never name them, and use made-up names instead. A name that is also an everyday word is written by the sense people dictate. When the everyday sense is often dictated too, Sayso cannot tell which one is meant, so the list gives the everyday word, in lower case; otherwise the name keeps its own spelling. Each of these decisions is recorded in `EVERYDAY_SENSE` or `NAME_SENSE` in that file, and a test holds the list to it. `scripts/check_private.py` helps catch slips.
