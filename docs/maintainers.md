# Maintainer guide

How changes are merged, how a release is built, checked and published, and where the work comes from. It assumes you have read [CONTRIBUTING.md](../CONTRIBUTING.md) and [packaging/README.md](../packaging/README.md). Everything here works from a clone of this repository, `uv`, the Xcode command line tools and the GitHub CLI (`gh`).

## Who decides what

- **Maintainers** review, merge and run the release checks.
- **The founder** gives the explicit OK for anything public and hard to undo: pushing a release tag, publishing a release, changing repository settings, and uploading a model file to the download host.
- A PR that touches a paid API backend, a model download larger than the cached set, or the network behaviour of a backend is merged by a maintainer only (see CONTRIBUTING.md).

## Merging

The full steps are in [CONTRIBUTING.md, Merge mechanics](../CONTRIBUTING.md#merge-mechanics). The short version and the reasons:

- **Squash, locally, as Syahi Labs.** GitHub's merge button and `gh pr merge` record the merger's personal GitHub identity in the public history. So every commit on `main` is authored and committed by `Syahi Labs <noreply@syahi.sh>`, set as the repo-local git identity. `scripts/check_private.py --log` fails CI on any other author or committer email (it also allows `example.com` addresses and skips merge commits), and it reads the whole history, so one slip blocks every later run until it is rewritten.
- **Only the reviewed commit.** Fetch `pull/<n>/head`, check its sha equals the sha both clean reviews name, squash it, and check that the squashed tree equals the PR's tree. A mismatch means a later push or a stale branch: stop.
- **Close, do not merge, on GitHub.** After pushing `main`, close the PR with a comment `Merged as <sha>.` and delete the branch. The PR then shows as closed, not merged; the comment and the `(#<n>)` in the commit subject link the two. When CI could not run, the comment also says the merge was made on local gates.
- **Gates on the squash.** Run the four local gates on the squashed commit before pushing, and watch the `tests` run on `main` afterwards.
- **Stacked PRs.** Retarget a child PR to `main` before deleting its merged base branch, or GitHub closes the child.
- **No personal text in GitHub.** The squash message, the close comment, review comments and the PR text are public. Keep them free of personal names, emails, internal host names and paths.

## The private-details gate

Two checks keep private details out of the public repository.

1. **`scripts/check_private.py`** scans every tracked and untracked (not ignored) file for private-network host suffixes, private and carrier-grade NAT IP addresses, home-folder paths, email addresses other than the allowed ones, and API-key-like tokens. CI runs it on every PR. Add a documentation address to its allow lists only when it is clearly a placeholder.
2. **`scripts/check_private.py --log`** checks the author and committer email of every non-merge commit reachable from `HEAD`. It allows `noreply@syahi.sh` and any address at `example.com`, and skips merge commits.

Neither check reads issue, PR or review text on GitHub, so keep that text to the same standard by hand.

## The remote backend (API contract)

`stt.backend = "remote"` sends each dictation to a speech server instead of the local model. This is the contract the client in `src/sayso/stt/remote.py` speaks:

- The address is `stt.remote_url`. It is empty by default; with no address the backend refuses to start. The repository names no server.
- Each dictation is one HTTP(S) request: `POST {remote_url}/v1/audio/transcriptions`, multipart, with the WAV file and the fields `model` (default `syahi-hinglish`), `language`, `response_format=verbose_json`, `prompt` (built from the user's vocabulary), `mode` (the clean-up mode, per-app styles included) and `refine`. The answer is the finished text.
- `GET {remote_url}/health` says whether the server is ready. `sayso doctor` uses it.
- The error replies the client understands, and what it does with each, are documented in `remote.py`. Anything it does not understand falls back to the local model (`stt.remote_fallback`).
- The Syahi API is one compatible server, invite-only. A PR that changes the request fields or the response handling changes this contract: say so in the PR description, and a maintainer merges it.
- PRIVACY.md, "A remote backend", is the user-facing description and must stay true to the code.

## Releases

A release is two DMGs on a GitHub release page: `Sayso.dmg` (the app downloads its speech model on first run) and `Sayso-offline.dmg` (the model is inside the app). `build.yml` builds both on a tag and attaches them to a DRAFT release. Nothing is ever published automatically.

### 1. Before the version bump

- `main` is green and every PR meant for the release is merged.
- Open issues are triaged: each is fixed, or moved past the release on purpose.
- The Smart clean-up model is on its host at the size and SHA256 pinned in `src/sayso/refine/smart_model.py`, and `smart_model.DOWNLOAD_ENABLED` is on. The tag build checks that `DOWNLOAD_ENABLED` is on and that a HEAD request to the file answers 200 with a `Content-Length` equal to the pinned size. It does not check the SHA256: download the file and compare it with `shasum -a 256` before tagging.
- The llama-cpp-python wheel check in [packaging/README.md](../packaging/README.md#the-llama-cpp-python-wheel-where-it-comes-from-and-what-to-check-at-a-release) is done.

### 2. Version bump

The version has one source, `version` in `pyproject.toml`. Development versions end in `.dev0` (for example `0.1.0.dev0`); the release drops the suffix. In a PR titled `chore: release <version>`:

```
# edit pyproject.toml: version = "<version>"
uv lock
```

and update the version line near the top of README.md. `uv.lock` records the package's own version, so `uv lock` must be run and its diff committed. The tag build fails if the tag does not equal the `pyproject.toml` version. After the release, a second PR moves `main` to the next `.dev0`.

### 3. Build

CI builds on the tag (step 5). Build locally first, as a rehearsal and for the release checks:

```
OFFLINE_MODEL_DIR="$(mktemp -d)" ./packaging/build_dmg.sh
```

This makes `dist/Sayso.dmg` and `dist/Sayso-offline.dmg`, runs the bundle check and prints the sizes. Set `OFFLINE_MODEL_DIR` to a folder that already holds the model to skip the 574 MB download. A manual run of the `build` workflow (Actions, build, Run workflow, on `main`) does the same on GitHub's runner and uploads both DMGs as artifacts; run it at least once before the first tag of a release.

### 4. Release checks

Run every check on the built app with `HOME` in a temp folder. Never open the app with a double-click on an unattended machine, and never use a recording of a real person. Make test clips with `say`, for example:

```
say -o clip.wav --data-format=LEI16@16000 "Meera, the Kavya Labs report is ready. Kal tak bhej dena."
```

For a long clip (the network checks need a process that lives over a minute), join several sentences.

| Check | How | Pass |
| --- | --- | --- |
| Bundle check | `uv run --group build python packaging/check_bundle.py dist/Sayso.app --require-whispercpp --require-llama`, and the same for `dist/offline/Sayso.app` | `bundle check ok`: no PyAV, no codecs, only allowed libraries, licence texts present and equal to the repository, no checkout or home path |
| Selftests | `HOME=$(mktemp -d) dist/Sayso.app/Contents/MacOS/Sayso selftest --expect-stub --expect-whispercpp --expect-llama`; on the offline app add `--expect-bundled-model` | `selftest ok`, onnxruntime telemetry reported off |
| Sizes | `ls -l dist/*.dmg` | Sizes match README.md, docs/install.md and packaging/README.md; update all three together if not |
| Offline | `HOME=$(mktemp -d) sandbox-exec -p '(version 1)(allow default)(deny network-outbound)' dist/offline/Sayso.app/Contents/MacOS/Sayso once --file clip.wav --print` on a few clips | Every clip transcribed, exit 0. Repeat with `Sayso.app` after its one-time model download in the same temp `HOME` |
| No connections in local mode | Run `Sayso once` on a long clip under `sandbox-exec -p '(version 1)(allow default)(allow network-outbound (with report))'`, then read the sandbox reports with `log show --last 10m --predicate 'sender == "Sandbox"'` | No outbound connection, and no `Library/Application Support/Microsoft` folder in the temp `HOME` |
| First run connections | First run of `Sayso.app` in a fresh temp `HOME`, with reporting on as above | Only the speech model host (Hugging Face and the storage host it redirects to). The Smart model, when chosen, comes only from `models.syahi.sh`. Nothing else |
| Files on disk | After a dictation in the temp `HOME` | `history.jsonl` is mode 0600 |
| Private details | Both checks of the gate above. Then a scan of every past commit for keys and tokens: the repository has no tool for this yet (`check_private.py` reads only the working tree and commit emails, and CI runs nothing more), so it is a manual pre-release step with a secret scanner of the maintainer's choice | 0 hits |
| Licence notices | Compare the runtime packages in `uv.lock` (with the `whispercpp` and `smart` extras) and the models with `THIRD_PARTY_NOTICES.md` | Every bundled package and model named, with its licence text in `licenses/` where it ships none |
| Real Mac | The checklist at the end of [packaging/README.md](../packaging/README.md#release-checklist-real-mac), on the draft release's DMGs, not a local build | Every item done |
| Fresh Mac | Someone who has not used Sayso installs it from the draft release by following docs/install.md alone | They dictate into two apps without help; anything they got stuck on is fixed or written into docs/install.md |

Write the results (pass or fail, with numbers) into the release PR or a release-tracking issue. A failure is fixed in its own PR, with tests and two reviews, and the affected checks are run again on a new build.

### 5. Tag

With the founder's OK, on the merged version-bump commit:

```
git fetch origin
git tag -a v<version> <version-bump commit sha> -m "Sayso v<version>"
git push origin v<version>
```

Naming the commit means no checkout is needed, so this also works in a worktree while `main` is checked out elsewhere (where `git checkout main` would fail). Check first that the sha is on `origin/main` (`git branch -r --contains <sha>`).

The tag is annotated, so its tagger is the repo-local Syahi Labs identity. The push starts `build.yml`: it checks the Smart model, builds both DMGs fresh (no caches), runs the bundle check and the selftests, checks that the tag equals the `pyproject.toml` version, and creates a draft release with both DMGs.

### 6. Publish

1. Download both DMGs from the draft release and run the real-Mac and fresh-Mac checks on them.
2. Write the release notes: what is new, known limits, the first-launch "Open Anyway" step (the app is not notarised), and the SHA256 of each DMG (`shasum -a 256 *.dmg`). No personal names, no internal hosts.
3. With the founder's OK, publish the draft.
4. Check the "latest release" links in README.md and docs/install.md, and the issues link, now that they resolve.
5. Open the PR that moves `main` to the next `.dev0` version.

If a published release turns out broken, do not delete it silently. Mark it in its notes, fix forward with a new patch version, and say what happened in the new notes.

## Transcribe while talking: the check before it goes on

`stt.transcribe_while_talking` (src/sayso/live.py) is off by default. The suite proves, with a fake model, that a piece decoded early is used only where it matches the final split and that the text then equals the full decode, that the audio and key threads do not wait on the background thread, and that the stall meter below catches a call that holds Python's GIL. Three things only a real model can show: that whisper.cpp gives a piece the same result whenever it is decoded, that a decode stopped part way (Esc, or a key-up that cannot use it) leaves nothing behind that changes the next decode, and that a background decode does not hold the GIL long enough to stall the audio callback. Before a PR turns the default on, run on an Apple Silicon Mac that is otherwise quiet:

```
uv sync --extra whispercpp
uv run python scripts/live_parity.py --make-clips /tmp/live-clips
uv run python scripts/live_parity.py --join-clips ~/parity-utterances /tmp/live-real
uv run python scripts/live_parity.py /tmp/live-clips --real /tmp/live-real --out /tmp/live-parity.json
```

The clips:

- `--make-clips` writes made-up long dictations with `say`. Install a Hindi voice first under System Settings > Accessibility > Spoken Content > System Voice (for example Lekha); without one only an English clip is written.
- Real speech is required for a pass, in its own folder given with `--real`: a public set whose licence allows commercial use, such as the Hindi (`hi_in`) part of FLEURS (google/fleurs on Hugging Face, CC BY 4.0), or your own recordings. Real recordings stay on your Mac, outside the repository: they are never committed or shipped, and the report holds no text. `--join-clips SRC DST` joins short 16-bit PCM WAV utterances into 30 to 60 s dictations, with pauses between them and light noise on every second one (convert other formats first, for example `afconvert -f WAVE -d LEI16@16000 in.wav out.wav`).

Every clip runs with `stt.language` hi and with auto (`--languages`), `--repeats` times (2 by default). A run plays its clip twice in real time, once with no background decoder (the baseline for the stall check) and once into the background decoder, so the whole check takes about eight times the clips' total length. `--set KEY=VALUE` changes a speech setting as `sayso --set` does; the real config and vocabulary are not read.

Pass, all of:

- No errors, and on every run the transcript with the setting on equals today's, field for field.
- Today's path gives the same transcript twice in a row (`stable`). If it does not, look at that before anything else.
- Every piece used from the background, decoded again on its own afterwards, is the same piece (`re-decode`), scores included: the quiet stock-phrase guard reads them.
- A decode right after a stopped one gives the same piece as before it (`after abort`). Each run decodes the clip's first final chunk, then decodes it again with whisper.cpp told to stop part way (the abort callback turns true on its third ask), then once more, and compares the first and the last. A backend that cannot stop a decode part way (faster-whisper) runs the stopped decode to the end; the table says `not cut` and the check shows nothing there.
- The stall. A ticker thread wakes every 5 ms during both playbacks, as the audio callback would. A run fails when its worst lateness with the decoder is over the larger of `--max-stall-ms` (100) and twice the baseline's, or when it was late by more than `--max-stall-ms` at least twice more often than in the baseline. With no decoder at all, the Mac has woken the ticker up to about 95 ms late, so one worst case is mostly the scheduler; the GIL holds this is for last longer (loading the voice detector cold held it for about 330 ms).
- Every run that could reuse a piece used at least one from the background. What a run could reuse (`reusable`) is worked out without the code under test: the final chunks that whole-pass voice detection finds settled in the clip without its last 5 s of playback (`--reuse-margin-s`: a look for finished pieces, once a second, and one decode), once the background has started (20 s into the recording), and that key-up decodes in Hindi, the language the background decodes in. A chunk that settles only near key-up cannot be decoded early: for example the first of two when the pause between them is under 1.5 s and the speech runs to the end, as can happen in a `--join-clips` clip. Such a run, or one that comes out English, does not count. There must be at least one run that could reuse, one on real speech and one with `stt.language = auto`.

The script prints a table and exits 0 on a pass. Paste the table and the JSON summary into the PR that changes the default, with the median key-up times of both paths. Outside the pass rule the table also shows:

- `wait ms`: key-up waiting for a background decode still running, which it does only when that piece is one of the final chunks. `unused` marks a wait for a piece that was then not used (for example key-up detected another language in it); that costs at most one piece per dictation.
- `plan ms max/total`: the background's CPU time finding finished pieces. Each look runs the voice detector only over the audio that is new since the last look.
- `retries`: Sayso's own repeat retry (a second decode at temperature 0.4). whisper.cpp's own temperature fallback inside one decode (`temperature_inc`) is not visible from Python, so it is not measured; `stable` and `re-decode` are what would show it giving different results.

Known going in: pywhispercpp 1.5.1 releases the GIL around the decode (`whisper_full`) but, read from the compiled module, not around `whisper_pcm_to_mel` and `whisper_lang_auto_detect`, the language detection `stt.chunk_language = "auto"` runs once per piece. So the background thread never detects a language: it decodes a piece as Hindi, and key-up runs the detection on every chunk as today and uses a background piece only when the detection agrees. An English piece is decoded again at key-up. A background decode that can no longer be used (Esc, or key-up has no use for it) is cut short through whisper.cpp's abort callback, after the encoder pass or decoder step it is in; each ask takes the GIL for a moment, which the stall check covers. Loading the voice detector holds the GIL as well, so the background starts nothing until the start-up warm-up (`cli.warm_voice_detection`) or a first voice detection has loaded it. After a pywhispercpp upgrade, run the check again.

## Where the work is

- **The backlog is the [GitHub issues](https://github.com/syahi-labs/sayso/issues).** Bugs, guard gaps, wrong words and ideas all go there. A new contributor starts from an open issue; the `good first issue` label marks small, self-contained ones.
- **Release blockers** are issues mentioned in the release PR or the release-tracking issue.
- **Known limits** that are accepted for now are written down in README.md (for example the Basic tier's limits and the stock-phrase guard's known gap) and PRIVACY.md. A change that closes one updates those files.
- When you find a problem outside the scope of your PR, open an issue for it instead of widening the PR.
