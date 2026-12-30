# Maintainer guide

How changes are merged, how a release is built, checked and published, and where the work comes from. It assumes you have read [CONTRIBUTING.md](../CONTRIBUTING.md) and [packaging/README.md](../packaging/README.md). Everything here works from a clone of this repository, `uv`, CMake, the Xcode command line tools and the GitHub CLI (`gh`).

## Who decides what

- **Maintainers** review, merge and run the release checks.
- **The founder** gives the explicit OK for anything public and hard to undo: pushing a release tag, publishing a release, changing repository settings, and uploading a model file to the download host.
- A PR that touches a paid API backend, a model download larger than the cached set, or the network behaviour of a backend is merged by a maintainer only (see CONTRIBUTING.md).

## Merging

The full steps are in [CONTRIBUTING.md, Merge mechanics](../CONTRIBUTING.md#merge-mechanics). The short version and the reasons:

- **Squash, locally, as Syahi Labs.** GitHub's merge button and `gh pr merge` record the merger's personal GitHub identity in the public history. So every commit on `main` is authored and committed by `Syahi Labs <noreply@syahi.sh>`, set as the repo-local git identity. `scripts/check_private.py --log` fails CI on any other author or committer email (it also allows `example.com` addresses and skips merge commits), and it reads the whole history, so one slip blocks every later run until it is rewritten.
- **Only the reviewed commit.** Fetch `pull/<n>/head`, check its sha equals the sha both clean reviews name, squash it, and check that the squashed tree equals the PR's tree. A mismatch means a later push or a stale branch: stop.
- **Close, do not merge, on GitHub.** After pushing `main`, close the PR with a comment `Merged as <sha>.` and delete the branch. The PR then shows as closed, not merged; the comment and the `(#<n>)` in the commit subject link the two.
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

- The address is `stt.remote_url`. It is empty by default; with no address the backend refuses to start. It must use `https://` unless the server is on the same Mac (`validate_remote_url`, the rule of `refine.base_url`), and a redirect is followed only to `https://`. The repository names no server.
- Each dictation is one HTTP(S) request: `POST {remote_url}/v1/audio/transcriptions`, multipart, with the WAV file and the fields `model` (default `syahi-hinglish`), `language`, `response_format=verbose_json`, `prompt` (built from the user's vocabulary), `mode` (the clean-up mode, per-app styles included) and `refine`. The answer is the finished text.
- Transcribe Again (`src/sayso/again.py`) sends the same request for a saved recording. When a dictation begins meanwhile, Sayso closes that connection, during the upload as well as while the server works. A server that takes one request at a time should stop working once the connection is closed. If it does not notice, the request of the dictation arrives while it is still at work: the dictation waits, or gets the server's `server_busy` answer.
- `GET {remote_url}/health` says whether the server is ready. `sayso doctor` uses it.
- The error replies the client understands, and what it does with each, are documented in `remote.py`. Anything it does not understand falls back to the local model (`stt.remote_fallback`).
- The Syahi API is one compatible server, invite-only. A PR that changes the request fields or the response handling changes this contract: say so in the PR description, and a maintainer merges it.
- PRIVACY.md, "A remote backend", is the user-facing description and must stay true to the code.

## A new connection

PRIVACY.md has one table of every connection Sayso can make, and `tests/test_connections.py` holds it to the code. The test fails when a new function can open a connection, hand over to a library that can, or start a program that can, and nobody has said which row of the table it belongs to. It fails for a new library and a new web address too. So a PR with a new connection adds its row, and a place that opens none goes on the test's second list with a few words on what it does instead. Code that reaches a server from the settings uses `src/sayso/connect.py`, so that what goes to a server on the same Mac never passes a web proxy and is not sent on after a redirect. Clean-up on a server of your own (`src/sayso/refine/openai_refiner.py`) is the one that does not need it: it never uses a proxy and follows no redirect.

Some libraries go online by themselves, such as `huggingface-hub` and `onnxruntime`. The test names them with the version somebody has looked at, and it reads `uv.lock`. So it fails after an upgrade of one of them, and for every new package. Then look at what the new version sends: read its release notes, search its code for web addresses and for "telemetry", and correct PRIVACY.md if needed. After that, write the new version into the test.

**What the test does not see:** a second connection inside a function it already lists, and whether the columns "What is sent" and "When" are true. Read those two against the code when you change such a function. It also does not see when a library goes online in a place it knows. That is how [#70](https://github.com/syahi-labs/sayso/issues/70) stayed unseen: Sayso gives faster-whisper the name of a model, the table said that this is a download, and for some names faster-whisper asked Hugging Face at every start. So when you change such a place, load a model that is already on the Mac and record the requests. `test_every_cached_model_loads_without_a_request` in `tests/test_whisper_local.py` shows how. On the built app, "No connections in local mode" and "First run connections" in the [release checks](#4-release-checks) see everything, but only with the settings they use.

## Releases

A release is two DMGs on a GitHub release page: `Sayso.dmg` (the app downloads its speech model on first run) and `Sayso-offline.dmg` (the model is inside the app). `build.yml` builds both on a tag and attaches them to a DRAFT release. Nothing is ever published automatically.

### 1. Before the version bump

- `main` is green and every PR meant for the release is merged.
- Open issues are triaged: each is fixed, or moved past the release on purpose.
- The default speech model is on its host: `https://models.syahi.sh/ggml-large-v3-turbo-q5_0.bin` has the size and SHA256 pinned in `src/sayso/stt/models.py`. The tag build checks the size with a HEAD request, and when it builds `Sayso-offline.dmg` it downloads the file and checks the SHA256 (`packaging/build_dmg.sh` with `OFFLINE_MODEL_DIR`).
- The Polished clean-up model is on its host at the size and SHA256 pinned in `src/sayso/refine/smart_model.py`, and `smart_model.DOWNLOAD_ENABLED` is on. The tag build checks that `DOWNLOAD_ENABLED` is on and that a HEAD request to the file answers 200 with a `Content-Length` equal to the pinned size. It does not check the SHA256: download the file and compare it with `shasum -a 256` before tagging.
- The llama-cpp-python wheel check in [packaging/README.md](../packaging/README.md#the-llama-cpp-python-wheel-where-it-comes-from-and-what-to-check-at-a-release) is done.
- Look whether a new sounddevice is out. When it has the cure for a stop that hangs, the app needs [no PortAudio of its own](../packaging/README.md#portaudio-is-built-here) any more.

### 2. Version bump

The version has one source, `version` in `pyproject.toml`. Development versions end in `.dev0` (for example `0.1.0.dev0`); the release drops the suffix. In a PR titled `chore: release <version>`:

```
# edit pyproject.toml: version = "<version>"
uv lock
```

Then change the version in the line "Early beta, version ..." near the top of README.md and README.hi.md. At 0.1.0 only, also take out the comment above that line and the two lines below it, an empty one and the one that says the first download is not out yet; the version line stays. `tests/test_docs.py` checks both. Give the version its date in CHANGELOG.md. `uv.lock` records the package's own version, so `uv lock` must be run and its diff committed. The tag build fails if the tag does not equal the `pyproject.toml` version. After the release, a second PR moves `main` to the next `.dev0`.

`docs/images/social-preview.png` is the picture shown with a link to the repository. GitHub does not read it from here: when it changes, upload it by hand in the repository's settings (General, Social preview).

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
| Bundle check | `uv run --group build python packaging/check_bundle.py dist/Sayso.app --require-whispercpp --require-llama`, and the same for `dist/offline/Sayso.app` | `bundle check ok`: no PyAV, no codecs, only allowed libraries, PortAudio with its cure, no Windows file, no file built for a newer macOS than the app asks for, licence texts present and equal to the repository, no checkout or home path |
| Selftests | `HOME=$(mktemp -d) dist/Sayso.app/Contents/MacOS/Sayso selftest --expect-stub --expect-whispercpp --expect-llama`; on the offline app add `--expect-bundled-model` | `selftest ok`, onnxruntime telemetry reported off |
| Sizes | `ls -l dist/*.dmg` | Sizes match README.md, README.hi.md, docs/install.md and packaging/README.md; update them together if not |
| Offline | `HOME=$(mktemp -d) sandbox-exec -p '(version 1)(allow default)(deny network-outbound)' dist/offline/Sayso.app/Contents/MacOS/Sayso once --file clip.wav --print` on a few clips | Every clip transcribed, exit 0. Repeat with `Sayso.app` after its one-time model download in the same temp `HOME` |
| No connections in local mode | Run `Sayso once` on a long clip under `sandbox-exec -p '(version 1)(allow default)(allow network-outbound (with report))'`, then read the sandbox reports with `log show --last 10m --predicate 'sender == "Sandbox"'` | No outbound connection, and no `Library/Application Support/Microsoft` folder in the temp `HOME` |
| First run connections | First run of `Sayso.app` in a fresh temp `HOME`, with reporting on as above | With the default settings, only `models.syahi.sh`: for the speech model and, when chosen, the Polished clean-up model. Nothing from Hugging Face, and nothing else |
| Files on disk | After a dictation in the temp `HOME` | `history.jsonl` is mode 0600 |
| Meaning kept | `uv run --extra smart python scripts/eval_meaning.py`, from the repository and not the built app, with the Polished clean-up model already in place ([what it counts, and its bar](#does-clean-up-keep-the-meaning)) | `The bar is met.`, exit 0. The table goes into the release PR |
| Private details | Both checks of the gate above. Then a scan of every past commit for keys and tokens: the repository has no tool for this yet (`check_private.py` reads only the working tree and commit emails, and CI runs nothing more), so it is a manual pre-release step with a secret scanner of the maintainer's choice | 0 hits |
| Licence notices | Compare the runtime packages in `uv.lock` (with the `whispercpp` and `smart` extras) and the models with `THIRD_PARTY_NOTICES.md`, and the line `shared libraries in the app` in the log of the build. For code inside compiled packages see [licenses/compiled-parts.md](../licenses/compiled-parts.md): a test compares the Rust libraries with the lists in the wheels. For ctranslate2, pywhispercpp, llama-cpp-python and pyyaml, look at what a new version brings along, and for the Rust libraries at the files with a licence of their own | Every bundled package, library and model named, with its licence text in `licenses/` where it ships none |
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

The tag is annotated, so its tagger is the repo-local Syahi Labs identity. The push starts `build.yml`: it checks both model files on their host, builds both DMGs fresh (no caches), runs the bundle check and the selftests, takes `Sayso.dmg` through a first run on macOS 15 and 26, checks that the tag equals the `pyproject.toml` version, and creates a draft release with both DMGs. The first run on macOS 27 is a job of its own, `first-run-27`. The draft does not wait for it, because GitHub has few such Macs. When a first run fails for a reason outside Sayso, such as a connection that keeps dropping or a Mac that GitHub never had free, "Re-run failed jobs" on the page of the run is enough: it takes the same disk image.

### 6. Publish

1. Download both DMGs from the draft release and run the real-Mac and fresh-Mac checks on them. On the page of the run, `first-run-27` has to be green too. If GitHub has no such Mac, do one of these two checks on a Mac with macOS 27.
2. Write the release notes: what is new, known limits, the first-launch "Open Anyway" step (the app is not notarised), and the SHA256 of each DMG (`shasum -a 256 *.dmg`). No personal names, no internal hosts.
3. With the founder's OK, publish the draft.
4. Check the "latest release" links in README.md, README.hi.md and docs/install.md, Open Download Page in the menu, and the issues link, now that they resolve.
5. Open the PR that moves `main` to the next `.dev0` version.

If a published release turns out broken, do not delete it silently. Mark it in its notes, fix forward with a new patch version, and say what happened in the new notes.

## Does clean-up keep the meaning

A clean-up that loses a "no" or changes an amount is worse than no clean-up. `scripts/eval_meaning.py` takes 240 made-up dictations (`tests/fixtures/meaning_lines.tsv`: English, Hinglish and Hindi) from the speech model's text to the paste, with the real clean-up model. Each line names what has to survive: names, numbers and amounts, times and dates, and every "no" (not, never, nahi, mat). Code compares, not a judge: all of it has to be in the pasted text, as it was heard and in the same order. No "no" and no number may be added, in digits or as a word (two, do, दो).

Run it before every release, and when the Polished clean-up model or a check on its answers (`src/sayso/refine/guards.py`) changes. The model has to be in Sayso's models folder already; nothing is downloaded and nothing leaves the machine. `--show` prints each line with a fault.

```
uv run --extra smart python scripts/eval_meaning.py --show
```

The bar, written before the first run:

- No number, no time and no "no" is lost, changed or added in the pasted text, and no name is lost.
- At most 1 name in 100 comes out in another spelling.

A release that misses it has a fault, which gets an issue of its own. The bar stays, and so do the lines: do not change one because a model gets it wrong.

The last column of its table is what the model itself wrote, before Sayso's checks on the answer. It has no bar. It shows how often those checks have to step in.

This is a first check. It does not see a changed meaning that keeps all these words, such as "before the meeting" where "after the meeting" was said, and it does not look at marks: a statement that got a question mark passes. It is also stricter than a reader: "4:30 p.m." for "4:30 pm" counts as a fault, though it means the same. A changed number or "no" counts in two rows, as lost and as added. A clean run is no proof either. A slip as rare as 1 in 200 can hide from 240 lines.

### First result

2026-12-23, with the model file that Sayso downloads (`sayso-smart-v3-q4_k_m.gguf`), but through llama.cpp's own server on the processor of a Linux computer. A Mac runs it on its graphics chip and may differ in a line or two.

| | named | pasted text, in that run | pasted text, with the number check | the model's own answer |
|---|---|---|---|---|
| names lost | 191 | 0 | 0 | 0 |
| names in another spelling | 191 | 0 | 0 | 0 |
| numbers and amounts lost or changed | 205 | 8 | 0 | 9 |
| times and dates lost or changed | 176 | 0 | 0 | 0 |
| "no" lost or changed | 216 | 0 | 0 | 1 |
| "no" added | | 0 | 0 | 0 |
| numbers added | | 0 | 0 | 0 |
| lines with any of these | 240 | 8 | 0 | 9 |

**That run missed the bar, and Sayso meets it now.** Eight numbers that were said twice on purpose were pasted once: `4 4 8 2` as `4 8 2`, and "do do" (two each) as "do". The run was before the check on numbers from [#55](https://github.com/syahi-labs/sayso/pull/55), which stops this. The model's 240 answers were kept and put through Sayso's checks again with it, without a new run of the model: Sayso turns down all nine wrong ones and pastes the Light clean-up. The ninth had lost a "मत" (don't) as well, which the check on words had caught already.

The lines grew that day. The very first run had the first 156 of them, and 3 of 131 numbers were pasted wrong. But 118 of its 156 answers were the line as it was heard: the model had little to do. So 84 harder lines were added. None of the first ones was changed.

The 240 answers were also read one by one. The script had found every wrong word. What it does not look at: six statements in Roman script got a question mark.

## Transcribe while talking: the check before it goes on

`stt.transcribe_while_talking` (src/sayso/live.py) is off by default. Anyone can turn it on in the Settings page of the Sayso window; this check comes before the default changes. What it promises is the same decode, of the same audio with the same settings, that key-up would run: not the same text. Sayso's default decoding is not repeatable. whisper.cpp's beam search (beam size 5) draws its candidates at random, and one decoder's random state runs on from one decode to the next, background decodes included, so a decode made early moves the draws of every decode after it; on both backends the temperature fallback decodes again by sampling when a decode fails its checks. So two runs of today's path on the same clip can already differ, and a piece decoded early is one more draw of the same decode, as a second run with the setting off would be.

The suite proves, with a fake model whose decode is repeatable, that a piece decoded early is used only where it matches the final split and that the text then equals the full decode, that the audio and key threads do not wait on the background thread, and that the stall meter below catches a call that holds Python's GIL. A real model has to show four things: that reuse is exact where decoding is repeatable; that under the default decoding the transcripts with the setting on are no farther from today's than today's are from each other, beyond what chance explains; that a decode stopped part way (Esc, or a key-up that cannot use it) leaves nothing behind that changes the next decode; and that a background decode does not hold the GIL long enough to stall the audio callback.

So `scripts/live_parity.py` runs twice on each backend the setting can run on (whisper.cpp, and faster-whisper on CUDA), once with each `--decoding`:

- `--decoding deterministic`: greedy decoding (beam size 1) at temperature 0 with the fallback ladder off, on both backends, so the same audio always decodes to the same text. Reuse must be exact: the mechanism check.
- the default (`--decoding default`): the decoding Sayso ships, judged against chance. Every run decodes its clip `--today-runs` times on today's path (3) and plays it `--on-runs` times with the setting on (3), each with its own key-up, so the report has the spread of today's transcripts (`spread %`), the spread of those with the setting on (`on spread %`), the difference between the two sides (`on vs today %`), the `excess`: how much farther the transcripts with the setting on are from today's than today's are from each other (`on vs today %` less `spread %`), and the `gap`: how much farther apart the two sides are than the transcripts within each side. All are edit distance in characters over the longer text, as a mean over pairs.

On an Apple Silicon Mac that is otherwise quiet (whisper.cpp on Metal):

```
uv sync --extra whispercpp --extra smart
uv run python scripts/live_parity.py --make-clips /tmp/live-clips
uv run python scripts/live_parity.py --join-clips ~/parity-utterances /tmp/live-real
uv run python scripts/live_parity.py --join-clips ~/parity-utterances /tmp/live-real --english-first ~/parity-utterances-en
uv run python scripts/live_parity.py /tmp/live-clips --real /tmp/live-real --decoding deterministic --out /tmp/live-exact.json
uv run python scripts/live_parity.py /tmp/live-clips --real /tmp/live-real --out /tmp/live-default.json
```

On Linux, the script needs no display (it never imports the key listener) and no microphone. Copy the clip folders over (`--make-clips` needs the macOS `say`; `--join-clips` runs anywhere). The split at pauses runs only on a GPU (CUDA, or Metal for whisper.cpp), so on a machine without one `--chunk-on-cpu` applies the GPU-only rules on the CPU: the run then decodes as the GPU would, and its timings say nothing about the GPU. A piece's language and its decode take longer on a CPU, so raise `--reuse-margin-s` (15 to 20) to keep `reusable` to what the machine could have done in time: with whisper.cpp large-v3-turbo (q5_0) on 8 CPU threads, the language took about 4.6 s and the decode about 5 s for a 7 to 25 s piece. whisper.cpp on the CPU, from the app's models folder (`~/.local/share/sayso/models` on Linux):

```
uv sync --locked --python 3.11 --extra whispercpp
uv run python scripts/live_parity.py CLIPS --real REAL --set stt.backend=whispercpp --set stt.whispercpp_gpu=false --chunk-on-cpu --reuse-margin-s 20 --decoding deterministic --out whispercpp-exact.json
uv run python scripts/live_parity.py CLIPS --real REAL --set stt.backend=whispercpp --set stt.whispercpp_gpu=false --chunk-on-cpu --reuse-margin-s 20 --out whispercpp-default.json
```

On Linux `stt.backend = auto` is faster-whisper, hence `--set stt.backend=whispercpp`. The ggml model is read from the folder the app uses (`--set stt.whispercpp_models_dir=DIR`, then `SAYSO_MODELS_DIR`, then the default above; `~/Library/Application Support/Sayso/models` on a Mac), or from a file given with `--ggml FILE`, which implies the whisper.cpp backend. The script never downloads a model and writes nothing next to it; it stops when the file is missing, and the report says whether the file is the pinned one (`model_is_pinned`: same size and SHA256). `--set stt.whispercpp_threads=N` sets the CPU threads (0: whisper.cpp's own choice).

faster-whisper on CUDA (`--chunk-on-cpu` and `--set stt.device=cpu --set stt.compute_type=int8` for a CPU run):

```
uv sync --locked --python 3.11
HF_HUB_OFFLINE=1 uv run python scripts/live_parity.py CLIPS --real REAL --set stt.backend=whisper --set stt.whisper_model=large-v3-turbo --set stt.device=cuda --set stt.compute_type=float16 --decoding deterministic --out faster-whisper-exact.json
HF_HUB_OFFLINE=1 uv run python scripts/live_parity.py CLIPS --real REAL --set stt.backend=whisper --set stt.whisper_model=large-v3-turbo --set stt.device=cuda --set stt.compute_type=float16 --out faster-whisper-default.json
```

faster-whisper loads its model from its own Hugging Face cache; `HF_HUB_OFFLINE=1` keeps it from fetching one that is not there.

The clips:

- `--make-clips` writes made-up long dictations with `say`. Install a Hindi voice first under System Settings > Accessibility > Spoken Content > System Voice (for example Lekha); without one only an English clip is written.
- Real speech is required for a pass, in its own folder given with `--real`: a public set whose licence allows commercial use, such as the Hindi (`hi_in`) part of FLEURS (google/fleurs on Hugging Face, CC BY 4.0), or your own recordings. Real recordings stay on your machine, outside the repository: they are never committed or shipped, and the report holds no text. `--join-clips SRC DST` joins short 16-bit PCM WAV utterances into 30 to 60 s dictations, with pauses between them and light noise on every second one (convert other formats first, for example `afconvert -f WAVE -d LEI16@16000 in.wav out.wav` on a Mac or `ffmpeg -i in.wav -ar 16000 -ac 1 -c:a pcm_s16le out.wav`).
- Clips that start in English, for the English rule and the wait rule below: `--join-clips SRC DST --english-first EN` writes `en-first-NN.wav` clips of 18 to 24 s of the utterances in EN (for example the English `en_us` part of FLEURS), a 2.5 s pause, then 2 to 8 s of the Hindi ones in SRC, with short pauses inside each part, so each part is usually one chunk and the English speech settles in time to be reused, a few seconds before key-up. Key-up then comes while the background is still on the English chunk often on a CPU, but rarely on a Mac's GPU: in a trial with a stand-in for the model at a Mac's speed, 5 of 64 playbacks of such clips waited, and none with a build that decodes English pieces as Hindi, so a pass on them says little about the wait rule. So every second pair of clips (`en-first-NN-short`) ends 0.5 to 2 s into the Hindi instead: there key-up comes while the background is still on the English chunk, also on a Mac (in the same trial, such a build waited for nothing in 30 of 32 playbacks). Put them in the `--real` folder, as the commands above do: the check reads only the files directly in that folder. An utterance too long for the part it would go into is kept for a later one.

Every clip runs with `stt.language` hi and with auto (`--languages`), `--repeats` times (2 by default). A run decodes the clip three times on today's path and plays it in real time four times: once with no background decoder (the baseline for the stall check), then `--on-runs` times (3) into a new background decoder, each with its own key-up, decoding again every piece each of them used. With the defaults that is a little over 16 times the clips' total length on a GPU (two languages, two repeats, four playbacks each), and longer on a CPU, where every decode takes a while; `--repeats 1` halves it. `--set KEY=VALUE` changes a speech setting as `sayso --set` does; the real config and vocabulary are not read.

Pass, with either decoding:

- No errors, and no background decode that raised (`failed`). In the app a decode that raises stops the background for the rest of the dictation and key-up decodes the rest itself, so the text is right, but the check fails.
- The stall. A ticker thread wakes every 5 ms during every playback, twice as often as the recorder looks for sound. The recorder can be held up for about 0.4 to 0.5 s before it loses sound, depending on the microphone, and for about a quarter of a second with an old headset of 8,000 samples a second (`LATENCY_S` in `recorder.py`); this check asks for less, because what holds up the recorder holds up the keys and the recording bar too. A run fails when, in any of its playbacks with the decoder, its worst lateness is over the larger of `--max-stall-ms` (100) and twice the baseline's, or it was late by more than `--max-stall-ms` on at least two more ticks than in the baseline. With no decoder at all, the Mac has woken the ticker up to about 95 ms late, so one worst case is mostly the scheduler. The stalls this check is for last longer: loading the voice detector cold held the GIL for about 330 ms, and whisper.cpp's `auto_detect_language` holds it for the mel step and an encoder pass (4.6 s on 8 CPU threads).
- Reuse, over the set. What a run could reuse (`reusable`) is worked out without the code under test: the final chunks that whole-pass voice detection finds settled in the clip without its last 5 s of playback (`--reuse-margin-s`: a look for finished pieces, once a second, the piece's language and one decode), once the background has started (20 s into the recording), and that key-up decodes in Hindi or English: the background finds each piece's language as key-up does and decodes it in that language (with `stt.chunk_language = configured`, in the language set; with that and `stt.language = auto` the background decodes nothing). A chunk that settles only near key-up cannot be decoded early: for example the first of two when the pause between them is under 1.5 s and the speech runs to the end, as can happen in a `--join-clips` clip. Such a run does not count. A piece can also be rightly left unused: key-up detected another language in it (on whisper.cpp, after the background found a third language first and decoded the piece as Hindi, or after a language step that failed), a guard flagged it (seen on a joined clip with noise), or it came back without text (`empty`: pywhispercpp does not report a decode that fails inside whisper.cpp). So reuse is counted in chunks: of the reusable chunks, each counted once for every playback with the setting on, at least `--min-chunk-share` (0.5) must have been reused. The report lists the playbacks that reused fewer, with the reason for each reusable chunk they left: the word the app records for a piece it set aside (`other_language`, `guard`, `empty`, `boundary_moved`...), or `not_decoded` (the background had not reached the chunk by key-up), `timed_out` (key-up waited for its decode until the wait ran out; the list gives the wait), `background_failed`, or `no_reason` when nothing set its piece aside. The share alone fails a build that stops after one piece a dictation only when the runs that could reuse average more than two reusable chunks, so there is a second rule over the set: when some run could reuse two or more chunks, some playback must have reused two or more. Keep clips with two or more reusable chunks in the set, such as `hi-twice` from `--make-clips`, three of whose four chunks settle in time: on a set where no run could reuse two, a build that stops after one piece cannot be told from a correct one. There must be at least one run that could reuse, and reuse on real speech and with `stt.language = auto`.
- English pieces, over the set. The chunks key-up decodes in English are counted on their own as well (`reusable` and `reused` say `(n en)`): when some run could reuse one, at least `--min-chunk-share` of them, and one at least, must have been reused, so a build that decodes English pieces in another language than key-up fails even when the Hindi ones carry the share. A set where no run could reuse such a chunk fails too, as one without real speech does: it shows nothing about English pieces. Add clips that start in English (`--english-first`, above).
- No unused wait. Key-up waits for the background's work on a piece (its language, then its decode) only when the piece's chunk is one of the final chunks. A playback where key-up waited and then did not use the piece fails the set, whatever the reason, which the list gives (`other_language`, `guard`, `timed_out`...): that wait bought nothing. A piece that came back without text (`empty`) is the exception, named in a note: its decode gave nothing, which key-up could not know before it waited. Whether key-up had to wait at all is only reported, with a note when no playback waited: on a Mac's GPU the background is often done with every piece before the key comes up, and then a pass says nothing about this rule. The `-short` English-first clips are made to have key-up wait.

With `--decoding deterministic`, also:

- On every run each transcript with the setting on equals today's, field for field.
- Today's path gives the same transcript every time (`stable`). If it does not, the decoding is not repeatable on that machine: look at that before anything else.
- Every piece used from the background, decoded again on its own afterwards, is the same piece (`re-decode`), scores included: the quiet stock-phrase guard reads them.
- A decode right after a stopped one gives the same piece as before it (`after abort`). Each run decodes the clip's first final chunk, then decodes it again with whisper.cpp told to stop part way (the abort callback turns true on its third ask), then once more, and compares the first and the last. A backend that cannot stop a decode part way (faster-whisper) runs the stopped decode to the end; the table says `not cut` and the check shows nothing there. This check runs only under deterministic decoding: under sampled decoding the third decode can differ from the first with no abort at all.
- Nothing was sampled (`sampled`, where the backend says: faster-whisper does per segment) and Sayso's repeat retry never ran (`retries`).

With the default decoding, also:

- The excess and the gap, against chance. If the setting changes nothing, a run's six transcripts are six draws of the same decode, and which three had the setting on is only a label. So for every run the script works out two numbers, both zero on average with no change. The excess is the mean difference between a transcript with the setting on and one of today's, less the mean difference between two of today's. The gap is the same mean difference, less the mean difference between two transcripts on the same side, either side. A change that moves every transcript with the setting on the same way raises both, and the gap shows it more steadily, as it averages twice as many pairs within the sides. A change that moves each transcript its own way (a random slip in each dictation) spreads that side out twice as far as it moves it from today's, so it leaves the gap near zero and shows in the excess. Then the script deals the labels out again within every run, 9,999 times from a fixed seed, and counts how often each mean over the set comes out at least as large as the real one. The set fails when either mean is over `--spread-margin` points (1) and a value that large came up in under 2.5% of the shuffles. Both thresholds are fixed here, before the run that decides the default, and are not tuned to its results; the 2.5% is a constant in the script, not a flag. Two checks at 2.5% each: so with no change a set fails at most one time in 20, and less often with the margin, whatever the model's own spread. With three runs a side, a set of one run cannot fail: chance deals its six transcripts out the real way one time in 20, which is over 2.5%. In a larger set one run that moved far can fail it, when chance has the other runs lean the same way. The suite holds the rule to this on simulated transcripts: of 100 sets with no change, at least 95 pass; a set where every transcript with the setting on has the same word changed at the same place fails, and so does one where each has a word changed at a place of its own.
- `same as` (which of today's runs a transcript with the setting on equals, if any), `stable` and `re-decode` are shown, not judged.

The script prints a table and exits 0 on a pass. Paste the tables and the JSON summaries of both decodings, for each backend, into the PR that changes the default, with the median key-up times of both paths. Outside the pass rule the table also shows:

- `wait ms`: key-up waiting for the background's work on a piece still running (its language, then its decode), which it does only when that piece is one of the final chunks. `unused` marks a wait for a piece that was then not used, with the reason (for example `other_language`, or `timed_out` when the wait ran out after 30 s and key-up decoded the chunk itself), and fails the set (above). On faster-whisper, key-up's own decodes also wait behind a background decode it did not wait for, as the model runs one decode at a time: `live s` includes that wait, `wait ms` does not.
- `plan ms max/total`: the background's CPU time finding finished pieces. Each look runs the voice detector only over the audio that is new since the last look.
- `sampled`: of the run's decodes, those that fell back to sampling, where the backend says (faster-whisper's segments carry their temperature; whisper.cpp's do not, and at a beam size above 1 its beam search draws at random in every decode). Under `--decoding deterministic` any sampled decode is a fail.
- `retries`: Sayso's own repeat retry (a second decode at temperature 0.4). whisper.cpp's own temperature fallback inside one decode (`temperature_inc`) is not visible from Python, so it is not measured.

Known going in: pywhispercpp 1.5.1 lets go of the GIL during the decode (`whisper_full`). The compiled module shows that it does not during `whisper_pcm_to_mel` and `whisper_lang_auto_detect`. `auto_detect_language` runs both, and key-up uses it to find each chunk's language with `stt.chunk_language = "auto"`. So the background thread never calls it. It asks `whisper_full` for the language alone instead (its `detect_language` parameter: the mel step, one encoder pass and the language step, no decode, the GIL released), decodes the piece in the language whisper.cpp ranks first when that is Hindi or English, and as Hindi otherwise. Key-up runs its vote on every chunk as today and uses a background piece only where it picks the piece's language; where whisper.cpp ranks Hindi or English first, it does. Measured on a CPU-only test machine (whisper.cpp large-v3-turbo q5_0, 8 threads) on 17 pieces of real joined speech and 4 of public English speech: every piece got a language, and on all 18 where it was Hindi or English it was the language key-up's vote gave (the other 3 came out Urdu first, and key-up voted Hindi on each); the ticker was at worst 2.1 ms late during the detection, against 4.6 s during `auto_detect_language`; a decode after a detection gave the same text as without it on all 21; the detection took about 4.6 s whatever the piece's length (7 to 25 s), about 0.9 times a decode. whisper.cpp does not ask the abort callback during the detection, so a detection that is no longer needed ends after its encoder pass, as fast as a decode told to stop at once, and the piece is then not decoded. Every decode sends `detect_language` off again, as pywhispercpp keeps each parameter a call sets. whisper.cpp logs the language it found, one line to stderr per background piece; no text. faster-whisper's `detect_language` releases the GIL (measured on the CPU: the ticker no later during it than during a decode), so there the background takes key-up's own vote. A background decode that can no longer be used (Esc, or key-up has no use for it) is cut short through whisper.cpp's abort callback, after the encoder pass or decoder step it is in; each ask takes the GIL for a moment, which the stall check covers. Loading the voice detector holds the GIL as well, so the background starts nothing until the start-up warm-up (`chunking.warm_voice_detection`) or a first voice detection has loaded it. After a pywhispercpp upgrade, run the check again.

Transcribe Again finds the language of a piece in the same way first, and for the same reason: a press of the key must not wait for an encoder pass. Hindi or English on top wins key-up's vote too. Urdu on top counts as Hindi, as the vote said on each of the 3 pieces above. In two rare cases it needs the exact figures, and a press can wait for one encoder pass: with another language on top, or when that first step failed, it takes the vote itself (`_detect_hi_or_en` in `src/sayso/stt/whispercpp.py`), and a short clip that came out as Devanagari gibberish is checked before it is read again in English (`_english_retry`).

## Where the work is

- **The backlog is the [GitHub issues](https://github.com/syahi-labs/sayso/issues).** Bugs, guard gaps, wrong words and ideas all go there. A new contributor starts from an open issue; the `good first issue` label marks small, self-contained ones.
- **Release blockers** are issues mentioned in the release PR or the release-tracking issue.
- **Known limits** that are accepted for now are written down in docs/clean-up.md (the limits of the clean-up levels), docs/developers.md (the stock-phrase guard's known gap), PRIVACY.md and, in short, README.md. A change that closes one updates those files.
- When you find a problem outside the scope of your PR, open an issue for it instead of widening the PR.
