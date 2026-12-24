# Testing the arena locally

<!-- agent-hint
covers: install, unit tests, registry check, a smoke benchmark, local assemble, replay check and frontend preview
source: pyproject.toml, benchmarks/intent_snips.py, runner/intent_bench.py, runner/media_bench.py, arena/cli.py, frontend-static/package.json
generated: no
verify: python3 docs/check_examples.py
see: benchmarks.md, operations.md
-->

This page runs each part of the arena on your own machine: the unit tests, a
smoke benchmark, the assembler, the replay check and the site. Each section
says what the command proves.

[Benchmarks](benchmarks.md) gives the scripts per modality,
[Runner](runner.md) the long-running runners, and [Operations](operations.md)
the vote loop.

## 1. Environment

The project uses [uv](https://docs.astral.sh/uv/). Some dependencies are
pinned to prerelease versions, so the install allows prereleases:

```bash
uv venv
source .venv/bin/activate
uv pip install --prerelease=allow -e ".[test,audio,hf]"
```

| Extra | Needed for |
|---|---|
| `test` | `pytest` and the libraries that the tests import |
| `audio` | the STT, wake word, TTS and VAD benchmarks (`soundfile`, `onnx-asr`, `scipy`, `av`, `speechonnxmetrics`), and the OVOS packages that the intent benchmarks use (`ovos-core`, `ovos-padatious`, `ovos-spec-tools`) |
| `hf` | everything that talks to Hugging Face: `assemble`, `--upload` |
| `lint` | `ruff` and `mypy` |

## 2. Unit tests

```bash
python -m pytest tests/ -q
```

The tests cover the library (`arena/`), the registry loaders and the benchmark
engines (`runner/`). Exit code 0 means that they pass.

## 3. Registry check

```bash
python -m arena.cli validate-registry --registry registry
```

This checks every fighter and dataset file against the schema. The
`validate_registry` job of `unit_tests.yml` runs the same command. A clean
registry logs `Registry OK` and exits 0. [Add a fighter](add-a-fighter.md)
shows a fighter file.

## 4. A smoke benchmark

Each benchmark script takes `--competitors`, `--langs` and `--max-samples`, so
you can run a small slice. [Benchmarks](benchmarks.md) lists all flags.

```bash
python benchmarks/intent_snips.py --competitors padatious-medium --max-samples 5
```

The command loads the fighter from the registry, downloads the SNIPS test and
training sets, trains the plugin and writes prediction rows. It publishes
nothing without `--upload`. The rows go to
`predictions/snips/intent_template/en-US/padatious-medium.jsonl`. The folder
`intent_template` names the training data that the run used, not the league.
`predictions/` is in `.gitignore`.

A second run of the same command logs `padatious-medium/en-US: already
complete` and writes no row.

## 5. Assemble boards locally

`assemble` takes a local predictions folder in place of a Hugging Face repo
id. The folder must hold the `<lang-REGION>/<fighter>.jsonl` files directly.
For an intent script that is `predictions/<dataset>/<store>`. For an audio
script it is `predictions/<dataset>/<modality>/predictions`.

```bash
python -m arena.cli assemble \
    --predictions predictions/snips/intent_template \
    --modality intent_online \
    --output /tmp/arena-assemble-test
```

For an STT run:

```bash
python benchmarks/stt_minds14.py --dataset minds14-en-US --max-samples 5
python -m arena.cli assemble \
    --predictions predictions/minds14-en-US/stt/predictions \
    --modality stt \
    --output /tmp/arena-assemble-test
```

This publishes nothing and leaves the committed data as it is. Five rows are
under the 30 that a board needs (`MIN_BOARD_SAMPLES`). The entry is unranked
with the reason `too_few_samples`, and the run writes no battle pool and no
rating seed. To see battles, give a folder or Hugging Face repo ids that hold
two or more fighters with 30 or more rows each.

## 6. Replay check

`verify-replay` builds each leaderboard again from the vote record and the
rating seeds, and compares it with the file on disk. It uses no network. See
[Replay proof](operations.md#replay-proof).

```bash
python -m arena.cli verify-replay --data-dir /tmp/arena-assemble-test
python -m arena.cli verify-replay --data-dir frontend-static/public/data
```

Exit code 0 means that every published board matches. A scratch folder with no
seed has no board to compare. For a mismatch, see
[Troubleshooting](operations.md#troubleshooting).

## 7. Preview the site

The site reads `frontend-static/public/data/*.json`, the files that `assemble`
and `tally` write. To show other data, write it into that folder before you
build.

```bash
cd frontend-static
npm ci
npm run build      # writes dist/
npm run preview    # serves dist/
```

`npm run dev` serves the site and rebuilds a page when you change its source.
Open `http://localhost:4321/ovos-plugin-arena/`. Stop the server with Ctrl-C.

## Where the data files are

| Path | Content |
|---|---|
| `registry/competitors/<modality>/*.json` | fighter definitions |
| `registry/datasets/<modality>/*.json` | dataset definitions |
| `predictions/` (local, not committed) | benchmark rows before assembly |
| `frontend-static/public/data/` | committed boards, battle pools, seeds, leaderboards, audit and index files |
| `frontend-static/dist/` | the built site (not committed) |

## Resume behaviour

- A benchmark script skips the `sample_id`s that the output file of a fighter
  and language already holds. It loads a plugin only when a language has work
  left ([Benchmarks](benchmarks.md)).
- `assemble` is safe to run again. A battle id is a hash of the battle group,
  dataset, language, sample and fighter pair.
- `tally` appends each vote issue that the record does not hold, then replays
  the whole record. It writes `vote-audit.json` again each time
  ([Auditing discards](operations.md#auditing-discards)).

---
[← Benchmarks](benchmarks.md) · [Home](index.md) · [Add a fighter →](add-a-fighter.md)
