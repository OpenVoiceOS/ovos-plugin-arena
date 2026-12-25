# Prediction runners

<!-- agent-hint
covers: the STT queue daemon, the sample policy and its manifests, the queue generator and the fleet runner
source: runner/daemon.py, runner/plugin_runner.py, runner/queue_config.py, runner/publish.py, runner/queue_tools.py, runner/publish_sample_set.py, runner/autorun.py
generated: no
verify: python3 docs/check_examples.py
see: benchmarks.md, predictions.md
-->

This page covers two runners.

- The **queue daemon** (`python -m runner`) transcribes the (plugin, dataset)
  jobs of a queue file, one job at a time, and uploads the rows. It runs STT
  jobs only. It works through the queue, sleeps and starts again.
- The **fleet runner** (`python -m runner.autorun`,
  [below](#autonomous-mode-fleet-wide-registry-driven)) reads the registry in
  place of a queue file. It covers the STT, wake word, TTS and VAD leagues.

---

## The queue daemon

### Install and start

Run the daemon from a clone of the repository. Install the arena, `pyyaml` and
each STT plugin that the queue names. The `audio` extra holds
`ovos-stt-plugin-onnx-asr`:

```bash
uv venv
source .venv/bin/activate
uv pip install --prerelease=allow -e ".[hf,audio]" pyyaml
```

`--prerelease=allow` is necessary because some dependencies are pinned to
prerelease versions.

```bash
export HF_TOKEN=<a token with write access to the prediction repos>
python -m runner --queue /path/to/queue.yaml --base-dir /path/to/workdir
```

| Flag | Default | Meaning |
|---|---|---|
| `--queue` | `runner/queue.yaml` | The queue file. |
| `--base-dir` | `/tmp/arena-runner` | The folder for manifests, output and `runner.log`. |
| `--timeout` | 60 | Seconds per sample. A sample that passes it is marked done and gets no row. |
| `--sleep` | 300 | Seconds between two passes over the queue. |
| `--ort-threads` | 1 | ORT and BLAS threads. |
| `--max-workers` | 12 | Accepted and ignored: jobs run one after the other. |
| `--no-publish` | off | Write local files only. |

The daemon reads the queue file again when its modification time changes.

### Jobs

A job names a registry fighter and a registry dataset:

```yaml
jobs:
  - competitor: onnx-asr-citrinet-512-pt
    dataset_ref: minds14-pt-PT
    lang: pt-PT
    hf_output_dataset: OpenVoiceOS/ovos-stt-bench-minds14-pt-PT
    max_samples: 0
```

`max_samples: 0` means every sample. After a job, the daemon uploads the whole
local file to `predictions/<lang>/<competitor_id>.jsonl` of
`hf_output_dataset`, and replaces the file there.

> [!WARNING]
> The daemon builds `sample_id` differently from the benchmark scripts. A
> daemon upload of a fighter replaces the rows that a benchmark script
> published for the same fighter and language.

A job can also give the plugin and the dataset inline, as the jobs of the
shipped `runner/queue.yaml` do:

```yaml
jobs:
  - plugin:
      plugin_name: ovos-stt-plugin-fasterwhisper
      model_name: small          # passed as config["model"] to the plugin
      lang: pt-PT
      extra_config:
        compute_type: int8
    dataset:
      hf_repo: PolyAI/minds14
      subset: pt-PT
      split: train
      ground_truth_key: transcription
      max_samples: 200
    hf_output_dataset: OpenVoiceOS/ovos-stt-bench-pt-PT
```

An inline job uploads its rows as new files at the root of the repo, named
`stt_<lang>_<plugin>_<model>_v2_<n>.jsonl`. `assemble` reads only the
`predictions/` layout, so these files reach no board. Use a job that names a
fighter for a board.

### Row schema

The daemon writes the prediction row of [Predictions](predictions.md). Its
rows carry `sample_id`, `dataset_id`, `lang`, `plugin_id`, `modality`,
`prediction`, `reference_text`, `confidence`, the performance columns and
`extras.model_id`. A job that names a fighter also writes `competitor_id`. For
a row with no `competitor_id`, `arena.predictions` finds the fighter by the
`alias` field (`registry.loaders.get_competitor_by_alias`).

`arena.predictions.parse_row` also reads the `STTRow` column layout
(`runner/schema.py`), and tags such a row `schema_version: 1`.

### Monitor

```bash
tail -f /path/to/workdir/runner.log
wc -l /path/to/workdir/output/*.jsonl
python3 -c "
import json, pathlib
for p in pathlib.Path('/path/to/workdir').glob('manifest_*.json'):
    d = json.loads(p.read_text())
    print(len(d['done_ids']), d['job_key'])
"
```

---

## Sampling policy

The registry decides how many rows a run draws per dataset and language. The
`sample_policy` (`max_samples`, `seed`) of a dataset file caps the row count
and pins a fixed subset. On a parquet corpus, the rows are shuffled with that
seed and cut to `max_samples`. On a wake word clip set, the cap applies to each
class. The positives and the listed negatives are picked at even steps through
the sorted file listing. The clips of a pooled spoken-word set are a seeded
shuffle of that set. Every fighter and every run thus draw the same rows. Large
corpora and the wake word clip sets carry a policy. A dataset without one is
read in full. [Datasets](datasets.md) shows the policy of every set.

For a smoke run, `--max-samples` of a benchmark script can make the cap
smaller. A larger value is cut to the policy cap.

### Publishing sample-set manifests

A `sample_policy` fixes which rows a run draws, and a board scores each
fighter over its own rows. Rows made with different caps would rank fighters
over different samples. `runner/publish_sample_set.py` prevents that: it
computes the selected sample ids from the source corpus and publishes them as
`sample_sets/<ll_RR>.json` in the prediction repo of the dataset. For a wake
word clip set, the manifest is the clip selection of a run, and `max_samples`
is the depth of each class.

```bash
python -m runner.publish_sample_set --upload
```

This runs every `role: eval` dataset with a `sample_policy`. `--modality` or a
`--dataset` glob selects a subset. Without `--upload`, it prints row counts
and writes nothing to Hugging Face.
`.github/workflows/publish-sample-sets.yml` runs it weekly with
`--upload --skip-existing`, and on request.

`arena.cli assemble` downloads the manifest of a dataset when one exists, and
limits the rows of every fighter, and the battles and ELO seed, to it. A
fighter whose rows cover less than 90% of the manifest is unranked. After a
change of a `sample_policy`, publish the manifest again. The next `assemble`
run uses the new ids.

Each dataset runs under its own time limit (`--timeout-secs`, default 15
minutes). A dataset that passes it is logged and skipped, and the run lists
every failure at the end. `--skip-existing` skips a dataset whose published
manifest has the same seed and cap.

---

## Generating a full-sweep queue

`runner/queue_tools.py` compares the registry (every fighter with every
compatible `role: eval` dataset) with the files on Hugging Face, and prints
queue jobs for the pairs that are missing or too short. It does not write
`runner/queue.yaml` and runs no benchmark.

A pair is missing when `predictions/<lang>/<competitor_id>.jsonl` does not
exist in the `predictions_hf` repo of the dataset, is empty, or has fewer rows
than `--min-rows` (default 1). The registry holds no dataset size, so this is
not a completeness check. A fighter with an empty `langs` list is compatible
with every language.

The tool can print jobs for wake word, TTS and VAD too, but the queue daemon
runs STT jobs only. Use `--modality stt` for the daemon:

```bash
# table of the missing pairs
python -m runner.queue_tools --dry-run --modality stt

# the queue file
python -m runner.queue_tools --modality stt --out /tmp/sweep-queue.yaml
```

The jobs are in breadth-first order: every fighter gets its first missing pair
before any fighter gets a second, and a fighter with fewer published pairs
goes first. Within a tier, engines with a low static weight go first (for
example `vosk` before `whisper`), and then datasets that already have more
fighters, so that a new row can make a battle. The weight is matched against
the fighter id without the engine prefix, so a large model in a light engine
is weighted by the model.

---

## Autonomous mode (fleet-wide, registry-driven)

`runner.autorun` runs until you stop it, across the STT, wake word, TTS and
VAD boards (the ones of `runner.media_bench`). It does not need a curated queue file: each sweep it
re-reads the registry, works out every eligible `(fighter, dataset, lang)`
pair, and round-robins across them: 10 new samples per pair, then the next
pair, forever. Add a fighter or dataset json to the registry and it joins
the rotation on the next sweep, no restart needed.

**Not covered**: the intent leagues and the `ww_stream` league. The intent
leagues run through the separate `runner.intent_bench` train and eval flow,
which has another row shape. `ww_stream` rows come from
`benchmarks/ww_stream.py`. Neither is in this
scheduler's modality list (`stt`, `wake_word`, `tts`, `vad`).

Start one instance per host. Pick the flags for that host's class:

```bash
# GPU host — heavyweight fighters only
python -m runner.autorun --modalities stt,tts --batch 10 --host-class auto

# CPU host — everything else (the default complement of --heavy)
python -m runner.autorun --modalities stt,tts,wake_word,vad --batch 10 --host-class auto

# Explicit split instead of auto-detection
python -m runner.autorun --modalities stt --batch 10 --heavy   # GPU box
python -m runner.autorun --modalities stt --batch 10 --light   # CPU box

# Narrow a host to a subset of fighters or languages
python -m runner.autorun --modalities stt --include 'vosk-*,fasterwhisper-*' \
    --exclude '*-large-*' --langs en-US,pt-PT --batch 10
```

`--host-class auto` (the default) reads `runner.perf.hw_fingerprint()`: a
box with a CUDA/onnxruntime GPU accelerator gets the heavyweight split,
everything else gets the light split. Pass `--heavy`/`--light` explicitly
to override.

**Heavy/light classification is a heuristic, not a verified parameter
count.** A fighter is "heavy" when any of: its registry `size` field is
`large` or above; its `competitor_id`/`plugin` string contains an `<N>b`
token (e.g. `2b`, `1.1b`, `2.5b`) for a param count `>= 1B`, which is how
`cohere-transcribe-2b` and similar fighters get caught even though nothing
enumerates them by name; or the string matches a small hardcoded list of
known heavy engine families (`speech-llm`, `whisper-large`, `canary`) for
names that don't carry an explicit param count (`whisper-large-v3-turbo`).
This is pattern-matching over a string, not a lookup against real model
metadata. It can misclassify a fighter whose name doesn't follow either
convention. To make that visible instead of silent, autorun logs every
distinct fighter's classification once at startup
(`classified <id> as heavy|light (registry size=...)`). Check that log on
a new host before trusting the `--heavy`/`--light` split, and fix a wrong
classification by setting the registry `size` field or filtering the
fighter explicitly with `--include`/`--exclude`.

### Round-robin, not drain-to-completion

Every pair gets one `--batch`-sized turn per sweep, then autorun moves to
the next pair. A slow fighter against a huge dataset never blocks the rest
from making progress. Round-robin alone guarantees every eligible pair
gets a turn each full sweep, but WHICH pair goes first still matters for a
sweep that gets interrupted (SIGTERM, a killed process) partway through,
so each sweep re-derives the same breadth-first tiering the queue
generator uses ("Generating a full-sweep queue", above) and works through
the lowest-coverage fighters first. The presence signal comes from one HF
file listing per prediction repo (`--no-seed` disables it. With no listing
available, a sweep keeps its natural enumeration order).

A pair is marked complete (and skipped from then on) only when a batch
returns fewer new rows than requested **and reports zero errors**. A short
batch alone is not proof of completion: `adapter.predict` can raise on
every remaining sample (a model crash, an OOM, a transient network blip)
and produce the exact same "wrote fewer rows than asked" shape as a
genuinely exhausted dataset. Conflating the two would silently and
permanently drop every sample after the failure point. A pair that keeps
returning all-error batches is NOT marked complete and NOT retried forever
either: after `--max-consecutive-error-batches` (default 5) all-error turns
in a row with no progress, autorun quarantines the fighter instead (see
below) so the pair stops burning cycles without ever being falsely counted
as done.

### Batch isolation and the load timeout

Each pair's batch, with the model load of the first time a
fighter is touched in that turn, runs in its own child process rather than
inside the long-lived autorun daemon. A slow or leaking model load
(onnxruntime, torch) is scoped to that one child: it never accumulates
memory across sweeps or leaves the daemon holding stale model state, and a
completed batch's process exits cleanly instead of relying on the plugin to
release everything it allocated.

The parent bounds how long it waits on a batch's child: past `--load-timeout`
(default 20 minutes) beyond any deadline slack already in play, the child is
treated as wedged and killed. It is typically stuck inside the model load,
which has no timeout of its own. A batch whose child times out, or whose
child process exits with an error, quarantines the fighter the same way any
other hard failure does (see below), so one bad load can't hang the fleet
indefinitely.

### Main-thread socket timeout

Model loads and batch predictions run inside a bounded child process (see
above), but a handful of network calls stay on the main thread outside
that boundary: seeding a shard from HF at the start of a pair, uploading a
finished shard, and the `iter_samples` scan `pair_is_complete` uses to
check whether a pair is already done. `--socket-timeout-secs` (default
120, 0 disables) sets a process-wide `socket.setdefaulttimeout()` before
the daemon starts, bounding every C-level socket read/write on the main
thread. This is a per-operation timeout, not a total deadline for an
upload or download. A transfer that's still making progress keeps
resetting it and is never aborted mid-flight.

### Resume

Resume is layered, same as every other bench script:

- **Row-level**: each pair's local shard
  (`<output-dir>/<dataset_id>/<modality>/predictions/<lang>/<competitor_id>.jsonl`)
  is the same file `run_competitor_lang` uses everywhere else. The
  `sample_id` values are those of the benchmark scripts, so a killed
  process resumes mid-dataset by re-reading `done_samples()` from that file,
  no recomputation.
- **Cross-host**: the first time a pair is touched, if there's no local
  shard yet, autorun downloads the already-published HF shard first
  (`predictions/<lang>/<competitor_id>.jsonl` in
  `<hf-owner>/ovos-<modality>-bench-<dataset_id>`, with `-` for each `_` of
  the modality) so one host never redoes samples another host in the fleet
  already published. Disable with `--no-seed`.
- **Pair/fighter state**: `<output-dir>/autorun_state.json` records which
  pairs are already complete and which fighters are quarantined (with their
  retry timers, see below), so a restart doesn't have to re-stream an
  already-finished dataset just to rediscover there's nothing left to do.

### Quarantine

A fighter whose plugin fails to load outright (missing deps, bad config,
…), or whose samples fail with `--max-consecutive-error-batches` all-error
batches in a row, is quarantined, but not forever. Each quarantine carries
an exponential backoff retry timer: 30 minutes after the first failure,
doubling on each subsequent failure (60min, 2h, 4h, …), capped at 24h. When
the timer expires the fighter is put back in rotation for one retry attempt
automatically. If it fails again the backoff doubles and the cycle repeats.
This is what lets a weeks-long daemon recover from a transient blip
(network hiccup fetching a model, a momentarily locked file) on its own
instead of a fighter being quarantined for the rest of the process's
lifetime after one bad attempt. Each quarantine event (initial failure or a
failed retry) is logged once, at the moment it happens. It is not replayed
every sweep while a fighter is still within its backoff window.

### Uploads

Batched, not per-10-row: a pair's shard is pushed to HF immediately when
that pair completes, and everything else still pending (dirty shards from
in-progress pairs) flushes on a timer, `--flush-every` minutes (default 15).
`--no-upload` writes local shards only.

### ctrl-C / SIGTERM

Both are caught: the current pair finishes, every dirty shard is flushed,
and `autorun_state.json` is saved before exit.

## Bounded runs (`--one-shot`)

The fleet runner is a long-lived process. For one bounded run,
for example from a laptop, `runner.autorun` has a `--one-shot` mode:

```bash
python -m runner.autorun --one-shot --light \
    --max-samples 1000 --time-budget-secs 1200 --max-attempts 10
```

Each run:

1. enumerates every eligible `(fighter, dataset, lang)` pair (same
   eligibility rules as forever-mode), restricts the candidate list to the
   lowest published-coverage tier (one HF file listing per prediction repo,
   the same presence signal as the queue generator and forever-mode's sweep
   ordering. `--no-seed` disables this and falls back to picking across
   every eligible pair), then **shuffles** what's left with a seeded RNG.
   `--seed` makes the shuffle (and so the pick) reproducible. Unset, it
   draws from entropy. Without the tier restriction, a fighter compatible
   with many datasets has more candidate pairs and so wins a uniform draw
   more often than a fighter still at zero predictions.
2. walks the shuffled list ONE candidate at a time and only THEN checks
   whether that one candidate is already complete (seeds its local shard
   from the published HF shard, compares sample ids already written
   against the eval set's sample ids, with no inference). This is a **lazy**
   draw: discovery cost is proportional to how many candidates were looked
   at before landing on a usable one, never to the full size of the
   registry. A check that fails to list the samples counts as incomplete.
3. scores new samples for the pair it landed on, until either
   `--max-samples` is written or `--time-budget-secs` of wall-clock
   elapses. **The budget covers the WHOLE call**, not just inference: it's
   counted from the very start, so it also pays for the discovery walk in
   step 2 (each completeness check is itself deadline-bounded) and the
   fighter's model load, which happens inside this step;
4. uploads the shard only when the pair is complete in this run: the batch
   wrote fewer rows than `--max-samples`, with no errors and before the
   deadline. A run that stops at `--max-samples` or at the time budget leaves
   its new rows in the local shard, and does not upload them. `--no-upload`
   turns all uploads off. Then, if more than 5 minutes of the time budget
   remain, the run draws another random pair and repeats. With no
   `--time-budget-secs`, exactly one pair runs;
5. prints a `one-shot: pair=... written=... errored=... elapsed=...s
   upload=...` summary line per pair run, plus a totals line, and always
   exits 0. Two other outcomes get their own DISTINCT summary line, never
   conflated with each other or with a normal run:
   - `one-shot: nothing to do — ...`: every candidate of the lowest-coverage
     tier was checked and is complete. Pairs of a higher tier can still have
     work. With `--no-seed`, or when the presence listing fails, the check
     covers every eligible pair whose fighter is not in quarantine;
   - `one-shot: discovery-bound, 0 pairs drawn, N candidate(s) probed —
     ran out of time-budget before finding a usable pair`: the deadline
     elapsed while still walking candidates (a slow completeness check on
     a huge dataset, or a very large registry with a short budget). This
     is NOT the same as "nothing to do": there might well be work left,
     the run simply never got to look at all of it.

**Resilience**: a fighter whose plugin package is not installed is left out
before the draw. The log line holds `fighter(s) skipped: plugin not installed`.
If the plugin of the chosen fighter fails to load (for example, a missing
system dependency such as `espeak-ng`), the pair's fighter is quarantined
exactly as in forever-mode and the shuffled walk continues onto the next
candidate instead, up to `--max-attempts` (default 3) real draws before that
round gives up.

**Filters**: `--include`/`--exclude` (competitor id globs) and `--datasets`
(dataset id globs) narrow the random pick to a subset instead of the full
pool, for example `--include 'vosk-*' --datasets 'minds14-*'` populates a
newly added fighter's or dataset's coverage.

---
[← Add a fighter](add-a-fighter.md) · [Home](index.md) · [Operations →](operations.md)
