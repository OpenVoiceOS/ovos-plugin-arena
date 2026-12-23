# Reproduce a leaderboard row

<!-- agent-hint
covers: how to check one published row: install, run a capped benchmark, assemble a local board and compare
source: benchmarks/intent_snips.py, benchmarks/stt_minds14.py, runner/media_bench.py, arena/cli.py, arena/metrics.py
generated: no
verify: python3 docs/check_examples.py
see: benchmarks.md, predictions.md
-->

Every number on a benchmark board comes from a plugin run offline against a
dataset, published as raw prediction rows on Hugging Face. You can check a row:
install the plugin, run the same benchmark script on a small sample, and
compare your interval with the published one.

This page does two cases: an intent fighter (`padatious-medium`, on the CPU)
and an STT fighter (`onnx-asr-parakeet-tdt-ctc-110m`, an ONNX model).

## 1. Install

From a clone of the repository:

```bash
uv venv
source .venv/bin/activate
uv pip install --prerelease=allow -e ".[hf,audio]"
```

`--prerelease=allow` is necessary because some dependencies are pinned to
prerelease versions. The `audio` extra holds `ovos-padatious` and
`ovos-stt-plugin-onnx-asr`, which the two fighters use.

## 2. Run the intent fighter

```bash
python benchmarks/intent_snips.py --competitors padatious-medium --max-samples 5
```

This trains `padatious-medium`, runs it on 5 English SNIPS utterances and
writes the rows to
`predictions/snips/intent_template/en-US/padatious-medium.jsonl`.

## 3. Run the STT fighter

```bash
python benchmarks/stt_minds14.py --dataset minds14-en-US \
    --competitors onnx-asr-parakeet-tdt-ctc-110m --max-samples 20
```

The first run downloads the model. The run transcribes 20 MInDS-14 clips and
writes the rows to
`predictions/minds14-en-US/stt/predictions/en-US/onnx-asr-parakeet-tdt-ctc-110m.jsonl`.

## 4. Turn the rows into a board

`assemble` needs the folder that directly holds the `<lang>/` folders. That
folder is `predictions/<dataset>/<store>` for an intent script and
`predictions/<dataset>/<modality>/predictions` for an audio script.

```bash
python -m arena.cli assemble \
    --predictions predictions/snips/intent_template \
    --modality intent_online --output /tmp/arena-assemble-intent

python -m arena.cli assemble \
    --predictions predictions/minds14-en-US/stt/predictions \
    --modality stt --output /tmp/arena-assemble-stt
```

A local folder with no rows makes `assemble` log `nothing to assemble` and
exit with code 1.

Each command writes `benchmark-<modality>-<dataset>-<lang>.json`, in the shape
of the committed files under `frontend-static/public/data/`. Your entry has
fewer than 30 rows, so it is unranked with the reason `too_few_samples`. Its
`metrics` block holds the values all the same. For the intent case, read
`metrics.accuracy`. For STT, read `metrics.wer_mean`. Read also
`primary_metric_ci_lower` and `primary_metric_ci_upper`, the confidence
interval of the primary metric.

## 5. Compare with the published row

Print the published entry with the same `competitor_id`:

```bash
jq '.entries[] | select(.competitor_id == "padatious-medium")
    | {samples, metrics, primary_metric_ci_lower, primary_metric_ci_upper}' \
    frontend-static/public/data/benchmark-intent_online-snips-en-US.json
```

```bash
jq '.entries[] | select(.competitor_id == "onnx-asr-parakeet-tdt-ctc-110m")
    | {samples, metrics, primary_metric_ci_lower, primary_metric_ci_upper}' \
    frontend-static/public/data/benchmark-stt-minds14-en-US-en-US.json
```

A small run has a wide interval. The two results agree when the intervals
overlap. A small run is not an independent measurement of the true score.

To compare the prediction rows themselves, download the file of your fighter.
The `predictions_revisions` field of the board file pins the commit that the
published numbers come from:

```python
from huggingface_hub import hf_hub_download

path = hf_hub_download(
    repo_id="OpenVoiceOS/ovos-intent-template-bench-snips",
    repo_type="dataset",
    revision="<the predictions_revisions value of this repo>",
    filename="predictions/en-US/padatious-medium.jsonl",
)
print(path)
```

This downloads one file, not the whole dataset repo.

## Caveats

- **Sample cap.** `--max-samples` trades statistical power for speed. A larger
  cap gives a narrower interval.
- **Nondeterminism.** A fighter with a learned or a random part can write
  different rows in two runs.
- **Model download.** The first run of an STT fighter downloads and caches its
  model. Later runs use the cache.

---
[← Datasets](datasets.md) · [Home](index.md) · [Benchmarks →](benchmarks.md)
