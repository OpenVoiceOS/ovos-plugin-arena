# OVOS Plugin Arena

<!-- agent-hint
covers: what the arena is, the leagues, install from a clone, one quickstart, links into docs/
source: pyproject.toml, arena/models.py, arena/metrics.py, arena/cli.py, benchmarks/intent_snips.py
generated: no
verify: python3 docs/check_examples.py
see: docs/index.md, AGENTS.md
-->

The OVOS Plugin Arena answers one question: which
[OpenVoiceOS](https://github.com/OpenVoiceOS) plugin should I use? Benchmark
scripts rank plugins on labelled datasets. Voters compare two outputs without
the plugin names, and their votes move the ratings. The repository is the
arena. It has no server, no database and no accounts of its own.

Live site: [openvoiceos.github.io/ovos-plugin-arena](https://openvoiceos.github.io/ovos-plugin-arena)

![The Standings page: a rating ladder of OVOS plugins](docs/img/leaderboard-overview.png)

> [!WARNING]
> **Work in progress.** The tasks, datasets and fighter configurations are not
> final. Every leaderboard, rating and vote on the site and in the prediction
> datasets is placeholder data. At launch the results are computed again and
> the votes are reset.

## Leagues

A **fighter** is one plugin configuration that you can ship. It is one JSON
file in `registry/competitors/`.

| League | A fighter does this | Board ranks on |
|---|---|---|
| `intent_zero_shot`, `intent_online`, `intent_offline`, `intent_keyword` | Names the intent of an utterance, or none. | `generalization_accuracy` |
| `stt` | Transcribes a clip. | `wer_mean` |
| `tts` | Speaks a prompt. | `utmos` |
| `wake_word` | Decides if a clip holds the wake phrase. | `error_rate` |
| `ww_stream` | Stays silent on audio with no wake word. | `fa_per_hour` |
| `vad` | Decides if a clip holds speech. | `error_rate` |

## Install

Install from a clone. The `audio` and `test` extras need prerelease versions
of some OVOS packages, so the command allows prereleases.

```bash
git clone https://github.com/OpenVoiceOS/ovos-plugin-arena
cd ovos-plugin-arena
uv venv
source .venv/bin/activate
uv pip install --prerelease=allow -e ".[hf,audio]"
```

The arena does not install the plugins it measures, except the ones that an
extra names. Install the plugin of each fighter that you run.

## Quickstart

Run one intent fighter on five SNIPS utterances, then build a benchmark board
from the rows:

```bash
python -m arena.cli validate-registry
python benchmarks/intent_snips.py --competitors padatious-medium --max-samples 5
python -m arena.cli assemble --predictions predictions/snips/intent_template \
    --modality intent_online --output /tmp/arena-board
```

The first command checks every registry file. The second writes
`predictions/snips/intent_template/en-US/padatious-medium.jsonl`. The third
writes `benchmark-intent_online-snips-en-US.json` in `/tmp/arena-board`. Five
rows are under the 30 that a rank needs, so the entry is unranked.

## Documentation

| Read this | To |
|---|---|
| [Documentation index](docs/index.md) | Read a board and find every page. |
| [Add a fighter](docs/add-a-fighter.md) | Put your plugin on a board. |
| [Benchmarks](docs/benchmarks.md) | Run a benchmark script or notebook. |
| [Operations](docs/operations.md) | Run the vote loop, or your own arena. |
| [Specification](docs/SPECIFICATION.md) | Read the normative rules. |
| [OVOS technical manual: Plugin Arena](https://openvoiceos.github.io/beta-technical-manual/plugin-arena/) | See where the arena fits in OpenVoiceOS. |

## Credits and license

The license is Apache-2.0 ([LICENSE](LICENSE)).

Developed by [TigreGótico](https://tigregotico.pt) for
[OpenVoiceOS](https://openvoiceos.org).

[![NGI0 Commons Fund](./ngi.png)](https://nlnet.nl/project/OpenVoiceOS)

This project was funded through the [NGI0 Commons Fund](https://nlnet.nl/commonsfund),
a fund established by [NLnet](https://nlnet.nl) with financial support from the
European Commission's [Next Generation Internet](https://ngi.eu) programme, under
the aegis of [DG Communications Networks, Content and Technology](https://commission.europa.eu/about-european-commission/departments-and-executive-agencies/communications-networks-content-and-technology_en)
under grant agreement No [101135429](https://cordis.europa.eu/project/id/101135429).
