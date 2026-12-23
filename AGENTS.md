# ovos-plugin-arena

A benchmark and blind A/B voting arena for OVOS plugins with no server.
Registry JSON files declare fighters and datasets, benchmark scripts publish
prediction rows to Hugging Face, GitHub Actions commit boards and ladders as
JSON, a static Astro site shows them, and votes are GitHub issues. See
`docs/architecture.md` and `docs/SPECIFICATION.md`.

## Map

| Path | Content |
|---|---|
| `arena/` | assembler, metrics, rating, fraud rules, CLI (`cli.py`), models. It never imports `runner`. |
| `registry/` | `competitors/`, `datasets/`, schemas and loaders |
| `benchmarks/` | one script per dataset or dataset family |
| `runner/` | plugin adapters, `intent_bench.py`, `media_bench.py`, `autorun.py`, the STT queue daemon |
| `scripts/` | generators for fighters, datasets, the registry and dataset pages, the stream corpus |
| `frontend-static/` | Astro site. `public/data/` is generated and committed by the workflows. |
| `.github/workflows/` | `assemble`, `tally`, `replay-proof`, `pages`, `publish-sample-sets`, `unit_tests` |

## Setup

```bash
uv venv
source .venv/bin/activate
uv pip install --prerelease=allow -e ".[test,audio,hf,lint]"
```

## Test and lint

The commands of `.github/workflows/unit_tests.yml`:

```bash
python -m arena.cli validate-registry --registry registry
python -m pytest tests/
ruff check .
mypy arena registry
```

The site check of the same workflow:

```bash
cd frontend-static
npm ci
npm run build
npx playwright install --with-deps chromium
npm run ui-check
```

## Rules that a test or a workflow enforces

- `docs/registry.md` and `docs/datasets.md` are generated. Run
  `python scripts/gen_registry_doc.py` or `python scripts/gen_datasets_doc.py`
  after a schema or dataset change (`tests/test_registry_doc.py`,
  `tests/test_datasets_doc.py`).
- Each `R<n>` requirement of `docs/SPECIFICATION.md` is cited in the code, and
  each citation has a definition (`tests/test_spec_coverage.py`).
- `docs/add-a-fighter.md` has two or more `json` blocks, and each one is a
  valid fighter (`tests/test_add_a_fighter_guide.py`).
- `ENGINE_REGISTRY` in `runner/intent_pipeline.py` and `ENGINE_TRAITS` in
  `registry/schemas.py` name the same engines (`tests/test_intent_pipeline.py`).
- `arena/` works with `runner` absent (`tests/test_arena_runner_boundary.py`).
- Every registry league is wired into the site (`tests/test_league_parity.py`).
- Published ladders replay from the vote record
  (`.github/workflows/replay-proof.yml`).

`docs/check_examples.py` compares the pages with the code. Run it after a
change of a flag, a constant or a path.

## Constraints

- A battle id is a content hash. Open votes refer to it across assemble runs.
- Ratings replay byte for byte: iterate in sorted order.
- Do not edit `frontend-static/public/data/` by hand. Use `arena.cli`.
- The vote issue form applies the `vote` label. GitHub ignores `labels=` in a
  URL for a user without write access.
- Work goes to `dev`. `master` is the stable branch.
- Never edit `arena/version.py`.
