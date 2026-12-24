# Operations runbook, the vote loop

<!-- agent-hint
covers: the vote loop, the scheduled workflows, discard audits, replay, alarms, sample-set manifests, pin audit, your own fork
source: .github/workflows, .github/actions/notify-failure, arena/cli.py, arena/fraud.py, registry/audit.py
generated: no
verify: python3 docs/check_examples.py
see: rating.md, methodology.md, faq.md
-->

This is the maintainer's guide to a running arena: how a vote goes from the
site into a leaderboard, when each scheduled job runs, how to confirm that a
vote counted, how to audit the discarded votes, and how to replay the arena
from the public record.

[Methodology](methodology.md) tells why the rules exist and
[Specification](SPECIFICATION.md) states them.

## The loop, end to end

1. **Casting a vote.** A voter opens the site, picks a blind battle and
   selects A, B, Tie or Both wrong. The page opens a pre-filled GitHub issue
   from the issue form `.github/ISSUE_TEMPLATE/vote.yml`. The form adds the
   `vote` label. The title is exactly `vote|<battle_id>|<a|b|tie|both_wrong>`.
   The voter submits it without a change to the title. An optional comment
   field takes notes about the battle. No code reads it.
2. **Hourly tally.** `.github/workflows/tally.yml` runs at minute 17 of every
   hour, and on a manual dispatch. It lists every issue with the `vote` label,
   open and closed, and appends each one that the vote record (`votes.jsonl`)
   does not hold. It then replays the whole record on top of the rating seed.
   The replay keeps one vote per author and battle, in issue-number order, and
   applies the [fraud rules](methodology.md#vote-fraud-and-dedup-resistance).
   It writes `leaderboard-<group>-<lang>.json`, `vote-audit.json` and
   `patch-notes.json` under `frontend-static/public/data/`. It comments on
   each open recorded issue, adds the `processed` label and closes it. The
   workflow then writes `index.json`, commits and pushes to `dev`
   (`[skip ci]`).
3. **Daily assemble.** `.github/workflows/assemble.yml` runs at 03:00 UTC, and
   on a manual dispatch with an optional `max_battles` (200 by default). One
   job per modality reads the published predictions and builds the battle
   pools, the benchmark boards and the rating seeds. A final job removes files
   that the registry does not produce, replays the vote record over the new
   seeds, exports the fighter list, the index and the evidence file, and makes
   one commit. A battle id is a hash of the battle group, dataset, language,
   sample and fighter pair, so it stays the same across assemble runs. The
   pool is capped, so a run can leave a battle out. A vote on it that `tally`
   has not recorded is then discarded as `battle_not_in_pool`.
4. **Pages deploy.** `.github/workflows/pages.yml` starts when an assemble or
   tally run ends. It builds the site from the committed data and publishes it
   to GitHub Pages.

## Verifying a vote

Use what you can see:

- **The issue.** A processed vote issue is closed and has the `processed`
  label. The comment says that the vote counted, that it did not count (with
  the reason), that the title is not valid, or that it is a duplicate of an
  earlier vote on the same battle. An open issue with only the `vote` label
  waits for the next tally run.
- **The commit.** `git log --oneline -- frontend-static/public/data/` on `dev`
  shows one `chore(data): update leaderboards from vote tally` commit for each
  tally run that changed a data file. A run that changes nothing makes no
  commit.
- **The vote count.** Open `leaderboard-<group>-<lang>.json` for the battle
  and read `human_vote_count`.
- **Patch notes.** `patch-notes.json` compares each board with the board that
  was on disk before the run.

## Auditing discards

Each `assemble` and `tally` run writes `vote-audit.json` again. It is not an
append-only log. It holds:

- `counted`: the number of votes that moved a rating.
- `discarded`: every discard except an invalid title and a repeat vote on the
  same battle, as `issue_number`, `author`, `battle_id` and `reason`. The
  reasons are `daily_vote_cap_exceeded`, `account_too_new`,
  `battle_not_in_pool`, `competitor_retired` and `duplicate_record`.
- `downweighted`: every vote with a reduced weight (the one-sided voter rule,
  weight 0.5). These votes count.

The issue of a discarded vote stays in the repository, closed and labelled.

## Replaying the arena from public data

Anybody can reproduce the standings from the public repository. Push access is
not necessary:

```bash
uv pip install -e ".[hf]"
python -m arena.cli assemble --predictions <HF prediction repo ids>
python -m arena.cli tally --repo <owner>/<repo>
```

`--repo` is by default the value of `GITHUB_REPOSITORY`. With an empty value,
`tally` records nothing and replays the committed record. With
`--keep-issues-open`, it records as usual and writes nothing back to GitHub.
The next run without that flag comments on and closes every recorded issue
that is still open.

`tally` asks the GitHub API for the account age of an author one time, and
keeps it in `voter-age-cache.json`. The replay reads only committed files, so
the same data directory gives the same leaderboards.

## Replay proof

`.github/workflows/replay-proof.yml` runs `verify-replay` after each successful
`assemble` or `tally` run, on each push to `dev` that does not change
`arena/metrics.py`, `arena/assembler.py` or `arena/cli.py`, and once a day. The
command replays
`votes.jsonl` through the function that `tally` and `assemble` use, and
compares the result with every `leaderboard-<group>-<lang>.json` and with
`vote-audit.json`. It ignores `generated_at`. It reads no network. Exit code 0
means that every published board follows from the record.

```bash
python -m arena.cli verify-replay --data-dir frontend-static/public/data
# against a copy of the record:
python -m arena.cli verify-replay --data-dir frontend-static/public/data \
    --votes-file vote-record-snapshot.jsonl
```

A line of the record that does not parse stops `tally` and `verify-replay`
with the file and the line number. A board with counted votes and no published
file is a mismatch. The published files are derived data. When a code change
makes them differ from a replay, delete them and build them again with
`assemble` and `tally`.

## Alarms

Five workflows report their own failures: `assemble.yml`, `tally.yml`,
`replay-proof.yml`, `pages.yml` and `publish-sample-sets.yml`.
Each one opens an issue with the `ci-failure` label and the title
`CI: <workflow name> failing` when a run fails, through
`.github/actions/notify-failure`. The next good run of the same workflow
closes it. Read the log of the linked run and fix the cause.

A run can also stay green while its data is wrong. These warnings show that:

- `replay-proof.yml` warns when the replay counts zero human votes. The proof
  then shows only that the seeds replay, not that a vote reaches a
  leaderboard. Check the recent `tally.yml` runs and `counted` in
  `vote-audit.json`.
- `assemble.yml` warns for each board in `boards_without_ranked_fighters` of
  `assemble-summary.json`. Read the `unranked_reason` of its entries.
- It warns for each board in `boards_without_negatives`. This is a wake word
  board with no negative clips, so it cannot measure false accepts. Point the
  dataset at negative pools with `negatives_dataset_ids`, and run the fighters
  again.
- It warns for each board in `boards_unmanaged_on_error`. The fetch or the
  parse of the sample-set manifest failed, so the board was scored without it.
  A manifest that was never published does not raise this alarm.
- It warns when `rows_dropped_off_revision` is not zero. Those rows were made
  against another revision than the registry pins.

## Sample-set manifests

The `sample_policy` of a dataset selects a fixed set of rows.
`.github/workflows/publish-sample-sets.yml` runs each Sunday, and on a manual
dispatch with an optional dataset id pattern. It runs
`python -m runner.publish_sample_set --upload --skip-existing`, which
publishes `sample_sets/<ll_RR>.json` to the prediction repo of each
`role: eval` dataset with a policy. The job needs the `HF_TOKEN` secret.

`assemble` downloads the manifest and filters every fighter's rows to it
before it scores a board. A dataset with a policy and no manifest gets a board
over all rows, with `sample_set: "unmanaged"` and no coverage value. Check the
latest run of the workflow for that dataset.

## Pinned revision audit

This command compares the pinned 40-character Hugging Face commits of the
registry with the refs of the remote repositories:

```bash
python -m arena.cli audit-registry --registry registry
```

It needs the `hf` extra. It prints each tag and branch head that names another
commit than the pin. It changes no file. Branch and tag pins are not checked.
A person decides whether to move a pin.

## Run your own arena

1. Fork the repository. Enable Actions. Set Settings, Pages, Source to
   "GitHub Actions". The deploy job runs only for a public repository.
2. Point each dataset file in `registry/datasets/` at your prediction repo
   with its `predictions_hf` field. Pass `--hf-owner` to a benchmark script to
   upload to your own account. Set the repository variables `ASTRO_SITE` and
   `ASTRO_BASE` to your Pages URL.
3. Add your fighters and datasets as JSON files in `registry/`, add a
   benchmark script in `benchmarks/`, and publish the predictions.
4. Run the "Assemble battles" workflow.

## Troubleshooting

- **A vote issue closes with "does not match the vote title format".** The
  title was changed, or it was written by hand. It must be exactly
  `vote|<battle_id>|<a|b|tie|both_wrong>`.
- **A vote does not count with `battle_not_in_pool`.** The battle id was in no
  battle pool when the tally first saw the issue. A browser tab that was open
  across an assemble run can hold such an id. Reload the site and vote again.
- **A tally run is green and no leaderboard changed.** Read `discarded` in
  `vote-audit.json`, and the comment on the issue. An issue with an invalid
  title and a repeat vote of the same voter on the same battle are not in
  `discarded`. An open issue whose author's account age could not be fetched
  waits for the next run.
- **Two tally runs over the same record give different leaderboards.** This is
  a defect. Compare `vote-audit.json`, the `elo-seed-*.json` files and
  `voter-age-cache.json` of both runs, then read `replay_boards` in
  `arena/cli.py` and `arena/fraud.py`.
- **Votes fail after an assemble run.** A battle id changes only when its
  battle group, dataset, language, sample or fighter pair changes. Check
  whether a prediction file was replaced with other samples, or whether the
  capped pool left the battle out.

---
[← Runner](runner.md) · [Home](index.md) · [Specification →](SPECIFICATION.md)
