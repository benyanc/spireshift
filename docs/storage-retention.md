# Artifact retention

`spireshift.storage_retention` keeps `artifacts/` from growing without bound. It works on
folders by label, not by run script, so new runners are covered without remembering to
clean up. Labels live in `configs/storage/retention-v1.toml`.

| Label | Effect |
| --- | --- |
| `active` | Never touched (running or resumable work) |
| `frozen` | Never touched (game, runtime, tooling, original models, these records) |
| `keep` | Reviewed and kept; duplicate source copies may be shared |
| `finished` | Per-game `*.jsonl.gz` records of sealed win/loss games are deleted |
| none | Listed for review in every plan and never pruned |

What `finished` deletes: only `*.jsonl.gz` files inside a `chunks/<game>` folder whose
`done.json` records a `win` or `loss`, at least 48 hours old. Model files and full Adam
state, reports, seals, `done.json` results, diagnostics and every failed, capped or unsealed
attempt stay in full. Re-auditing such a study game by game is no longer possible; its
saved results and seals remain.

## Entity-learning runs

`artifacts/entity-learning` is labelled `active`, so the study rule above never touches it.
A separate rule trims old versions automatically. The newest `main-vN` run and the run it
continued from (its `progress.json` `continued_from`) are kept in full, with their
`control-vN` checks and anything newer. Every older `main-*`/`control-*` version keeps
`progress.json`, `train.log`, choice and test logs, sources, `trainer-state.pt` (model and
Adam), the best and the last tested EMA players, and every failed or unclean game record.
Deleted: the other round weights, `critic-history/*.pkl`, and the sample game records a
plan keeps for fight logs (`kept_records`/`kept_test_records`, clean exit, not listed as
failed). A run with any file changed in the last `min_age_hours` is skipped.
`[entity_runs]` in the policy lists extra files to keep (`keep_files`) and can also delete
old trainer states (`delete_trainer_states`, off: those runs could no longer be resumed).

Duplicate files under any `source-at-launch` folder (outside `active`/`frozen`) are
replaced by APFS clones of one copy. Paths and bytes are unchanged and still verify; the
space is shared.

## Lineage record

Current model loaders still check earlier study folders and files. `lineage-capture` loads
the current model exactly as the fight curriculum does and records every artifact file it
opens and every folder it lists, with SHA-256 fingerprints, in
`artifacts/maintenance/retention/lineage-v1.json`. The entity-learning trainer's start and round-end checks are captured the same way (lineage `entity-learning-v1`). Pruning never deletes those files and
refuses to run if any of them changed. Folders are never removed. Add new model lineages
to `LINEAGES` in the module and capture again.

## Commands

```bash
.venv/bin/python -B -m spireshift.storage_retention lineage-capture
.venv/bin/python -B -m spireshift.storage_retention plan
.venv/bin/python -B -m spireshift.storage_retention apply PLAN_ID
.venv/bin/python -B -m spireshift.storage_retention label FOLDER finished
.venv/bin/python -B -m spireshift.storage_retention install
.venv/bin/python -B -m spireshift.storage_retention status
```

`plan` is a read-only dry run that saves the exact deletion list. `apply` deletes only that
list after rechecking each file's size and modification time, label, seal and the lineage
record, then shares duplicate source copies. Receipts are kept under
`artifacts/maintenance/retention/receipts`.

## Prevention

- `install` adds a startup guard to the project's virtual environment (a `.pth` hook, no
  pinned project file changes). Any `python -m spireshift.<module>` or `scripts/*.py` run
  refuses to start below the 30 GiB floor. Storage tools, tests, linters and
  multiprocessing workers are exempt. `SPIRESHIFT_ALLOW_LOW_DISK=1` overrides once.
- `install` also loads a daily LaunchAgent (`com.spireshift.storage-retention`, 11:30,
  low-priority disk). The sweep repairs the guard if a reinstall removed it, verifies the lineage
  record, plans and applies cleanup of `finished` folders and old entity-learning versions, shares
  new duplicate source copies, and posts a macOS notification when it frees at least 1 GiB,
  finds unlabelled folders over 1 GiB or sees low space.
- Label each new study when it is assessed. Unlabelled folders are reported, never deleted.

To stop the daily job: `launchctl bootout "gui/$(id -u)/com.spireshift.storage-retention"`.
The older `storage_maintenance` scratch/legacy tool is separate and unchanged.
