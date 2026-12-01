# Handoff: cloud session, 2026-11-30 → 12-01

A cloud Claude Code session worked on master while the local session was
unavailable. Everything below is committed to `master`, commits `a57f7c4`
to `8eb971f`. `git pull` first. Read [09_DATA_FLOW.md](09_DATA_FLOW.md)
too: it was written in this session and sets the rules the changes follow.

Work stays on `master` (the owner's decision: switching branches on the HPC
has caused problems).

## State of things

| | State |
|---|---|
| Round 7 queue | Built on the HPC (job 7657299) and pushed. 150 plants: 100 audit (50 Stage 1 seed-site accepts + 50 Stage 2 moves) + 35 uncertain + 15 random. Loaded in the review app. **Review in progress**: 8 audit plants done as of 2026-11-30 20:44 |
| Round 900 (viewer) | 12 verdicts: 10 from October (published), 2 new from 2026-11-30 (`29001009001`, `17000517001`), **not yet published** |
| ArcGIS Online | Both layers published by the owner from the work computer. **`review_app/data/agol_items.json` not yet committed**: commit it, or the next run publishes duplicates |
| ICIS export for ECHO | Script written and pushed; **not yet run on the HPC** |
| Master source columns | Code pushed; **one-time backfill not yet run** (see Next steps) |

## What changed, by commit

### `a57f7c4`: review queue for multi-source (`correction/scripts/10_build_review_queue.py`)
- **Bug fixed:** in multi mode `plant_summary.reported_ll_uuid` is the parcel
  of the site Stage 1 judged BEST (can be an ICIS / CWNS-geocode site). The
  review app showed it as "the reported location", so `reported_correct`
  would have been written to the master as "the CWNS coordinates are right"
  about another source's site. 10 now resets `reported_ll_uuid` to the CWNS
  point's own parcel (from 01f's seed match); the best site's parcel is kept
  as `stage1_best_ll_uuid`. No round was affected (round 7 is the first
  multi-mode round).
- The CWNS point's parcel is dropped from Stage 2 candidate lists (multi mode
  does not exclude it). It is on the map as the reported parcel; picking it as
  a candidate would have been recorded as a correction. 2,580 plants affected
  nationally.
- **Stage 1 seed-site accepts** (13's `stage1_accept_seed`, 2,297 moves) were
  `confirm_reported` tasks with no candidates, invisible to the audit. Now
  `candidate_pick`: rank 1 = the accepted site's parcel, then the plant's other
  Stage 1 sites; new column `site_task` = `site_pick` / `stage2_pick` /
  `confirm_reported`.
- **Audit is stratified** by `loc_basis` (stage1_site vs stage2),
  `--audit-stage2-share` (default 0.5; slurm `AUDITS2`). Weights
  (eligible / drawn) are written to `review_queue_round{N}_audit.csv`.
  Round 7 weights: stage1_site 45.7, stage2 14.9.
- Test: `correction/tests/test_review_queue_multi.py` (added to `run_all.sh`).
- No review-app changes were needed: site picks use the existing
  candidate_pick UI, audit blinding and master update.

### `e580de4`, `bf3331c`: viewer
- Same bug in the viewer: `rparcel` was 13's `reported_ll_uuid`. Now
  `cwns_point_ll_uuid` when present. 5,060 plants affected; none of the
  viewer verdicts (all made before the viewer switched to `output_multi`).
- **Saved verdicts show on the map at once** (`viewer/pending.py`). Any
  app.db verdict (viewer or review app; not holdout, not needs_info) the
  map's data does not reflect yet is drawn in a new legend group "Saved, not
  yet published" (`pending_correct` / `pending_corrected`, purple), at the
  location the verdict gives (the parcel's point-on-surface for a pick), with a
  move line. "Not reflected" = the plant is not verified in 13's output, or
  the verdict is newer than the output's build. Display only.
- Save and undo return the updated plant and the map swaps it in place.
  Saves are built from the model's record (`_base`), never from an overlay.
  "Shown location is correct" on a pending plant repeats its verdict.
- Checked with a stand-in master + the real 13 output: API save/undo for all
  three verdicts, locked plants refused, legend and panel in a browser.

### `a8c9509`: master source columns (`review_app/sync/update_master_locations.py`)
- New verdict columns: `Verified_By` (`review_round_<N>` / `viewer`) and
  `Verified_At` (the verdict's timestamp).
- New `Location_Sources`, `Location_Nearest_Source`,
  `Location_Nearest_Source_m`, recomputed for **every verified row** on every
  run from the row's final point and `plant_seeds.csv`. Same definitions as
  13's `loc_sources` / `nearest_source` (250 m, ties within 1 m).
- Computed in the pipe so every app gets them (rule 3 in 09_DATA_FLOW).
- Tested on synthetic data only; not yet run on the real master.

### `cca6ce7`, `073cc02`: ICIS export for the ECHO team (`correction/scripts/export_icis_scores.py` + `.slurm`)
- One row per coordinate **ICIS stores** (`icis_fac_frs`, `icis_feat_INF`,
  `icis_feat_INO`; our geocode `icis_fac_addr` is excluded at the owner's
  request): 16,229 rows, 12,640 permits.
- Columns: `npdes_permit`, `location_type`, `icis_lat/lon`, `stage1_score`
  (the score of the 01f site the point falls on), `no_score_reason`,
  `correction_made`, `corrected_lat/lon`, `distance_m`, `confirmed_by`,
  `cwns_id`, `facility_name`, `state`.
- "Corrected" = 13's location only where confident: `verified_*`
  (reviewer) or `moved` / `kept_model` / `kept_osm` / `kept_site` (model).
  `correction_made` = Y when > 250 m from the ICIS point. From repo data
  already: Y 3,301, N 8,677, no confirmed location 4,251.
- The log prints agreement with the confirmed location by score band. **Check
  that higher scores agree more often before sending to ECHO.**
- The owner wants the result as a formatted spreadsheet with the column guide
  (`icis_location_scores_columns.csv`) as a second sheet.

### `25b1838`, `8eb971f`: ArcGIS Online copies (`review_app/sync/publish_agol.py`)
- Two hosted feature layers from zipped file geodatabases (written with
  GDAL's OpenFileGDB driver): **master** (newest master layer, all 32,296
  facilities of every type) and **corrected** (13's output, 17,874 treatment
  plants). Fixed zip names (`tpqa_cwns_master.gdb.zip`,
  `tpqa_cwns_corrected.gdb.zip`): ArcGIS Online overwrites only from a
  file of the original name.
- First run publishes (private) and records ids in
  `review_app/data/agol_items.json`; later runs overwrite in place (ids, URLs,
  sharing kept). Unchanged sources are skipped (`--force` overrides).
- **Sign-in is PIV SSO, no password**: `--pro` (Pro's current sign-in; must
  run in Pro's Python) or `--client-id` (OAuth browser sign-in; needs an
  OAuth app item). Pro's Python lacks geopandas, so build and upload are split.
  From `review_app/`, PowerShell (the work computer has a per-user Pro install,
  so there is no propy.bat under Program Files; corrected 2026-12-01):
  ```
  python -m sync.publish_agol --build-only
  & "$env:LOCALAPPDATA\Programs\ArcGIS\Pro\bin\Python\envs\arcgispro-py3\python.exe" -m sync.publish_agol --upload-only --pro
  ```
- `close_round --publish-agol` builds the zips and prints the upload command
  (the sign-in is interactive).
- `review_app/data/agol/` (the zips) is gitignored.

### `docs/09_DATA_FLOW.md` (new)
Two purposes (model improvement via the review app vs the location database
via the viewer / a future web app), one database of record (app.db → saved,
`close_round` → master = published, 13 → model output), the rules (one
verdict format; only the pipe writes the master; shared logic lives in the
pipe; "reported" always means the CWNS coordinates), source columns,
ArcGIS Online copies, and what changes at deployment (hosted database,
moderation of outside submissions).

## Next steps

1. **Commit `review_app/data/agol_items.json`** (work computer).
2. **Finish round 7** in the review app. Don't look up queued round-7 plants
   in the viewer before reviewing them: it shows the model's status, which
   unblinds the audit.
3. **Close rounds 7 and 900** (from `review_app/`):
   `python -m sync.close_round --round 7` then `--round 900`. Run
   `python -m sync.update_master_locations --dry-run` first once, without
   `--round`, to backfill `Verified_By/At` for older verdicts and check the
   "location sources" summary line; then without `--dry-run`.
4. **Score round 7's audit** per stratum and combined with the weights in
   `review_app/data/incoming/review_queue_round7_audit.csv` (not written yet).
   This is the accuracy read on Stage 1 seed-site accepts that the previous
   session asked for. If stage1_site is noticeably worse, the fix is a
   stricter threshold for seed-site accepts.
5. **Run the ICIS export on the HPC**: `sbatch export_icis_scores.slurm`, push
   `correction/diagnostics/exports` + `latest_logs`; check the score-band
   table; build the spreadsheet.
6. Optional: filter the ArcGIS Online master layer to treatment plants only
   (currently every facility type; the owner has not decided).

## Gotchas found this session
- `TPQA_SEED_MODE` left at `cwns_only` in a shell makes sbatch jobs and the
  viewer use the single-seed outputs. Check `echo $TPQA_SEED_MODE` before
  submitting.
- With full 01e coverage, the round's 01e `SCOPE=queue` → 05b → 10 `KEEP=1`
  sequence is unnecessary, and running 05b makes `plant_summary_reranked` newer
  than 13's output, which blocks the next audit draw.
- app.db is in git and cannot be merged: finish and commit on one computer
  before opening either app on the other.
- The review-app server is `review_app/backend/app.py`
  (`uvicorn backend.app:app --reload --port 8000` from `review_app/`).
- In the cloud container, four tests in `correction/tests/run_all.sh` fail only
  because the DuckDB spatial extension can't be downloaded there; unrelated.
