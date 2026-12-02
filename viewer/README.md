# Plant location viewer

Every CWNS treatment plant on a map, coloured by location status. Runs on the
work computer. Modelled on the sewershed_plus viewer (deck.gl, street/imagery
toggle, search, legend-as-filter, slide-in detail panel), but **without
tiles**: ~18k points go to the browser as one gzipped JSON (~1 MB), so there
is no tippecanoe step and no WSL.

```bash
cd viewer
python app.py            # then open http://localhost:8050
```

Needs `starlette`, `uvicorn`, `pandas`, `pyarrow`, `geopandas`, `duckdb`
(already in the review app's Python) and `h3` (`pip install h3`, for the
all-parcels layer).

## Where the data comes from

`build_data.py` runs at startup:

1. **`correction/diagnostics/output_multi/cwns_corrected_locations.parquet`** if
   it exists. `13_build_corrected_output.py` writes this copy on the HPC and the
   job pushes it; `git pull` here. The folder follows `TPQA_SEED_MODE`, like the
   pipeline: `multi` (the default) reads `output_multi/`; `cwns_only` reads the
   single-seed run in `output/` (commit that one by hand on the HPC).
2. Otherwise a **preview** from the master (`Updates.gpkg`): the human
   statuses only, every other plant `pending`.

Names and places come from the master; review history from
`review_app/data/outgoing/review_log_round*.parquet`. After pulling new data,
restart or open `http://localhost:8050/api/reload`.
`VIEWER_OUTPUT=<path>` points it at another output file.

## On the map

- Colour = status, grouped into three confidence groups (legend; click a row
  to hide/show it, or a group header to toggle the whole group; counts per
  status and per group):
  - **High confidence** (cool colours) -- reviewer verdicts in greens
    (verified correct / corrected), model decisions in blues (moved, kept by
    the model, kept OSM tagged, kept split site).
  - **Low confidence** (warm) -- flagged not moved (red), reviewed unresolved
    (orange).
  - **Not assessed** (grey).
- Population served filter: min and max sliders over steps from 100 to 1M
  (ends = no limit). Plants with no population count as 0, so any minimum
  hides them (the panel shows "0 (not reported)"). Applies to points, move
  lines, site outlines and detections alike. Legend counts follow the state
  and population filters.
  "model decisions only" shows moved / flagged / kept.
- Moved and verified-corrected plants are drawn at the NEW location with a
  line back to the reported one; from zoom 9 a grey ring marks the reported
  point.
- Click a plant for its panel (status, coordinates, distance moved, Stage 1 /
  re-rank scores, review history, Google Maps links). `#id=<CWNS_ID>` in the
  URL opens a plant directly.

## Exploring candidates, parcels and detections (2026-10-09)

Why a plant was or was not moved, and what else is nearby.

- **Candidates.** Selecting a plant lists every candidate the models scored
  for it, best first -- including those below the move cutoff (dashed line):
  re-rank and Stage 2a scores and ranks, distance, detections, owner,
  acreage, OSM / keyword / utility-owner flags. Their outlines are drawn on
  the map with rank labels (#1 orange, #2-5 yellow, the rest grey; the
  reported parcel cyan). Click a row to fly to that parcel.
- **All parcels (zoom 14+).** Every parcel in the window, live from the local
  Regrid mirror. Parcels that are a scored candidate of any plant are purple.
- **Parcel card.** Click any parcel: its Regrid attributes, its scores if it
  is a candidate of the selected plant, and every other plant it is a
  candidate for (click to jump to that plant).
- **All detections (zoom 14+).** Every object the deployed detector found:
  around reported locations, corrected locations and every candidate parcel.

Plants Stage 1 passed (and OSM-confirmed ones) have no candidates by design;
the panel says so -- use All parcels to inspect the area.

### Data

| What | From | Size |
|---|---|---|
| candidates | `correction/diagnostics/output_multi/viewer_candidates.parquet` | a few MB |
| detected objects | `correction/diagnostics/output_multi/viewer_objects.parquet` | a few MB |
| parcels | the local Regrid mirror, live (never in git) | -- |

The two parquet files are written on the HPC by `export_viewer_data.py`,
which `13_build_corrected_output.slurm` runs after 13, into the same folder as
13's copy (`output_multi/`, or `output/` for `cwns_only`). `git pull` here and
restart the viewer.

Parcels are read with DuckDB from `review_app/config.py`'s `REGRID_ROOT`
(override with `VIEWER_REGRID_ROOT`): by `ll_uuid` for a plant's candidates,
and by H3 cell (`h3_index_9`) for the window, cached in memory. The first
window in a state scans that state's files and can take a few seconds;
panning back is instant. Windows wider than 14 km are not fetched, and a
window is capped at 15,000 parcels (zoom in if the status line says truncated).

If DuckDB's spatial extension cannot be installed (offline), geometry is
decoded with shapely instead -- slower, same result.

## Verify / correct (2026-10-09)

The plant panel's **Verify / correct** section records a verdict:

- **Shown location is correct** -- a model move confirms its parcel; any other
  plant confirms its reported location.
- **This parcel is the plant** (on any parcel's card -- candidate or not), then
  **Also part of this plant** on other parcels' cards for split sites.
- **Pick a point** -- click the plant's location on the map (Esc cancels).
- **Needs more info** -- notes only.

Verdicts go into the review app's database (`review_app/data/app.db`) as
review round **900**, so they reach the master and training like any review
round. From `review_app/`:

```bash
python -m sync.close_round --round 900
```

then commit `Updates.gpkg`, `app.db` and `data/outgoing/` as usual. In the
master they are `Verified = Yes` with `How_Corrected = "Viewer"`. They do
**not** enter the move-rule calibration or the audit (those need randomly
chosen plants; `calibrate_move_rule.py` only reads the rounds it is given).

**Saved verdicts show on the map at once** (2026-11-30, `pending.py`). Until
`close_round` folds them into the master and 13 is rebuilt, every saved
verdict the map's data does not reflect yet -- viewer or review app, not
holdout, not needs_info -- is drawn in the **Saved, not yet published** legend
group (purple), where the verdict puts the plant, with a move line from the
reported point. Nothing is written by this; it is display only. In a
multi-source output the "reported parcel" is the CWNS point's own parcel
(`cwns_point_ll_uuid`), so "reported is correct" always means the CWNS
coordinates.

A plant already in app.db under another round -- reviewed there, or queued
and unreviewed (round 6) -- cannot be changed from the viewer; use the review
app. **Undo** removes a viewer verdict from app.db; after `close_round` the
master keeps it (re-verdict instead). `VIEWER_APP_DB=<copy>` points the
viewer at another app.db for testing.

Population served is shown for every plant: from 13's output (written since
2026-10-05), else from app.db for plants that were ever queued.

## Deployed copy: Posit Connect (2026-12-02)

A copy for other EPA users runs on the DMAP Posit Connect server. It is the
same viewer, verify / correct included, with three differences:

- **Verdicts go to a hosted PostgreSQL database**, not app.db
  (`webstore.py`, table `viewer_verdicts`, created on first use), under the
  signed-in Connect user, as **pending**. Users can withdraw their own pending
  verdict. Everyone's pending verdicts show on the map within a minute
  ("Saved, not yet published"). Plants in a review round are refused, as
  locally (`data/locks.json`).
- **You accept or reject them** on the work computer, which writes accepted
  ones into app.db as round 900 (keeping the submitter and time; channel
  `queue_slice = 'web'`), then close round 900 as usual. Nobody's verdict
  reaches the master or training unreviewed (09_DATA_FLOW, "Moderation"):
  ```
  python -m sync.pull_web_verdicts                    # from review_app/: list pending
  python -m sync.pull_web_verdicts --accept 12 15     # or --accept-all, --reject 13 --note "..."
  python -m sync.close_round --round 900
  ```
  with `TPQA_WEB_DB_URL` set to the same database URL.
- **It carries its own data**: 13's output, the master, the review logs and
  the ~140k parcels the viewer draws for some plant (every scored candidate,
  each plant's reported, CWNS-point, moved-to, re-rank #1 and site parcels,
  reviewer-chosen parcels, parcels under detected objects) in
  `viewer_parcels.parquet`. No Regrid mirror, so the window layer becomes
  **Candidate parcels (zoom 14+)**, and "This parcel is the plant" works on
  those parcels; any other spot is a clicked point. Full parcels wait for
  the warehouse PostGIS schema.

Rebuild after every new 13 output. On the work computer (it has the mirror),
from `viewer/`:

```
python deploy/build_parcel_bundle.py      # deploy/build/viewer_parcels.parquet (a few minutes)
python deploy/stage_bundle.py             # deploy/build/connect_bundle/
```

Try the staged copy locally against a throwaway database (from
`deploy/build/connect_bundle/`, PowerShell:
`$env:VIEWER_DB_URL = "sqlite:///C:/temp/web_verdicts.db"; python app.py --port 8060`),
then deploy with rsconnect-python (`pip install rsconnect-python`; once per
computer, `rsconnect add --server <Connect URL> --name epa --api-key <key from Connect>`):

```
rsconnect deploy fastapi --entrypoint app:app --title "CWNS Treatment Plant Locations" -n epa --override-python-version 3.14.3 deploy/build/connect_bundle
```

Connect (DMAP) offers only Python 3.14: stage with `--connect-python 3.14`
(loosened pins) and deploy with `--override-python-version 3.14.3`, or
rsconnect asks for the local Python and Connect refuses it or builds with
the wrong one. `deploy/build/connect_bundle/rsconnect-python/` records which
content item the folder deploys to; stage_bundle keeps it, so redeploys
update the same item (and keep its VIEWER_DB_URL). If it is lost, pass
`--app-id <content GUID>` (Connect: the content's Info panel) once.

On the content in Connect, set the environment variable **VIEWER_DB_URL** =
`postgresql://<user>:<password>@<host>:5432/<db>?sslmode=require` (Vars
panel; never in the bundle), and who can open it (Access panel). The
database login needs CREATE TABLE once, then SELECT / INSERT / UPDATE on
`viewer_verdicts`. Redeploying the same folder from the same computer
updates the same content item; the database keeps every verdict across
redeploys.

`fastapi` is rsconnect's mode for any ASGI app (the viewer is Starlette).
`build_data.py` looks for `data/bundle.json` next to the app (or a folder
named by `VIEWER_DATA_DIR`): every path then comes from that folder, parcels
from `explore.BundledParcels`, verdicts from `webstore` (`"verdicts": "web"`).
`stage_bundle.py --readonly` (or `VIEWER_READONLY=1`) stages a copy that
saves nothing. All URLs in `www/` are relative, for Connect's
`/content/<id>/` prefix. `deploy/build/` is gitignored.
