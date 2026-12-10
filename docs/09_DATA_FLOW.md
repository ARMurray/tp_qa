# How the pieces fit together

*Written 2026-11-30. Read this before adding a new way to record a location,
or before changing how verdicts reach the master.*

## Two purposes

| | Improving the model | The location database |
|---|---|---|
| Tool | Review app (`review_app/`) | Viewer (`viewer/`) now; a public web app later |
| Who picks the plants | The queue builder: random, audit, holdout, uncertain slices | Whoever is looking |
| What its verdicts are for | Training data **and** honest accuracy rates | Training data and the product itself |
| Lives | While models are being built | Permanently |

Both kinds of verdict become training data. Only the review app's can measure
accuracy, because only its plants were chosen at random. That is why viewer
verdicts (round 900) never enter the audit, the move-rule calibration or the
holdout, and why the two tools stay separate even though they record the same
kind of verdict.

## One database of record, one way in

```
 review app ──┐
              ├──> app.db ──close_round──> master (Updates.gpkg) ──> training bins ──> model pipeline
 viewer ──────┘   (saved)                  (published)                                      │
                                                │                                           │
                                                └──────────> 13 corrected output <──────────┘
                                                             (model decisions + human verdicts)
```

- **Saved**: every verdict is written to `review_app/data/app.db` the moment
  it is submitted, by either app. The viewer shows saved verdicts the map's
  data does not reflect yet as **Saved, not yet published** (`viewer/pending.py`).
- **Published**: `close_round` (`review_app/sync/`) folds saved verdicts into
  the master. It is the only thing that writes the master.
- **Model output**: 13 reads the master and keeps every human verdict over
  the model's own decision. The model never overwrites a verified plant.

### Why publishing is a deliberate step, not automatic per verdict

`close_round` does more than update the master: it rebuilds the training
bins and pulls imagery tiles for every parcel a reviewer saw (slow), and the
master is a GeoPackage versioned in git, so each write is a whole-file
change worth one commit. Publishing per click would mean a commit and a tile
fetch per click. Saved verdicts are safe in app.db in the meantime, and the
viewer shows them, so batching costs nothing but a command.

## Rules that keep it from breaking

1. **The verdict record is the contract.** Every tool writes the same thing:
   plant, verdict (`reported_correct`, `candidate_correct`,
   `truth_outside_candidates`, `needs_info`), the chosen parcel or clicked
   point, extra parcels of a split site, the channel (review round N, viewer,
   later web), notes, and a timestamp. A new tool that writes this record
   needs no change anywhere downstream.
2. **Only the pipe writes the master.** No app edits `Updates.gpkg` directly.
3. **Anything every verdict needs is done in the pipe, not in each app.**
   Example: the source columns below are computed in
   `update_master_locations.py`, so the review app, the viewer and any future
   app all get them.
4. **"Reported" always means the CWNS coordinates.** In multi-source runs
   `plant_summary.reported_ll_uuid` is the parcel of the site Stage 1 judged
   best, which can be another source's. Every tool that offers "reported
   location is correct" must show the CWNS point's own parcel
   (`cwns_point_ll_uuid`), or the verdict is saved as "the CWNS coordinates
   are right" about something else. (Fixed in 10 and the viewer, 2026-11-30.)

## Where a location came from

On the master, for every verified plant (recomputed on every publish, so
older rows are filled too):

| Column | Meaning |
|---|---|
| `Verified_By` | the channel: `review_round_<N>`, `viewer` (later e.g. `web`) |
| `Verified_At` | when the verdict was saved (UTC) |
| `Location_Sources` | every source within 250 m of the plant's location, e.g. `cwns_point+icis_fac_frs` |
| `Location_Nearest_Source` | the closest source (ties within 1 m joined) |
| `Location_Nearest_Source_m` | its distance |

Sources: `cwns_point` (CWNS coordinates), `cwns_addr` (CWNS address geocode),
`icis_fac_frs` / `icis_fac_addr` / `icis_feat_INF` / `icis_feat_INO`
(ICIS-NPDES). For model decisions the same information is in 13's output
(`loc_basis`, `loc_sources`, `nearest_source`, `led_by`, `accepted_sources`).

*Nearest*, not *which source's search area found it*: 01a searches around
every source and merges the areas, which overlap for most plants, so "which
one found it" usually has several answers. The nearest source has one.

## Copies for other people: ArcGIS Online

`review_app/sync/publish_agol.py` publishes four items, each from a zipped
file geodatabase: **master** (hosted feature layer: the master's newest layer,
CWNS coordinates plus verdicts), **corrected** (hosted feature layer: 13's
output, every plant's best location, status and source), **icis_scores**
(hosted table: the newest `export_icis_scores.py` export, one row per NPDES
permit, for the ECHO team) and **survey_uncertain** (hosted table: the newest
`build_survey_uncertain.py` table, one row per plant state coordinators are
asked to check in the CWNS survey; joins on CWNS_ID). The first run creates them, private; later runs
overwrite the same items, so their ids, URLs and sharing stay put. Item ids
are kept in `review_app/data/agol_items.json` (committed).
`close_round --publish-agol` runs it after the master update.

Metadata follows the Guidance for EPA GeoPlatform Metadata v1.0 and lives in
`review_app/sync/agol_metadata.py`: title, summary, description (refresh,
review, point of contact), terms of use (internal use), tags (no SEGS tag),
acknowledgement, categories, every field's display name and description, and
the metadata record. It is re-applied on every publish, because an overwrite
resets field definitions; `--metadata-only` re-applies it without new data.
Two steps stay manual, once per item: on the layer's "Edit metadata",
Synchronize, then Overwrite from the item; and "Create thumbnail from map".

They are copies to read. Edits made in ArcGIS Online never come back to the
master; corrections go through the viewer or the review app.

## The deployed viewer (Posit Connect, 2026-12-02)

The first step of the deployment below. The viewer runs on DMAP's Posit
Connect for other EPA users, carrying its own copy of the data (13's output,
the master, review logs, the ~140k parcels it draws). Its verdicts follow the
same contract but a different first stop:

```
 deployed viewer --> hosted PostgreSQL (viewer_verdicts, 'pending', signed-in user)
                         | owner: review_app/sync/pull_web_verdicts.py --accept / --reject
                         v
                     app.db round 900 (queue_slice 'web') --close_round--> master --> ...
```

So moderation (below) is in place: an accepted web verdict is an ordinary
round-900 verdict from then on. The hosted database holds only these
submissions for now; app.db and the master stay where they are. Details:
`viewer/README.md`, "Deployed copy".

## When the database is deployed

- The review app is shelved until the next model cycle.
- The viewer is the starting point for the public web app: it already has the
  map, the parcel picker and the verdict record.
- Two things change then and not before:
  - **Storage.** app.db (SQLite on one computer) and the master (a GeoPackage
    in git) work for one person. A web app with outside users needs a hosted
    database (e.g. PostGIS) holding the same two things: saved verdicts and
    the published locations.
  - **Moderation.** Outside submissions arrive as saved verdicts with their
    own channel and stay pending until accepted. Only accepted ones are
    published, so nobody's correction becomes training data unreviewed.
- New model runs keep working the same way: they read the published
  locations, and human verdicts keep beating model decisions.
