# CWNS survey: location flags

| File | What it is |
|---|---|
| `sent_to_contractor_13output_20261005.csv` | What the survey contractor received: 13's output of 2026-10-05, the plants with status `moved` or `verified_corrected` (the **moved** list, 1,667, now closed) and `flagged_not_moved` or `reviewed_unresolved` (the **uncertain** list, 4,654). |
| `uncertain_locations_20261202.csv` | The replacement **uncertain-locations** table, from 13's output of 2026-12-02: 7,414 plants. Built by `correction/scripts/build_survey_uncertain.py`. |

## Who is in the updated table (`survey_reason`)

| Reason | Plants | Meaning |
|---|---|---|
| `low_confidence` | 4,633 | The model could not confirm the reported location or place the plant (`flagged_not_moved`, `reviewed_unresolved`). `out_lat/out_lon` = the reported point. |
| `new_location_model` | 2,339 | The model moved the plant with high confidence since the moved list was sent. `out_lat/out_lon` = the new location. |
| `new_location_reviewer` | 276 | A reviewer corrected the location, and the plant is not on the moved list. `out_lat/out_lon` = the reviewer's location. |
| `moved_list_superseded` | 166 | On the moved list, but today's confident location is more than 250 m from the one sent (for 129 of them, the reported location turned out to be right). `out_lat/out_lon` = today's location. |

Left out: plants whose reported location is confirmed today (965 of the 4,654
sent as uncertain: kept by the model or verified correct by a reviewer),
moved-list plants whose location still stands, and plants never assessed
(population 100 or less, or no imagery).

Columns: the sent file's, in its order, then `survey_reason`,
`sent_flag_20261005` (`moved` / `uncertain` / `not sent`) and
`dist_from_sent_m` (today's location vs the one sent). The new columns come
last, so a loader built for the sent file's columns can ignore them.

Also published to ArcGIS Online as the hosted table **survey_uncertain**
(`review_app/sync/publish_agol.py`, which takes the newest
`uncertain_locations_<date>.csv` here).

Decided by the owner 2026-12-02: plants with a new confident location go in
this table with that location (the moved list is closed), and moved-list
plants whose location no longer stands go in too.
