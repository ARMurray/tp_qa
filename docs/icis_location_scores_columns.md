# ICIS-NPDES location scores: column guide

One row per NPDES permit linked to a CWNS wastewater treatment plant. Generated from `review_app/sync/agol_metadata.py` (`ICIS_FIELDS`), the same text as the field descriptions in ArcGIS Online.

| Field | Display name | Type | Description |
|---|---|---|---|
| `npdes_permit` | NPDES Permit | Text | NPDES permit ID (one row per permit) |
| `facility_name` | Facility Name | Text | ICIS facility name |
| `city` | City | Text | ICIS facility city |
| `state` | State | Text | ICIS facility state |
| `icis_lat` | ICIS Latitude | Number | Latitude of the facility coordinate ICIS stores for the permit (FRS, WGS84) |
| `icis_lon` | ICIS Longitude | Number | Longitude of the facility coordinate ICIS stores for the permit (FRS, WGS84) |
| `stage1_score` | Location Score | Number | Model probability (0-1) that the treatment plant is on the parcel the ICIS point falls in (neighbouring parcels with the same owner count as one). Blank: see No Score Reason |
| `no_score_reason` | No Score Reason | Text | Why Location Score is blank |
| `correction_made` | Correction Made | Text (Y/N) | Y = the plant's confirmed location is more than 250 m from the ICIS point; N = within 250 m; blank = no confirmed location yet |
| `corrected_lat` | Confirmed Latitude | Number | The plant's confirmed location (WGS84), where there is one. If the permit covers more than one treatment plant, the confirmed location nearest the ICIS point |
| `corrected_lon` | Confirmed Longitude | Number | The plant's confirmed location (WGS84), where there is one |
| `distance_m` | Distance to Confirmed (m) | Number | Distance from the ICIS point to the confirmed location, in metres |
| `confirmed_by` | Confirmed By | Text | reviewer = a person checked it; model = the model's decision at high confidence |
| `n_features` | Permit Features | Integer | Influent-structure and internal-outfall points ICIS stores for the permit (distinct coordinates) |
| `n_features_over_250m` | Permit Features over 250 m | Integer | How many of those are more than 250 m from the confirmed location. Blank = no confirmed location yet |

**No Score Reason values**

| Value | Meaning |
|---|---|
| plant outside the model's scope (population 100 or less, or unknown) | The linked plant serves 100 people or fewer, or its population is unknown |
| plant outside the model's scope (no aerial imagery for the state) | No aerial imagery was processed for the plant's state |
| plant not scored | The plant is in scope but the model did not score it |
| no land parcel within 100 m of the point | The ICIS point is not on or near a land parcel |
| parcel not scored | The point's parcel was not among the sites the model scored |
