"""
export_icis_scores.py
=====================
For the ECHO team's QA of ICIS-NPDES locations: one row per NPDES permit linked to a CWNS treatment plant,
with the facility coordinate ICIS stores for it, its Stage 1 score and, where the plant's location is
confirmed, the corrected coordinate and the distance to it. The permit's influent-structure and internal-
outfall points are summarised in two count columns. Our own geocode of the ICIS address is left out. CWNS
appears only behind the scenes: ECHO gets ICIS's facility name, city and state, and no CWNS ID.

STAGE 1 SCORE. 01f puts each point on the parcel it falls in (or the nearest within SEED_SNAP_M = 100 m)
and groups a plant's same-owner neighbouring parcels into sites; Stage 1 (05) gives every site the
model's probability that the plant is there. A point's score is its site's, so it judges "is the plant
here", not "is this exact point right".

CORRECTED COORDINATE. The plant's location in 13's output, only where it is confident: verified by a
reviewer, or decided by the model at high confidence (moved at >= the move cutoff, or Stage 1 accepted
the site, an OSM wastewater tag, or a split site). Flagged-not-moved and not-assessed plants get none.
correction_made = Y when that location is more than AGREE_M from the ICIS point.

PERMITS LINKED TO MORE THAN ONE PLANT (e.g. a WWTP and its collection system share a permit, or a utility's
permits are linked to all its plants). The row is built from one linked plant: among those with a confirmed
location, the one nearest the ICIS point (reviewer before model only on a tie); with none confirmed, the
highest score. So the ICIS point counts as right if it is at any linked plant's confirmed location.
(Until 2026-12-10 a reviewer-confirmed plant came first whatever its distance: once a reviewer verified
one HRSD plant, five other HRSD permits pointed at it, 9-81 km away, instead of their own plants.)

Outputs (correction/diagnostics/exports/):
    icis_location_scores_<YYYYMMDD>.csv
    icis_location_scores_columns.csv    the data dictionary

Run on the HPC (reads 01f's seed sites, 05's stage1_sites and 13's output):
    sbatch export_icis_scores.slurm
"""
import argparse
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C

FACILITY = "icis_fac_frs"                      # the facility coordinate (FRS) ICIS stores for a permit
FEATURES = {"icis_feat_INF", "icis_feat_INO"}  # permit features: influent structure, internal outfall
AGREE_M = 250.0   # same as 13's LOC_SOURCE_M: a point within this distance of the plant's location is "right"
# 13 statuses whose location is confident enough to give ECHO as a corrected coordinate
CONFIDENT = {"verified_correct": "reviewer", "verified_corrected": "reviewer",
             "moved": "model", "kept_model": "model", "kept_osm": "model", "kept_site": "model"}
CONF_RANK = {"reviewer": 0, "model": 1, "": 2}
PERMITS_CSV = C.ROOT / "data" / "icis_npdes" / "icis_npdes_permits.csv"

COLUMNS = [
    ("npdes_permit", "NPDES permit ID (one row per permit)"),
    ("facility_name", "ICIS facility name"),
    ("city", "ICIS facility city"),
    ("state", "ICIS facility state"),
    ("icis_lat", "Latitude of the facility coordinate ICIS stores for the permit (FRS, WGS84)"),
    ("icis_lon", "Longitude of the facility coordinate ICIS stores for the permit (FRS, WGS84)"),
    ("stage1_score", "Model probability (0-1) that the treatment plant is on the parcel this point falls in "
                     "(neighbouring parcels with the same owner count as one). Blank: see no_score_reason"),
    ("no_score_reason", "Why stage1_score is blank"),
    ("correction_made", f"Y = the plant's confirmed location is more than {AGREE_M:.0f} m from the ICIS point "
                        f"(corrected_lat/lon). N = within {AGREE_M:.0f} m. Blank = no confirmed location yet"),
    ("corrected_lat", "The plant's confirmed location (latitude), where there is one. If the permit covers more "
                      "than one treatment plant, the confirmed location nearest the ICIS point"),
    ("corrected_lon", "The plant's confirmed location (longitude), where there is one"),
    ("distance_m", "Distance from the ICIS point to the confirmed location, in metres"),
    ("confirmed_by", "reviewer = a person checked it; model = the model's decision at high confidence"),
    ("n_features", "Influent-structure and internal-outfall points ICIS stores for the permit "
                   "(distinct coordinates)"),
    ("n_features_over_250m", f"How many of those are more than {AGREE_M:.0f} m from the confirmed location. "
                             f"Blank = no confirmed location yet"),
]


def hav_m(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = (np.radians(pd.to_numeric(v, errors="coerce").astype(float)) for v in (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371008.8 * 2 * np.arcsin(np.sqrt(a))


def score_points(seeds: pd.DataFrame, sp: pd.DataFrame, s1: pd.DataFrame, out: pd.DataFrame) -> pd.DataFrame:
    """One row per ICIS point per linked CWNS plant (internal; per_permit collapses it).
    seeds: plant_seeds.csv. sp: 01f seed_parcels (seed_id, site_id, match_kind). s1: 05 stage1_sites.
    out: 13's cwns_corrected_locations."""
    d = seeds[seeds["source"].isin(FEATURES | {FACILITY})].copy()
    d = d.rename(columns={"cwns_id": "CWNS_ID"})
    d["CWNS_ID"] = d["CWNS_ID"].astype(str)
    d = d.merge(sp[["seed_id", "site_id", "match_kind"]].drop_duplicates("seed_id"), on="seed_id", how="left")
    s1 = s1.assign(CWNS_ID=s1["CWNS_ID"].astype(str))
    d = d.merge(s1[["CWNS_ID", "site_id", "stage1_prob_correct"]], on=["CWNS_ID", "site_id"], how="left")

    o = out.assign(CWNS_ID=out["CWNS_ID"].astype(str)).set_index("CWNS_ID")
    for c in ["STATE_CODE", "status", "status_reason", "out_lat", "out_lon"]:
        d[c] = d["CWNS_ID"].map(o[c]) if c in o.columns else pd.NA

    has = d["stage1_prob_correct"].notna()
    reason = pd.Series("", index=d.index)
    no_plant = ~d["CWNS_ID"].isin(set(s1["CWNS_ID"]))
    reason[no_plant] = d.loc[no_plant, "status_reason"].map({
        "population_le_100_or_unknown": "plant outside the model's scope (population 100 or less, or unknown)",
        "no_imagery_state": "plant outside the model's scope (no aerial imagery for the state)",
        "no_coordinates": "plant has no CWNS coordinates",
    }).fillna("plant not scored")
    reason[~no_plant & ~has & (d["match_kind"] == "none")] = "no land parcel within 100 m of the point"
    reason[~no_plant & ~has & (d["match_kind"] != "none")] = "parcel not scored"
    reason[has] = ""

    d["no_score_reason"] = reason
    d["confirmed_by"] = d["status"].map(CONFIDENT).fillna("")
    conf = d["confirmed_by"] != ""
    d["lat"] = pd.to_numeric(d["lat"], errors="coerce")
    d["lon"] = pd.to_numeric(d["lon"], errors="coerce")
    d["out_lat"] = pd.to_numeric(d["out_lat"], errors="coerce").where(conf)
    d["out_lon"] = pd.to_numeric(d["out_lon"], errors="coerce").where(conf)
    d["distance_m"] = hav_m(d["lat"], d["lon"], d["out_lat"], d["out_lon"]).round(0).where(conf)
    return d[["permit_number", "source", "lat", "lon", "CWNS_ID", "STATE_CODE", "stage1_prob_correct",
              "no_score_reason", "confirmed_by", "out_lat", "out_lon", "distance_m"]]


def per_permit(pts: pd.DataFrame, permits: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per NPDES permit: its facility coordinate, scored against one linked plant (module docstring),
    and its permit features counted against that plant's confirmed location. No CWNS columns.
    permits: icis_npdes_permits.csv (EXTERNAL_PERMIT_NMBR, FACILITY_NAME, CITY, STATE_CODE)."""
    fac = pts[pts["source"] == FACILITY].copy()
    fac["_unconf"] = (fac["confirmed_by"] == "").astype(int)
    fac["_rank"] = fac["confirmed_by"].map(CONF_RANK)
    fac["_neg_score"] = -fac["stage1_prob_correct"]
    # confirmed first, then the nearest confirmed location; reviewer over model only on a distance tie
    fac = (fac.sort_values(["permit_number", "_unconf", "distance_m", "_rank", "_neg_score", "CWNS_ID"],
                           na_position="last")
              .drop_duplicates("permit_number"))

    # permit features: distinct coordinates, measured to the chosen plant's confirmed location
    ft = pts[pts["source"].isin(FEATURES)].drop_duplicates(["permit_number", "lat", "lon"])
    ft = ft[["permit_number", "lat", "lon"]].merge(
        fac[["permit_number", "out_lat", "out_lon"]], on="permit_number", how="left")
    ft["over"] = hav_m(ft["lat"], ft["lon"], ft["out_lat"], ft["out_lon"]) > AGREE_M
    ft["conf"] = ft["out_lat"].notna()
    fstat = ft.groupby("permit_number").agg(n_features=("lat", "size"),
                                             n_over=("over", "sum"), conf=("conf", "any"))

    res = pd.DataFrame({"npdes_permit": sorted(set(pts["permit_number"]))})
    f = fac.set_index("permit_number").reindex(res["npdes_permit"])
    conf = (f["confirmed_by"].fillna("") != "").to_numpy()
    res["facility_name"] = pd.NA
    res["city"] = pd.NA
    res["state"] = f["STATE_CODE"].to_numpy()   # CWNS state, replaced by ICIS's where it has one
    if permits is not None:
        p = permits.drop_duplicates("EXTERNAL_PERMIT_NMBR").set_index("EXTERNAL_PERMIT_NMBR")
        res["facility_name"] = res["npdes_permit"].map(p["FACILITY_NAME"]).replace("", pd.NA)
        res["city"] = res["npdes_permit"].map(p["CITY"]).replace("", pd.NA)
        st = res["npdes_permit"].map(p["STATE_CODE"]).replace("", pd.NA)
        res["state"] = st.fillna(res["state"])
    res["icis_lat"] = f["lat"].round(6).to_numpy()
    res["icis_lon"] = f["lon"].round(6).to_numpy()
    res["stage1_score"] = f["stage1_prob_correct"].round(3).to_numpy()
    res["no_score_reason"] = f["no_score_reason"].fillna("no facility coordinate in ICIS").to_numpy()
    dist = f["distance_m"].to_numpy()
    res["correction_made"] = np.where(~conf, "", np.where(dist > AGREE_M, "Y", "N"))
    res["corrected_lat"] = f["out_lat"].round(6).to_numpy()
    res["corrected_lon"] = f["out_lon"].round(6).to_numpy()
    res["distance_m"] = dist
    res["confirmed_by"] = f["confirmed_by"].fillna("").to_numpy()
    s = fstat.reindex(res["npdes_permit"])
    res["n_features"] = s["n_features"].fillna(0).astype(int).to_numpy()
    res["n_features_over_250m"] = pd.array(s["n_over"].to_numpy(), dtype="Int64")
    res.loc[~conf | (res["n_features"] == 0).to_numpy(), "n_features_over_250m"] = pd.NA
    res.loc[conf & (res["n_features"] == 0).to_numpy(), "n_features_over_250m"] = 0
    return res.sort_values(["state", "npdes_permit"]).reset_index(drop=True)


def summarize(t: pd.DataFrame, pts: pd.DataFrame) -> None:
    has = t["stage1_score"].notna()
    n_link = pts[pts["source"] == FACILITY].groupby("permit_number")["CWNS_ID"].nunique()
    print(f"\n{len(t):,} permits ({int((n_link > 1).sum()):,} linked to more than one treatment plant; "
          f"one row each)")
    print(f"permits with influent / internal-outfall points: {int((t['n_features'] > 0).sum()):,} "
          f"({int(t['n_features'].sum()):,} points)")
    print(f"scored: {int(has.sum()):,} ({has.mean():.1%})")
    for k, v in t.loc[~has, "no_score_reason"].value_counts().items():
        print(f"  no score: {v:>6,}  {k}")
    if has.any():
        print(f"score quantiles: {t.loc[has, 'stage1_score'].quantile([.1, .25, .5, .75, .9]).round(3).to_dict()}")
    print("correction_made: " + ", ".join(f"{k or '(no confirmed location)'} {v:,}"
                                          for k, v in t["correction_made"].value_counts().items()))
    print("confirmed_by: " + ", ".join(f"{k or '(none)'} {v:,}" for k, v in t["confirmed_by"].value_counts().items()))
    c = t[t["confirmed_by"] != ""]
    if len(c):
        print(f"distance to the confirmed location: median {c['distance_m'].median():.0f} m, "
              f"90th pct {c['distance_m'].quantile(.9):.0f} m")
        fc = c[c["n_features"] > 0]
        print(f"permit features more than {AGREE_M:.0f} m from the confirmed location: "
              f"{int(fc['n_features_over_250m'].sum()):,} of {int(fc['n_features'].sum()):,}")
    for who in ("reviewer", "model"):
        x = t[(t["confirmed_by"] == who) & has]
        if len(x):
            b = pd.cut(x["stage1_score"], [0, .25, .5, .75, .9, 1.0001], right=False)
            print(f"\nconfirmed by {who}: share of ICIS facility points within {AGREE_M:.0f} m, by score band"
                  + (" (reviewer plants are in the model's training data, so their scores are optimistic)"
                     if who == "reviewer" else ""))
            print(x.groupby(b, observed=True)["correction_made"]
                  .agg(n="size", within=lambda s: (s == "N").mean()).round(3).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    if not C.MULTI:
        sys.exit("Run in multi-source mode (TPQA_SEED_MODE=multi): ICIS locations are scored only there.")
    import seed_sites as SS

    seeds = pd.read_csv(C.SEEDS_CSV, dtype={"cwns_id": str, "permit_number": str}, low_memory=False)
    _, sp = SS.load_sites()
    s1 = pd.read_parquet(C.INFERENCE_DIR / "stage1_sites.parquet")
    out = pd.read_parquet(C.OUTPUT_DIR / "cwns_corrected_locations.parquet")
    permits = pd.read_csv(PERMITS_CSV, dtype=str, keep_default_na=False,
                          usecols=["EXTERNAL_PERMIT_NMBR", "FACILITY_NAME", "CITY", "STATE_CODE"])
    print(f"seeds {C.SEEDS_CSV}\nstage1 sites {len(s1):,}\n13 output built {out['built'].iloc[0] if 'built' in out else '?'}"
          f"\nICIS permits {PERMITS_CSV}")

    pts = score_points(seeds, sp, s1, out)
    t = per_permit(pts, permits)
    assert t["npdes_permit"].is_unique
    summarize(t, pts)
    od = Path(args.out_dir) if args.out_dir else C.ROOT / "diagnostics" / "exports"
    od.mkdir(parents=True, exist_ok=True)
    p = od / f"icis_location_scores_{date.today():%Y%m%d}.csv"
    t.to_csv(p, index=False)
    pd.DataFrame(COLUMNS, columns=["column", "meaning"]).to_csv(od / "icis_location_scores_columns.csv", index=False)
    print(f"\nWritten: {p}\n         {od / 'icis_location_scores_columns.csv'}")


if __name__ == "__main__":
    main()
