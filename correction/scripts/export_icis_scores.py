"""
export_icis_scores.py
=====================
For the ECHO team's QA dashboard: every coordinate ICIS-NPDES stores for a permit linked to a CWNS
treatment plant (the FRS facility coordinate, and the influent / internal-outfall permit features),
with its Stage 1 score and, where the plant's location is confirmed, the corrected coordinate and the
distance to it. One row per ICIS coordinate. Our own geocode of the ICIS address is left out.

STAGE 1 SCORE. 01f puts each point on the parcel it falls in (or the nearest within SEED_SNAP_M = 100 m)
and groups a plant's same-owner neighbouring parcels into sites; Stage 1 (05) gives every site the
model's probability that the plant is there. A point's score is its site's, so it judges "is the plant
here", not "is this exact point right".

CORRECTED COORDINATE. The plant's location in 13's output, only where it is confident: verified by a
reviewer, or decided by the model at high confidence (moved at >= the move cutoff, or Stage 1 accepted
the site, an OSM wastewater tag, or a split site). Flagged-not-moved and not-assessed plants get none.
correction_made = Y when that location is more than AGREE_M from the ICIS point.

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

ICIS_SOURCES = {          # coordinates ICIS itself stores (our geocode of the ICIS address is left out)
    "icis_fac_frs": "facility coordinate (FRS)",
    "icis_feat_INF": "permit feature: influent structure",
    "icis_feat_INO": "permit feature: internal outfall",
}
AGREE_M = 250.0   # same as 13's LOC_SOURCE_M: a point within this distance of the plant's location is "right"
# 13 statuses whose location is confident enough to give ECHO as a corrected coordinate
CONFIDENT = {"verified_correct": "reviewer", "verified_corrected": "reviewer",
             "moved": "model", "kept_model": "model", "kept_osm": "model", "kept_site": "model"}

COLUMNS = [
    ("npdes_permit", "NPDES permit ID"),
    ("location_type", "Which ICIS coordinate: facility coordinate (FRS), or a permit feature "
                      "(influent structure / internal outfall). A permit can have several"),
    ("icis_lat", "Latitude ICIS stores (WGS84)"),
    ("icis_lon", "Longitude ICIS stores (WGS84)"),
    ("stage1_score", "Model probability (0-1) that the treatment plant is on the parcel this point falls in "
                     "(neighbouring parcels with the same owner count as one). Blank: see no_score_reason"),
    ("no_score_reason", "Why stage1_score is blank"),
    ("correction_made", f"Y = the plant's confirmed location is more than {AGREE_M:.0f} m from this point "
                        f"(corrected_lat/lon). N = within {AGREE_M:.0f} m. Blank = no confirmed location yet"),
    ("corrected_lat", "The plant's confirmed location (latitude), where there is one"),
    ("corrected_lon", "The plant's confirmed location (longitude), where there is one"),
    ("distance_m", "Distance from the ICIS point to the confirmed location, in metres"),
    ("confirmed_by", "reviewer = a person checked it; model = the model's decision at high confidence"),
    ("cwns_id", "CWNS ID of the treatment plant the permit is linked to"),
    ("facility_name", "CWNS facility name"),
    ("state", "State"),
]


def hav_m(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = (np.radians(pd.to_numeric(v, errors="coerce").astype(float)) for v in (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371008.8 * 2 * np.arcsin(np.sqrt(a))


def build_table(seeds: pd.DataFrame, sp: pd.DataFrame, s1: pd.DataFrame, out: pd.DataFrame) -> pd.DataFrame:
    """seeds: plant_seeds.csv. sp: 01f seed_parcels (seed_id, site_id, match_kind). s1: 05 stage1_sites.
    out: 13's cwns_corrected_locations."""
    d = seeds[seeds["source"].isin(ICIS_SOURCES)].copy()
    d = d.rename(columns={"cwns_id": "CWNS_ID"})
    d["CWNS_ID"] = d["CWNS_ID"].astype(str)
    d = d.merge(sp[["seed_id", "site_id", "match_kind"]].drop_duplicates("seed_id"), on="seed_id", how="left")
    s1 = s1.assign(CWNS_ID=s1["CWNS_ID"].astype(str))
    d = d.merge(s1[["CWNS_ID", "site_id", "stage1_prob_correct"]], on=["CWNS_ID", "site_id"], how="left")

    o = out.assign(CWNS_ID=out["CWNS_ID"].astype(str)).set_index("CWNS_ID")
    for c in ["FACILITY_NAME", "STATE_CODE", "status", "status_reason", "out_lat", "out_lon"]:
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

    by = d["status"].map(CONFIDENT)
    conf = by.notna()
    dist = hav_m(d["lat"], d["lon"], d["out_lat"], d["out_lon"]).round(0).where(conf)
    res = pd.DataFrame({
        "npdes_permit": d["permit_number"],
        "location_type": d["source"].map(ICIS_SOURCES),
        "icis_lat": pd.to_numeric(d["lat"], errors="coerce").round(6),
        "icis_lon": pd.to_numeric(d["lon"], errors="coerce").round(6),
        "stage1_score": d["stage1_prob_correct"].round(3),
        "no_score_reason": reason,
        "correction_made": pd.Series(np.where(dist > AGREE_M, "Y", "N"), index=d.index).where(conf, ""),
        "corrected_lat": pd.to_numeric(d["out_lat"], errors="coerce").round(6).where(conf),
        "corrected_lon": pd.to_numeric(d["out_lon"], errors="coerce").round(6).where(conf),
        "distance_m": dist,
        "confirmed_by": by.fillna(""),
        "cwns_id": d["CWNS_ID"],
        "facility_name": d["FACILITY_NAME"],
        "state": d["STATE_CODE"],
    })
    return res.sort_values(["state", "npdes_permit", "location_type"]).reset_index(drop=True)


def summarize(t: pd.DataFrame) -> None:
    has = t["stage1_score"].notna()
    print(f"\n{len(t):,} ICIS locations, {t['npdes_permit'].nunique():,} permits, {t['cwns_id'].nunique():,} plants")
    print("by type: " + ", ".join(f"{k} {v:,}" for k, v in t["location_type"].value_counts().items()))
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
    for who in ("reviewer", "model"):
        x = t[(t["confirmed_by"] == who) & has]
        if len(x):
            b = pd.cut(x["stage1_score"], [0, .25, .5, .75, .9, 1.0001], right=False)
            print(f"\nconfirmed by {who}: share of ICIS points within {AGREE_M:.0f} m, by score band"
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
    print(f"seeds {C.SEEDS_CSV}\nstage1 sites {len(s1):,}\n13 output built {out['built'].iloc[0] if 'built' in out else '?'}")

    t = build_table(seeds, sp, s1, out)
    summarize(t)
    od = Path(args.out_dir) if args.out_dir else C.ROOT / "diagnostics" / "exports"
    od.mkdir(parents=True, exist_ok=True)
    p = od / f"icis_location_scores_{date.today():%Y%m%d}.csv"
    t.to_csv(p, index=False)
    pd.DataFrame(COLUMNS, columns=["column", "meaning"]).to_csv(od / "icis_location_scores_columns.csv", index=False)
    print(f"\nWritten: {p}\n         {od / 'icis_location_scores_columns.csv'}")


if __name__ == "__main__":
    main()
