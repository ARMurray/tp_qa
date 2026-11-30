"""
export_icis_scores.py
=====================
Stage 1 location scores for every ICIS-NPDES location linked to a CWNS treatment plant -- one row per
location -- for the ECHO team's QA dashboard. CWNS locations are left out (they are CWNS's, not ECHO's).

WHAT THE SCORE MEANS. 01f puts each location on the parcel it falls in (or the nearest within
SEED_SNAP_M) and groups a plant's parcels into sites; Stage 1 (05) scores every site: the model's
probability that the site is where the treatment plant is. A location's score is its site's score, so
two locations on the same site share one. It judges "is the plant here", not "is this exact point
right": a point 80 m off on the right parcel scores as high as one in the middle of it.

Also written, because a model score is not the only evidence there is:
  human_verified / dist_to_verified_m   a reviewer has located the plant: how far this point is from it
  dist_to_final_m / final_basis          the plant's best location in 13's output, and how it was decided
  score_in_sample                        Stage 1 trained on this plant's label, so its score is optimistic

Rows with no score say why (no_score_reason): the plant is outside the model's scope (population <= 100
or unknown, no aerial imagery, ...), or the point is on no parcel within SEED_SNAP_M.

Outputs (correction/diagnostics/exports/):
    icis_location_scores_<YYYYMMDD>.csv
    icis_location_scores_columns.csv    the data dictionary

Run on the HPC (it reads 01f's seed sites, 05's stage1_sites and plant_summary, and 13's output):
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

ICIS_SOURCES = {
    "icis_fac_frs": ("ICIS facility coordinate (FRS)", "Y"),
    "icis_fac_addr": ("ArcGIS geocode of the ICIS facility address (made by this project, not stored in ICIS)", "N"),
    "icis_feat_INF": ("ICIS permit feature: influent structure", "Y"),
    "icis_feat_INO": ("ICIS permit feature: internal outfall", "Y"),
}
AGREE_M = 250.0   # same as 13's LOC_SOURCE_M: a source within this distance "supports" a location
VERIFIED = {"verified_correct", "verified_corrected"}

COLUMNS = [
    ("cwns_id", "CWNS facility ID of the treatment plant this location is linked to"),
    ("facility_name", "CWNS facility name"),
    ("state", "State"),
    ("pop_served", "Population served (CWNS)"),
    ("npdes_permit", "NPDES permit number the location comes from"),
    ("location_type", "icis_fac_frs | icis_fac_addr | icis_feat_INF | icis_feat_INO"),
    ("location_description", "What location_type means"),
    ("stored_in_icis", "Y = a coordinate held in ICIS/FRS. N = this project's geocode of the ICIS address"),
    ("icis_lat", "Latitude of the location (WGS84)"),
    ("icis_lon", "Longitude of the location (WGS84)"),
    ("stage1_score", "Model probability (0-1) that the parcel site this point falls on is the treatment plant"),
    ("meets_accept_threshold", "Y when stage1_score >= the threshold the model uses to accept a site (set for ~97.5% precision)"),
    ("accept_threshold", "That threshold"),
    ("site_rank", "Rank of this point's site among the plant's sites by score (1 = best)"),
    ("n_sites", "Number of candidate sites the plant has (one per distinct parcel group its sources point to)"),
    ("model_choice", "Y when this point's site is the one the model picked for the plant"),
    ("site_sources", "All sources pointing at the same site, e.g. cwns_point+icis_fac_frs"),
    ("site_n_origins", "Independent origins on the site (CWNS, ICIS facility, ICIS feature; copies count once)"),
    ("parcel_match", "inside = the point is in a parcel; snapped = moved to the nearest parcel; none = no parcel nearby"),
    ("snap_m", "Distance moved when snapped (m)"),
    ("no_score_reason", "Why stage1_score is empty"),
    ("human_verified", "Y when a reviewer has confirmed or corrected this plant's location"),
    ("dist_to_verified_m", "Distance from this point to the reviewer's location (m)"),
    ("verified_agrees", f"Y when dist_to_verified_m <= {AGREE_M:.0f} m"),
    ("final_lat", "The plant's best location in this project's output (latitude)"),
    ("final_lon", "The plant's best location in this project's output (longitude)"),
    ("final_basis", "How that location was decided (reviewer, stage1_accept, stage1_accept_seed, stage2_move, ...)"),
    ("dist_to_final_m", "Distance from this point to the plant's best location (m)"),
    ("agrees_with_final", f"Y when dist_to_final_m <= {AGREE_M:.0f} m"),
    ("score_in_sample", "Y when the model was trained on this plant's verified location, so stage1_score is optimistic"),
]


def hav_m(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = (np.radians(pd.to_numeric(v, errors="coerce").astype(float)) for v in (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371008.8 * 2 * np.arcsin(np.sqrt(a))


def yn(mask) -> pd.Series:
    return pd.Series(np.where(mask, "Y", "N"), index=mask.index)


def build_table(seeds: pd.DataFrame, sp: pd.DataFrame, s1: pd.DataFrame, summ: pd.DataFrame,
                out: pd.DataFrame, holdout_ids: set, accept_thr: float | None) -> pd.DataFrame:
    """seeds: plant_seeds.csv. sp: 01f seed_parcels (seed_id, site_id, match_kind, snap_m). s1: 05 stage1_sites.
    summ: plant_summary (CWNS_ID, best_site_id). out: 13's cwns_corrected_locations."""
    d = seeds[seeds["source"].isin(ICIS_SOURCES)].copy()
    d = d.rename(columns={"cwns_id": "CWNS_ID"})
    d["CWNS_ID"] = d["CWNS_ID"].astype(str)
    sp = sp[["seed_id", "site_id", "match_kind", "snap_m"]].drop_duplicates("seed_id")
    d = d.merge(sp, on="seed_id", how="left")

    s1 = s1.copy()
    s1["CWNS_ID"] = s1["CWNS_ID"].astype(str)
    s1["n_sites"] = s1.groupby("CWNS_ID")["site_id"].transform("size")
    d = d.merge(s1[["CWNS_ID", "site_id", "stage1_prob_correct", "site_rank", "n_sites", "sources", "n_origins"]],
                on=["CWNS_ID", "site_id"], how="left")
    best = summ.assign(CWNS_ID=summ["CWNS_ID"].astype(str)).set_index("CWNS_ID")["best_site_id"]
    d["model_choice"] = yn(d["site_id"].notna() & (d["site_id"] == d["CWNS_ID"].map(best)))

    o = out.assign(CWNS_ID=out["CWNS_ID"].astype(str)).set_index("CWNS_ID")
    for c in ["FACILITY_NAME", "STATE_CODE", "pop_served", "status", "status_reason", "loc_basis", "out_lat", "out_lon"]:
        d[c] = d["CWNS_ID"].map(o[c]) if c in o.columns else pd.NA
    verified = d["status"].isin(VERIFIED)
    d["dist_final"] = hav_m(d["lat"], d["lon"], d["out_lat"], d["out_lon"]).round(0)

    scored_plants = set(s1["CWNS_ID"])
    reason = pd.Series("", index=d.index)
    no_plant = ~d["CWNS_ID"].isin(scored_plants)
    reason[no_plant] = ("plant not scored: " + d["status_reason"].fillna("").astype(str)
                        .replace({"": "outside the model's scope"}))
    reason[~no_plant & (d["match_kind"] == "none")] = "no parcel within snap distance of the point"
    reason[~no_plant & (d["match_kind"] != "none") & d["stage1_prob_correct"].isna()] = "site not scored"
    has = d["stage1_prob_correct"].notna()
    reason[has] = ""

    res = pd.DataFrame({
        "cwns_id": d["CWNS_ID"],
        "facility_name": d["FACILITY_NAME"],
        "state": d["STATE_CODE"],
        "pop_served": d["pop_served"],
        "npdes_permit": d["permit_number"],
        "location_type": d["source"],
        "location_description": d["source"].map(lambda s: ICIS_SOURCES[s][0]),
        "stored_in_icis": d["source"].map(lambda s: ICIS_SOURCES[s][1]),
        "icis_lat": pd.to_numeric(d["lat"], errors="coerce").round(6),
        "icis_lon": pd.to_numeric(d["lon"], errors="coerce").round(6),
        "stage1_score": d["stage1_prob_correct"].round(4),
        "meets_accept_threshold": (yn(has & (d["stage1_prob_correct"] >= accept_thr)).where(has, "")
                                   if accept_thr is not None else ""),
        "accept_threshold": round(accept_thr, 4) if accept_thr is not None else np.nan,
        "site_rank": d["site_rank"].astype("Int64"),
        "n_sites": d["n_sites"].astype("Int64"),
        "model_choice": d["model_choice"].where(has, ""),
        "site_sources": d["sources"],
        "site_n_origins": d["n_origins"].astype("Int64"),
        "parcel_match": d["match_kind"],
        "snap_m": pd.to_numeric(d["snap_m"], errors="coerce").round(1),
        "no_score_reason": reason,
        "human_verified": yn(verified),
        "dist_to_verified_m": d["dist_final"].where(verified),
        "verified_agrees": yn(verified & (d["dist_final"] <= AGREE_M)).where(verified, ""),
        "final_lat": pd.to_numeric(d["out_lat"], errors="coerce").round(6),
        "final_lon": pd.to_numeric(d["out_lon"], errors="coerce").round(6),
        "final_basis": d["loc_basis"],
        "dist_to_final_m": d["dist_final"],
        "agrees_with_final": yn(d["dist_final"] <= AGREE_M).where(d["dist_final"].notna(), ""),
        "score_in_sample": yn(verified & has & ~d["CWNS_ID"].isin(holdout_ids)).where(has, ""),
    })
    return res.sort_values(["state", "cwns_id", "npdes_permit", "location_type"]).reset_index(drop=True)


def summarize(t: pd.DataFrame) -> None:
    has = t["stage1_score"].notna()
    print(f"\n{len(t):,} ICIS locations, {t['cwns_id'].nunique():,} plants, {t['npdes_permit'].nunique():,} permits")
    print("by type: " + ", ".join(f"{k} {v:,}" for k, v in t["location_type"].value_counts().items()))
    print(f"scored: {int(has.sum()):,} ({has.mean():.1%})")
    for k, v in t.loc[~has, "no_score_reason"].value_counts().head(8).items():
        print(f"  no score: {v:>6,}  {k}")
    if has.any():
        q = t.loc[has, "stage1_score"].quantile([0.1, 0.25, 0.5, 0.75, 0.9]).round(3).to_dict()
        print(f"score quantiles: {q}")
        print("meets accept threshold: " + ", ".join(
            f"{k} {v:,}" for k, v in t.loc[has, "meets_accept_threshold"].value_counts().items()))
    v = t["human_verified"] == "Y"
    print(f"human-verified plants' points: {int(v.sum()):,}; within {AGREE_M:.0f} m of the reviewer's location: "
          f"{int((t['verified_agrees'] == 'Y').sum()):,}")
    if (v & has).any():
        print("verified points, share agreeing with the reviewer by score band (in-sample scores included):")
        b = pd.cut(t.loc[v & has, "stage1_score"], [0, 0.25, 0.5, 0.75, 0.9, 1.0001], right=False)
        print((t.loc[v & has].groupby(b, observed=True)["verified_agrees"]
               .agg(n="size", agree=lambda s: (s == "Y").mean())).round(3).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    if not C.MULTI:
        sys.exit("Run in multi-source mode (TPQA_SEED_MODE=multi): ICIS locations are scored only there.")
    import joblib
    import seed_sites as SS

    seeds = pd.read_csv(C.SEEDS_CSV, dtype={"cwns_id": str, "permit_number": str}, low_memory=False)
    _, sp = SS.load_sites()
    s1 = pd.read_parquet(C.INFERENCE_DIR / "stage1_sites.parquet")
    summ_path = C.INFERENCE_DIR / "plant_summary_reranked.parquet"
    summ = pd.read_parquet(summ_path if summ_path.exists() else C.INFERENCE_DIR / "plant_summary.parquet",
                           columns=["CWNS_ID", "best_site_id"])
    out = pd.read_parquet(C.OUTPUT_DIR / "cwns_corrected_locations.parquet")
    hp = C.DATA_DIR / "holdout" / "holdout_manifest.parquet"
    holdout = set(pd.read_parquet(hp)["CWNS_ID"].astype(str)) if hp.exists() else set()
    tp = C.MODELS_DIR / "stage1_accept_threshold.joblib"
    thr = float(joblib.load(tp)) if tp.exists() else None
    print(f"seeds {C.SEEDS_CSV}\nstage1 sites {len(s1):,}\n13 output built {out['built'].iloc[0] if 'built' in out else '?'}"
          f"\naccept threshold {thr}")

    t = build_table(seeds, sp, s1, summ, out, holdout, thr)
    summarize(t)
    od = Path(args.out_dir) if args.out_dir else C.ROOT / "diagnostics" / "exports"
    od.mkdir(parents=True, exist_ok=True)
    p = od / f"icis_location_scores_{date.today():%Y%m%d}.csv"
    t.to_csv(p, index=False)
    pd.DataFrame(COLUMNS, columns=["column", "meaning"]).to_csv(od / "icis_location_scores_columns.csv", index=False)
    print(f"\nWritten: {p}\n         {od / 'icis_location_scores_columns.csv'}")


if __name__ == "__main__":
    main()
