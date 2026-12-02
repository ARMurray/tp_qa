"""
build_survey_uncertain.py
=========================
The updated "uncertain locations" table for the CWNS survey (2026-12-02).

BACKGROUND
    For the next CWNS survey the contractor received one table, built from
    13's output of 2026-10-05 (exports/cwns_survey/sent_to_contractor_
    13output_20261005.csv), carrying two flags by status:
        moved       moved, verified_corrected        (1,667) -- list now CLOSED
        uncertain   flagged_not_moved, reviewed_unresolved (4,654)
    The uncertain flag lives in a relational table that can still be
    replaced. This rebuilds it from the current 13 output.

WHO GOES IN (owner's decisions, 2026-12-02)
    survey_reason
      low_confidence          today flagged_not_moved / reviewed_unresolved:
                              the model could not confirm or place it
      new_location_model      today 'moved' (high confidence), not on the
                              moved list -- the list is closed, so states are
                              asked to check, with our location
      new_location_reviewer   today verified_corrected by a reviewer, not on
                              the moved list -- same
      moved_list_superseded   on the moved list, but today's confident
                              location is > 250 m from the one sent (often the
                              reported point was right after all)
    Left out: plants whose reported location is confirmed today (verified_
    correct, kept_*), moved-list plants whose location still stands (within
    250 m), and not_assessed plants (never flagged; population <= 100 or no
    imagery).

COLUMNS
    The sent file's columns, in its order, from today's output (out_lat /
    out_lon = our best location: the reported point for low_confidence,
    else the new location), then survey_reason, sent_flag_20261005 (moved /
    uncertain / not sent) and dist_from_sent_m.

    python build_survey_uncertain.py            # writes exports/cwns_survey/uncertain_locations_<built>.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
DIAG = REPO / "correction" / "diagnostics"
SENT = DIAG / "exports" / "cwns_survey" / "sent_to_contractor_13output_20261005.csv"
OUTPUT = DIAG / "output_multi" / "cwns_corrected_locations.parquet"
MASTER = REPO / "correction" / "data" / "training" / "Updates.gpkg"
SUPERSEDE_M = 250
LOW = {"flagged_not_moved", "reviewed_unresolved"}
SENT_MOVED = {"moved", "verified_corrected"}
COLS = ["CWNS_ID", "STATE_CODE", "FACILITY_NAME", "status", "status_reason", "reported_lat", "reported_lon",
        "out_lat", "out_lon", "moved_m", "built"]


def metres(la1, lo1, la2, lo2):
    la1, lo1, la2, lo2 = (np.radians(pd.to_numeric(x, errors="coerce")) for x in (la1, lo1, la2, lo2))
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371000 * np.arcsin(np.sqrt(h))


def master_names() -> dict:
    """Facility names from the master (the sent file's names lost some characters, e.g. dashes)."""
    import sqlite3
    with sqlite3.connect(f"file:{MASTER.as_posix()}?mode=ro", uri=True) as c:
        layer = sorted(r[0] for r in c.execute("SELECT table_name FROM gpkg_contents")
                       if r[0].startswith("CWNS_Locations_"))[-1]
        m = pd.read_sql(f'SELECT CWNS_ID, FACILITY_NAME FROM "{layer}"', c)
    return dict(zip(m["CWNS_ID"].astype(str), m["FACILITY_NAME"]))


def build() -> pd.DataFrame:
    sent = pd.read_csv(SENT, dtype={"CWNS_ID": str}, encoding_errors="replace")
    sent["sent_flag"] = np.where(sent["status"].isin(SENT_MOVED), "moved", "uncertain")
    o = pd.read_parquet(OUTPUT)
    o["CWNS_ID"] = o["CWNS_ID"].astype(str)
    names = master_names()
    if "FACILITY_NAME" not in o.columns:
        o["FACILITY_NAME"] = None
    o["FACILITY_NAME"] = o["CWNS_ID"].map(names).fillna(o["FACILITY_NAME"])

    d = o.merge(sent[["CWNS_ID", "sent_flag", "out_lat", "out_lon"]].rename(
        columns={"out_lat": "sent_lat", "out_lon": "sent_lon"}), on="CWNS_ID", how="left")
    d["sent_flag"] = d["sent_flag"].fillna("not sent")
    d["dist_from_sent_m"] = metres(d["out_lat"], d["out_lon"], d["sent_lat"], d["sent_lon"])

    st, sf = d["status"], d["sent_flag"]
    reason = pd.Series(None, index=d.index, dtype=object)
    reason[st.isin(LOW)] = "low_confidence"
    reason[reason.isna() & (st == "moved") & (sf != "moved")] = "new_location_model"
    reason[reason.isna() & (st == "verified_corrected") & (sf != "moved")] = "new_location_reviewer"
    reason[reason.isna() & (sf == "moved") & (d["dist_from_sent_m"] > SUPERSEDE_M)] = "moved_list_superseded"
    d["survey_reason"] = reason

    out = d[d["survey_reason"].notna()].copy()
    out = out[COLS + ["survey_reason", "sent_flag", "dist_from_sent_m"]].rename(
        columns={"sent_flag": "sent_flag_20261005"})
    out.loc[out["sent_flag_20261005"] == "not sent", "dist_from_sent_m"] = np.nan
    out["dist_from_sent_m"] = out["dist_from_sent_m"].round(0)
    return out.sort_values(["STATE_CODE", "CWNS_ID"]).reset_index(drop=True), d


def main():
    ap = argparse.ArgumentParser(description="Updated uncertain-locations table for the CWNS survey.")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    out, d = build()
    built = str(out["built"].iloc[0]).replace("-", "")
    path = a.out or SENT.parent / f"uncertain_locations_{built}.csv"
    # as the sent file: UTF-8 without a byte-order mark, CRLF line ends
    out.to_csv(path, index=False, encoding="utf-8", lineterminator="\r\n", float_format="%.6f")

    print(f"wrote {path.relative_to(REPO) if path.is_relative_to(REPO) else path}: {len(out):,} plants "
          f"(sent uncertain table: 4,654)")
    print("\nby reason x what was sent on 2026-10-05:")
    print(pd.crosstab(out["survey_reason"], out["sent_flag_20261005"], margins=True).to_string())
    dropped = d[(d["sent_flag"] == "uncertain") & d["survey_reason"].isna()]
    print(f"\nsent as uncertain, dropped now (reported location confirmed): {len(dropped):,} -- "
          + ", ".join(f"{k} {v:,}" for k, v in dropped["status"].value_counts().items()))
    sup = out[out["survey_reason"] == "moved_list_superseded"]
    print(f"moved list superseded: {len(sup):,} -- today " +
          ", ".join(f"{k} {v:,}" for k, v in sup["status"].value_counts().items()))
    print("\nby state (top 10): " + ", ".join(f"{k} {v:,}" for k, v in out["STATE_CODE"].value_counts().head(10).items()))


if __name__ == "__main__":
    main()
