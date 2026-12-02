"""
score_audit.py
==============
Precision of the automated moves, from a round's blind audit slice, per
stratum and combined with the draw weights.

Round 7 onward (multi-source): 10_build_review_queue.py draws the audit from
13's `moved` plants, stratified by loc_basis -- `stage1_site` (Stage 1
accepted another source's site, 13's stage1_accept_seed) and `stage2` (the
re-ranker's #1). It writes the draw and its weights (eligible / drawn) to
review_app/data/incoming/review_queue_round{N}_audit.csv. Candidate rank 1
of every audit plant is the parcel 13 moved it to (checked below).

WHAT COUNTS (same definitions as calibrate_move_rule.py)
    right            reviewer picked rank 1, or marked the moved-to parcel as
                     part of the plant's site (site_ll_uuids)
    wrong_candidate  reviewer picked another candidate
    truth_outside    the truth is in no candidate
    false_move       the reported (CWNS) location was right: a correct record
                     would be overwritten
    needs_info       undecided; excluded from precision

    Strict: exactly the above, from the verdicts as saved. The report lists
    every non-right plant with the distance from the reviewer's point to the
    moved-to point, so each can be looked at in the viewer.

    Adjudicated: the owner's call on each of those plants after looking again
    (diagnostics/audit_round{N}_adjudication.csv: CWNS_ID, outcome, note),
    e.g. two candidates that are parcels of the same plant, or a saved
    verdict that was itself a mistake. Only plants listed there change.
    Both scores are reported; the adjudicated one is the result.

    Combined precision is the stratified estimate sum(W_h * p_h), W_h = the
    stratum's share of eligible moves; its 95% CI is the normal
    approximation with variance sum(W_h^2 p_h (1 - p_h) / n_h). Per-stratum
    CIs are Wilson.

Inputs are committed files only (the queue, the audit csv, the round's
review log, 13's output in diagnostics/output_multi/), so it runs anywhere
with pandas.

    python score_audit.py --round 7
    python score_audit.py --round 7 --out ../diagnostics/audit_round7.txt
"""
import argparse
import io
import math
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
INCOMING = REPO / "review_app" / "data" / "incoming"
OUTGOING = REPO / "review_app" / "data" / "outgoing"
DIAG = REPO / "correction" / "diagnostics"
OUTPUT = DIAG / "output_multi" / "cwns_corrected_locations.parquet"
WRONG = ["wrong_candidate", "truth_outside", "false_move"]


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (mid - half, mid + half)


def metres(la1, lo1, la2, lo2):
    la1, lo1, la2, lo2 = map(np.radians, [la1, lo1, la2, lo2])
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371000 * np.arcsin(np.sqrt(h))


def in_site(sites, parcel):
    if sites is None or (isinstance(sites, float) and math.isnan(sites)) or not isinstance(parcel, str):
        return False
    return parcel in (sites if isinstance(sites, str) else list(sites))


def outcome(r):
    v = r["plant_verdict"]
    if v == "needs_info" or pd.isna(v):
        return "needs_info"
    if r["in_site"]:
        return "right"
    if v == "candidate_correct":
        return "right" if r["candidate_rank"] == 1 else "wrong_candidate"
    if v == "truth_outside_candidates":
        return "truth_outside"
    if v == "reported_correct":
        return "false_move"
    return "needs_info"


def load(round_):
    ids = {"CWNS_ID": str}
    audit = pd.read_csv(INCOMING / f"review_queue_round{round_}_audit.csv", dtype=ids)
    queue = pd.read_parquet(INCOMING / f"review_queue_round{round_}.parquet")
    queue["CWNS_ID"] = queue["CWNS_ID"].astype(str)
    log = pd.read_parquet(OUTGOING / f"review_log_round{round_}.parquet")
    log["CWNS_ID"] = log.pop("cwns_id").astype(str)
    out = pd.read_parquet(OUTPUT)
    out["CWNS_ID"] = out["CWNS_ID"].astype(str)

    rank1 = queue[queue["candidate_rank"] == 1][["CWNS_ID", "ll_uuid"]].rename(columns={"ll_uuid": "rank1_ll_uuid"})
    d = (audit.merge(log, on="CWNS_ID", how="left")
              .merge(rank1, on="CWNS_ID", how="left")
              .merge(out[["CWNS_ID", "status", "moved_to_ll_uuid", "out_lat", "out_lon", "led_by",
                          "rerank_score"]], on="CWNS_ID", how="left"))
    d["in_site"] = [in_site(s, p) for s, p in zip(d["site_ll_uuids"], d["moved_to_ll_uuid"])]
    d["outcome_strict"] = d.apply(outcome, axis=1)
    d["outcome"] = d["outcome_strict"]
    d["adjudication"] = ""
    adj_path = DIAG / f"audit_round{round_}_adjudication.csv"
    if adj_path.exists():
        adj = pd.read_csv(adj_path, dtype={"CWNS_ID": str}).set_index("CWNS_ID")
        bad = set(adj["outcome"]) - set(["right", "needs_info"] + WRONG)
        unknown = set(adj.index) - set(d["CWNS_ID"])
        if bad or unknown:
            raise SystemExit(f"{adj_path.name}: bad outcomes {bad or ''} / ids not in the audit {unknown or ''}")
        hit = d["CWNS_ID"].isin(adj.index)
        d.loc[hit, "outcome"] = d.loc[hit, "CWNS_ID"].map(adj["outcome"])
        d.loc[hit, "adjudication"] = d.loc[hit, "CWNS_ID"].map(adj["note"]).fillna("")
    d["truth_to_moved_m"] = metres(d["truth_latitude"], d["truth_longitude"], d["out_lat"], d["out_lon"]).round(0)
    return d


def table(d, by):
    rows = []
    for key, g in d.groupby(by, dropna=False):
        dec = g[g["outcome"] != "needs_info"]
        k, n = int((dec["outcome"] == "right").sum()), len(dec)
        lo, hi = wilson(k, n)
        rows.append({by: key, "decided": n, "right": k,
                     **{w: int((dec["outcome"] == w).sum()) for w in WRONG},
                     "needs_info": int((g["outcome"] == "needs_info").sum()),
                     "precision": f"{k / n:.1%}" if n else "-",
                     "wilson_95": f"{lo:.0%}-{hi:.0%}" if n else "-"})
    return pd.DataFrame(rows).to_string(index=False)


def report(round_, target):
    d = load(round_)
    print(f"=== Round {round_} audit: precision of automated moves ===")
    print(f"Model output: {OUTPUT.relative_to(REPO)} (built {pd.read_parquet(OUTPUT, columns=['built'])['built'].iloc[0]})")
    print(f"Audit plants: {len(d)}; reviewed: {int(d['plant_verdict'].notna().sum())}")
    bad = d[d["rank1_ll_uuid"] != d["moved_to_ll_uuid"]]
    print(f"Rank 1 = 13's moved-to parcel: {len(d) - len(bad)} of {len(d)}"
          + ("" if bad.empty else f"  <-- CHECK: {bad['CWNS_ID'].tolist()}"))
    not_moved = d[d["status"] != "moved"]
    if not not_moved.empty:
        print(f"  NOTE: {len(not_moved)} audit plant(s) not 'moved' in the current output: "
              f"{not_moved['CWNS_ID'].tolist()}")

    if (d["adjudication"] != "").any():
        strict = d.assign(outcome=d["outcome_strict"])
        print("\n=== STRICT (verdicts as saved) ===")
        print(table(strict, "audit_stratum"))
        combined(strict, target)
        print(f"\n=== ADJUDICATED ({int((d['adjudication'] != '').sum())} plant(s) re-judged in "
              f"audit_round{round_}_adjudication.csv) ===")
    print("\n--- By stratum ---")
    print(table(d, "audit_stratum"))
    combined(d, target)

    print("\n--- By population band ---")
    print(table(d, "pop_band"))
    print("\n--- By stratum and population band ---")
    d["stratum_band"] = d["audit_stratum"] + " / " + d["pop_band"].astype(str)
    print(table(d, "stratum_band"))
    print("\n--- By the source that led the move ---")
    print(table(d, "led_by"))

    print("\n--- Every plant not right as saved, and how it was judged ---")
    cols = ["CWNS_ID", "audit_stratum", "pop_band", "outcome_strict", "outcome", "candidate_rank",
            "led_by", "moved_m", "truth_to_moved_m", "rerank_score"]
    nr = d[(d["outcome_strict"] != "right") | (d["outcome"] != "right")]
    print(nr[cols].round({"moved_m": 0, "rerank_score": 3}).to_string(index=False))
    for _, r in nr.iterrows():
        if r["adjudication"]:
            print(f"  {r['CWNS_ID']}: {r['adjudication']}")


def combined(d, target):
    est, var, rows = 0.0, 0.0, []
    strata = d.groupby("audit_stratum")
    total = sum(int(g["stratum_eligible"].iloc[0]) for _, g in strata)
    for s, g in strata:
        dec = g[g["outcome"] != "needs_info"]
        n = len(dec)
        p = (dec["outcome"] == "right").mean() if n else float("nan")
        W = int(g["stratum_eligible"].iloc[0]) / total
        est += W * p
        var += W * W * p * (1 - p) / n if n else 0
        rows.append(f"  {s}: eligible {int(g['stratum_eligible'].iloc[0]):,}, W = {W:.3f}, p = {p:.1%}")
    se = math.sqrt(var)
    print(f"\n--- Combined (weighted by eligible moves, {total:,}) ---")
    print("\n".join(rows))
    lo, hi = est - 1.96 * se, min(1.0, est + 1.96 * se)
    print(f"  precision {est:.1%}, 95% CI {lo:.1%}-{hi:.1%}  "
          f"(target > {target:.0%} on the lower bound: {'MET' if lo > target else 'NOT MET'})")
    print(f"  expected wrong moves nationally: about {round((1 - est) * total):,} of {total:,}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[3])
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--target", type=float, default=0.90)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    buf = io.StringIO()
    with redirect_stdout(buf):
        report(a.round, a.target)
    text = buf.getvalue()
    print(text, end="")
    if a.out:
        a.out.write_text(text, encoding="utf-8")
        print(f"\nwritten: {a.out}")


if __name__ == "__main__":
    main()
