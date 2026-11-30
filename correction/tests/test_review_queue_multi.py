"""10_build_review_queue in multi mode: the reported parcel, Stage 1 seed-site accepts as candidate_pick
tasks, and the audit stratified by move type. Synthetic frames only (no parcel store).
    python correction/tests/test_review_queue_multi.py"""
import importlib.util
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("TPQA_SEED_MODE", "multi")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
import config as C

spec = importlib.util.spec_from_file_location("q10", HERE.parent / "scripts" / "10_build_review_queue.py")
Q = importlib.util.module_from_spec(spec)
spec.loader.exec_module(Q)


def summary():
    # A: Stage 1 accepted an ICIS site (seed-site accept -> moved by 13)
    # B: Stage 1 accepted the CWNS point's site (kept_model)
    # D: flagged to Stage 2
    return pd.DataFrame({
        "CWNS_ID": ["A", "B", "D"], "STATE_CODE": ["OH"] * 3,
        "LATITUDE": [40.0, 41.0, 42.0], "LONGITUDE": [-83.0, -83.0, -83.0],
        "reported_ll_uuid": ["pA_icis", "pB_cwns", "pD_best"],
        "trigger_reason": ["none", "none", "low_confidence"],
        "accepted_site_id": ["sA2", "sB1", None],
        "accepted_sources": ["icis_fac_frs", "cwns_point+cwns_addr", None],
        "n_candidates": [0, 0, 3],
    })


def main():
    ps = summary()
    assert Q.seed_accept_ids(ps) == {"A"}, Q.seed_accept_ids(ps)

    cwns_parcel = pd.Series({"A": "pA_cwns", "B": "pB_cwns"})   # D's CWNS point is on no parcel
    ps2 = Q.apply_multi_reported(ps, cwns_parcel)
    assert ps2.set_index("CWNS_ID")["reported_ll_uuid"].to_dict() == {"A": "pA_cwns", "B": "pB_cwns", "D": None} \
        or pd.isna(ps2.set_index("CWNS_ID").loc["D", "reported_ll_uuid"])
    assert ps2.set_index("CWNS_ID").loc["A", "stage1_best_ll_uuid"] == "pA_icis"

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for attr in ("OD_CAND_TRAIN_DIR", "OD_CAND_DIR", "OD_CAND_QUEUE_DIR", "OD_SEED_SITES_DIR"):
            setattr(C, attr, tmp / attr.lower())
        sites = pd.DataFrame({
            "CWNS_ID": ["A"] * 4,
            "site_id": ["sA1", "sA2", "sA3", "sA4"],
            "rep_ll_uuid": ["pA_cwns", "pA_icis", "pA_addr", "pA_icis"],   # sA4 shares sA2's parcel
            "sources": ["cwns_point", "icis_fac_frs", "cwns_addr", "icis_feat_INF"],
            "stage1_prob_correct": [0.95, 0.90, 0.40, 0.20],
            "osm_site": [False, True, False, False],
            "site_lat": [40.0, 40.01, 40.02, 40.01], "site_lon": [-83.0] * 4,
        })
        rows = Q.build_site_pick_rows(ps2, sites, {"A"})
        # the CWNS point's parcel is not a candidate; the accepted site is #1 even though sA1 scored higher;
        # a parcel shared by two sites appears once
        assert rows["ll_uuid"].tolist() == ["pA_icis", "pA_addr"], rows["ll_uuid"].tolist()
        assert rows["candidate_rank"].tolist() == [1, 2]
        assert (rows["review_task"] == "candidate_pick").all() and (rows["site_task"] == "site_pick").all()
        assert rows["stage2a_score"].isna().all()
        assert 1000 < rows["distance_m"].iloc[0] < 1200, rows["distance_m"].iloc[0]   # ~1.1 km north
        assert rows["od_ran"].isna().all()    # no 01e output -> 'not run', not zero

        # ---- audit: stratified by loc_basis, weights = eligible / drawn ----
        C.OUTPUT_DIR = tmp / "output"
        C.OUTPUT_DIR.mkdir()
        n1, n2 = 300, 100
        ids1 = [f"s{i:03d}" for i in range(n1)]
        ids2 = [f"m{i:03d}" for i in range(n2)]
        out = pd.DataFrame({
            "CWNS_ID": ids1 + ids2 + ["k1"],
            "status": ["moved"] * (n1 + n2) + ["kept_model"],
            "loc_basis": ["stage1_accept_seed"] * n1 + ["stage2_move"] * n2 + ["stage1_accept"],
            "move_cutoff": 0.95, "pop_band": ">1k", "moved_m": 500.0,
        })
        out.to_parquet(C.OUTPUT_DIR / "cwns_corrected_locations.parquet")
        allp = pd.DataFrame({"CWNS_ID": ids1 + ids2 + ["k1"]})
        holdout = {"s000", "m000"}
        pickable = set(ids1[:-10]) | set(ids2)       # 10 seed accepts with nothing to show
        chosen, side = Q.draw_audit(40, allp, pickable, holdout, tmp / "missing.parquet",
                                    np.random.default_rng(1), False, 0.5)
        by = side.groupby("audit_stratum")
        assert by.size().to_dict() == {"stage1_site": 20, "stage2": 20}, by.size().to_dict()
        assert not chosen & holdout and chosen <= pickable
        w = by["weight"].first().to_dict()
        assert abs(w["stage1_site"] - (n1 - 10 - 1) / 20) < 1e-9 and abs(w["stage2"] - (n2 - 1) / 20) < 1e-9, w
        # same seed, same draw
        chosen2, _ = Q.draw_audit(40, allp, pickable, holdout, tmp / "missing.parquet",
                                  np.random.default_rng(1), False, 0.5)
        assert chosen == chosen2
        # uneven split
        _, side3 = Q.draw_audit(30, allp, pickable, holdout, tmp / "missing.parquet",
                                np.random.default_rng(2), False, 0.2)
        assert side3["audit_stratum"].value_counts().to_dict() == {"stage1_site": 24, "stage2": 6}

    print("ok")


if __name__ == "__main__":
    main()
