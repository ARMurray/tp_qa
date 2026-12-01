"""export_icis_scores: one row per NPDES permit, no CWNS columns, permits linked to several plants collapsed.
Synthetic frames only.
    python correction/tests/test_export_icis.py"""
import os
import sys
from pathlib import Path

import pandas as pd

os.environ.setdefault("TPQA_SEED_MODE", "multi")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
import export_icis_scores as X

D = 0.001  # ~111 m of latitude

# P1: shared by A (collection system, not confirmed, low score) and B (model-confirmed ~100 m away);
#     one influent point linked to both plants, ~1.1 km from B's location.
# P2: plant C, no parcel under the point, not confirmed; no features.
# P3: plant E, reviewer-confirmed ~555 m away; one feature on the confirmed location.
seeds = pd.DataFrame([
    ("s1", "A", "icis_fac_frs", 40.0, -83.0, "P1"),
    ("s2", "B", "icis_fac_frs", 40.0, -83.0, "P1"),
    ("s3", "A", "icis_feat_INF", 40.0 + 10 * D, -83.0, "P1"),
    ("s4", "B", "icis_feat_INF", 40.0 + 10 * D, -83.0, "P1"),
    ("s5", "C", "icis_fac_frs", 41.0, -83.0, "P2"),
    ("s6", "E", "icis_fac_frs", 42.0, -83.0, "P3"),
    ("s7", "E", "icis_feat_INO", 42.0 + 5 * D, -83.0, "P3"),
    ("s8", "E", "icis_fac_addr", 42.0, -83.0, "P3"),   # our geocode: left out
    ("s9", "E", "cwns_point", 42.0, -83.0, ""),
], columns=["seed_id", "cwns_id", "source", "lat", "lon", "permit_number"])
sp = pd.DataFrame({"seed_id": ["s1", "s2", "s3", "s4", "s5", "s6", "s7"],
                   "site_id": ["a1", "b1", "a1", "b1", None, "e1", "e1"],
                   "match_kind": ["inside", "inside", "inside", "inside", "none", "inside", "inside"]})
s1 = pd.DataFrame({"CWNS_ID": ["A", "B", "C", "E"], "site_id": ["a1", "b1", "c9", "e1"],
                   "stage1_prob_correct": [0.10, 0.90, 0.5, 0.20]})
out = pd.DataFrame({"CWNS_ID": ["A", "B", "C", "E"], "STATE_CODE": ["OH", "OH", "OH", "IN"],
                    "status": ["flagged_not_moved", "moved", "flagged_not_moved", "verified_corrected"],
                    "status_reason": [""] * 4,
                    "out_lat": [40.5, 40.0 + 0.9 * D, 41.0, 42.0 + 5 * D], "out_lon": [-83.0] * 4})
permits = pd.DataFrame({"EXTERNAL_PERMIT_NMBR": ["P1", "P2", "P3"], "FACILITY_NAME": ["Town WWTP", "", "Lagoon"],
                        "CITY": ["Town", "", "Ville"], "STATE_CODE": ["OH", "", "IN"]})

pts = X.score_points(seeds, sp, s1, out)
assert set(pts["source"]) == {"icis_fac_frs", "icis_feat_INF", "icis_feat_INO"}
t = X.per_permit(pts, permits)
assert list(t.columns) == [c for c, _ in X.COLUMNS], t.columns
assert t["npdes_permit"].is_unique and len(t) == 3
assert not any("cwns" in c.lower() for c in t.columns)
r = t.set_index("npdes_permit")

# P1: the confirmed plant B is chosen, not the unconfirmed A; its score, its location
assert r.at["P1", "confirmed_by"] == "model" and r.at["P1", "stage1_score"] == 0.9
assert r.at["P1", "correction_made"] == "N" and 90 < r.at["P1", "distance_m"] < 110
assert r.at["P1", "facility_name"] == "Town WWTP" and r.at["P1", "state"] == "OH"
assert r.at["P1", "n_features"] == 1 and r.at["P1", "n_features_over_250m"] == 1   # one point, not two

# P2: no parcel, not confirmed; ICIS name blank, state falls back to the plant's
assert pd.isna(r.at["P2", "stage1_score"]) and r.at["P2", "no_score_reason"] == "no land parcel within 100 m of the point"
assert r.at["P2", "correction_made"] == "" and pd.isna(r.at["P2", "corrected_lat"])
assert pd.isna(r.at["P2", "n_features_over_250m"]) and r.at["P2", "n_features"] == 0
assert r.at["P2", "state"] == "OH"

# P3: reviewer, ~555 m -> Y; the feature sits on the confirmed location
assert r.at["P3", "confirmed_by"] == "reviewer" and r.at["P3", "correction_made"] == "Y"
assert r.at["P3", "n_features"] == 1 and r.at["P3", "n_features_over_250m"] == 0

X.summarize(t, pts)
print("export_icis tests passed")
