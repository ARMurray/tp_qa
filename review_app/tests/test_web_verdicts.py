"""Deployed-viewer verdicts: viewer/webstore.py on SQLite, and accepting them into app.db round 900
(viewer/verdicts.from_web + write_row, used by sync/pull_web_verdicts.py). Synthetic data only. From review_app/:
    python tests/test_web_verdicts.py"""
import os
import sqlite3
import sys
import tempfile
from pathlib import Path

tmp = Path(tempfile.mkdtemp())
os.environ["VIEWER_APP_DB"] = str(tmp / "app.db")          # verdicts.py writes here, not the real app.db
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "viewer"))
import verdicts   # noqa: E402
import webstore   # noqa: E402

store = webstore.Store(f"sqlite:///{(tmp / 'web.db').as_posix()}")
plant = {"state": "IL", "rlat": 39.0, "rlon": -88.7, "rparcel": "R1", "s1": 0.2, "reason": "low_confidence",
         "pop": 701, "status": "moved"}
cands = [{"parcel": "P1", "rank": 1}, {"parcel": "P2", "rank": 2}]


def submit(user, verdict="candidate_correct", parcel="P1", pid="A1", **kw):
    row = verdicts.build_row({"cwns_id": pid, "verdict": verdict, "parcel": parcel, **kw}, plant, cands,
                             reviewer=user)
    assert row["reviewer"] == user and row["candidate_rank"] == (1 if parcel == "P1" else 2 if parcel == "P2" else None)
    return store.save({k: v for k, v in row.items() if k in webstore.COLS})


# --- submissions, replacement, withdrawal
submit("alice", parcel="P2")
submit("alice", parcel="P1")                      # replaces alice's earlier pending one
submit("bob", verdict="truth_outside_candidates", parcel=None, lat=39.01, lon=-88.71, pid="B1", notes="lagoon")
rows = store.query("SELECT id, cwns_id, reviewer, status, selected_ll_uuid FROM viewer_verdicts ORDER BY id")
assert [r["status"] for r in rows] == ["withdrawn", "pending", "pending"], rows
st = store.status()
assert set(st) == {"A1", "B1"} and st["A1"]["selected_ll_uuid"] == "P1" and st["A1"]["viewer"] and st["A1"]["reviewed"] == 1
assert st["B1"]["truth_latitude"] == 39.01 and st["B1"]["reviewer_notes"] == "lagoon"
assert not store.withdraw("B1", "alice")          # only the submitter can withdraw
assert store.withdraw("B1", "bob") and "B1" not in store.status()
submit("bob", verdict="reported_correct", parcel=None, pid="B1")

# --- the overlay sees a web verdict like an app.db one
import pending  # noqa: E402
base = {"A1": {"id": "A1", "status": "moved", "state": "IL", "rlat": 39.0, "rlon": -88.7, "lat": 39.0, "lon": -88.7}}
over = pending.apply(base, store.status(), "2026-12-02", lambda s, u: (39.02, -88.72))
assert over["A1"]["status"] == "pending_corrected" and over["A1"]["lat"] == 39.02

# --- accepting into app.db round 900
pend = {r["cwns_id"]: r for r in store.pending()}
w = verdicts.write_row(verdicts.from_web(pend["A1"]))
store.mark([pend["A1"]["id"]], "accepted", "owner", "looks right")
con = sqlite3.connect(tmp / "app.db")
con.row_factory = sqlite3.Row
r = dict(con.execute("SELECT * FROM plants WHERE cwns_id='A1'").fetchone())
assert r["review_round"] == 900 and r["queue_slice"] == "web" and r["reviewer"] == "alice"
assert r["plant_verdict"] == "candidate_correct" and r["selected_ll_uuid"] == "P1" and r["candidate_rank"] == 1
assert r["reviewed_at"] == pend["A1"]["reviewed_at"] and r["confirmation_type"] == "independent"
assert store.status()["A1"]["web_status"] == "accepted" and [x["cwns_id"] for x in store.pending()] == ["B1"]

# a plant locked in a review round is refused
con.execute("INSERT INTO plants (cwns_id, review_round, reviewed, plant_verdict, review_task, queue_slice) "
            "VALUES ('B1', 7, 1, 'candidate_correct', 'candidate_pick', 'random')")
con.commit()
try:
    verdicts.write_row(verdicts.from_web(store.pending()[0]))
    raise AssertionError("locked plant accepted")
except ValueError as e:
    assert "review round 7" in str(e)
assert store.mark([store.pending()[0]["id"]], "rejected", "owner", "in round 7") == 1 and store.pending() == []
print("web verdict tests passed")
