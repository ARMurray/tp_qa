"""sync/reopen_plants.py on a synthetic app.db. From review_app/:
    python tests/test_reopen.py"""
import sqlite3
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sync.reopen_plants import reopen, VERDICT_COLS

tmp = Path(tempfile.mkdtemp())
conn = sqlite3.connect(tmp / "app.db")
conn.execute(f"CREATE TABLE plants (cwns_id TEXT, review_round INTEGER, reviewed INTEGER, "
             f"{', '.join(c + ' TEXT' for c in VERDICT_COLS)})")
conn.execute("CREATE TABLE export_log (cwns_id TEXT, review_round INTEGER, exported_at TEXT)")
rows = [("P1", 7, 1, "reported_correct"), ("P2", 7, 1, "candidate_correct"), ("P3", 7, 1, "candidate_correct"),
        ("P4", 7, 0, None), ("P1", 6, 1, "candidate_correct")]
for cid, rnd, rev, v in rows:
    conn.execute("INSERT INTO plants (cwns_id, review_round, reviewed, plant_verdict, candidate_rank, reviewer) "
                 "VALUES (?,?,?,?,?,?)", (cid, rnd, rev, v, "2" if v else None, "A" if v else None))
    if rev:
        conn.execute("INSERT INTO export_log VALUES (?,?,?)", (cid, rnd, "t"))
log = tmp / "reopened_plants.csv"

# refusals change nothing
for ids in (["P1", "NOPE"], ["P4"]):
    try:
        reopen(conn, 7, ids, "x", log_path=log)
        raise AssertionError("should have refused")
    except SystemExit:
        pass
assert not log.exists()

reopen(conn, 7, ["P1", "P2"], "audit adjudication", dry_run=True, log_path=log)
assert not log.exists() and conn.execute("SELECT SUM(reviewed) FROM plants WHERE review_round=7").fetchone()[0] == 3

reopen(conn, 7, ["P1", "P2"], "audit adjudication", log_path=log)
p = pd.read_sql("SELECT * FROM plants", conn)
r7 = p[p.review_round == 7].set_index("cwns_id")
assert r7.loc["P1", "reviewed"] == 0 and r7.loc["P2", "reviewed"] == 0 and r7.loc["P3", "reviewed"] == 1
assert r7.loc[["P1", "P2"], VERDICT_COLS].isna().all().all()
assert p[(p.review_round == 6)].iloc[0]["plant_verdict"] == "candidate_correct"        # other round untouched
el = pd.read_sql("SELECT * FROM export_log", conn)
assert set(map(tuple, el[["cwns_id", "review_round"]].values)) == {("P3", 7), ("P1", 6)}
L = pd.read_csv(log)
assert list(L.cwns_id) == ["P1", "P2"] and list(L.plant_verdict) == ["reported_correct", "candidate_correct"]
assert (L.reason == "audit adjudication").all() and L.reopened_at.notna().all()

reopen(conn, 7, ["P3"], "second", log_path=log)                                       # appends, one header
assert len(pd.read_csv(log)) == 3
print("reopen tests passed")
