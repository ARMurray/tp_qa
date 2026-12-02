"""
reopen_plants.py
================
Reopens reviewed plants so they can be reviewed again in the app -- the way
to correct a saved verdict that was wrong. The app itself refuses a second
verdict on a plant (409), on purpose: a verdict is not changed by accident.

    python -m sync.reopen_plants --round 7 37005301003 17009403002 --reason "audit adjudication"
    python -m sync.reopen_plants --round 7 37005301003 --dry-run

For each plant it:
  - appends the verdict being replaced to data/outgoing/reopened_plants.csv
    (committed: the record of what was changed, when and why);
  - clears the verdict columns and sets reviewed = 0, so the app serves the
    plant again in that round (Plant list or Next);
  - removes it from export_log, so the next push_review_log / close_round
    exports the new verdict (the round's review log keeps one row per plant,
    the newest).

Then: review the plants in the app, and close the round again
(`python -m sync.close_round --round N --skip-tiles`), which writes the new
verdicts to the master over the old ones.
"""
import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from backend import db

VERDICT_COLS = ["plant_verdict", "selected_ll_uuid", "site_ll_uuids", "candidate_rank", "truth_rank",
                "truth_latitude", "truth_longitude", "confirmation_type", "reviewer_notes",
                "reviewed_at", "reviewer"]
LOG_NAME = "reopened_plants.csv"


def reopen(conn, review_round: int, cwns_ids: list[str], reason: str, dry_run: bool = False,
           log_path: Path | None = None) -> pd.DataFrame:
    log_path = log_path or (C.OUTGOING_DIR / LOG_NAME)
    marks = ",".join("?" * len(cwns_ids))
    rows = pd.read_sql_query(
        f"SELECT cwns_id, review_round, reviewed, {', '.join(VERDICT_COLS)} FROM plants "
        f"WHERE review_round = ? AND cwns_id IN ({marks})", conn, params=[review_round, *cwns_ids])

    missing = sorted(set(cwns_ids) - set(rows["cwns_id"]))
    if missing:
        raise SystemExit(f"Not in round {review_round}: {missing}. Nothing changed.")
    not_reviewed = rows.loc[rows["reviewed"] != 1, "cwns_id"].tolist()
    if not_reviewed:
        raise SystemExit(f"Not reviewed yet, nothing to reopen: {not_reviewed}. Nothing changed.")

    for r in rows.itertuples():
        print(f"  {r.cwns_id}: {r.plant_verdict} (rank {r.candidate_rank}, "
              f"{r.reviewer}, {r.reviewed_at})")
    if dry_run:
        print("--dry-run: nothing changed.")
        return rows

    log = rows.drop(columns="reviewed").assign(
        reopened_at=datetime.now(timezone.utc).isoformat(timespec="seconds"), reason=reason)
    log.to_csv(log_path, mode="a", header=not log_path.exists(), index=False)

    sets = ", ".join(f"{c} = NULL" for c in VERDICT_COLS)
    conn.execute(f"UPDATE plants SET reviewed = 0, {sets} WHERE review_round = ? AND cwns_id IN ({marks})",
                 [review_round, *cwns_ids])
    has_log = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='export_log'").fetchone()
    if has_log:
        conn.execute(f"DELETE FROM export_log WHERE review_round = ? AND cwns_id IN ({marks})",
                     [review_round, *cwns_ids])
    print(f"Reopened {len(rows)} plant(s) in round {review_round}; previous verdicts appended to {log_path.name}.")
    return rows


def main():
    ap = argparse.ArgumentParser(description="Reopen reviewed plants for a second review.")
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("cwns_ids", nargs="+")
    ap.add_argument("--reason", default="", help="why, recorded in reopened_plants.csv")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    with db.get_conn() as conn:
        reopen(conn, a.round, [str(x) for x in a.cwns_ids], a.reason, a.dry_run)


if __name__ == "__main__":
    main()
