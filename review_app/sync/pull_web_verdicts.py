"""
pull_web_verdicts.py
====================
Moderation of verdicts from the deployed viewer (Posit Connect). They wait in
the hosted database as 'pending' (viewer/webstore.py) until you accept or
reject them here; accepted ones are written into app.db as round 900, exactly
like a verdict saved in the local viewer, and reach the master with

    python -m sync.close_round --round 900

From review_app/, with the same database URL the Connect content uses:

    set TPQA_WEB_DB_URL=postgresql://<user>:<password>@<host>:5432/<db>?sslmode=require   (cmd)
    $env:TPQA_WEB_DB_URL = "postgresql://..."                                              (PowerShell)

    python -m sync.pull_web_verdicts                      # list what is pending
    python -m sync.pull_web_verdicts --accept 12 15       # accept these submissions
    python -m sync.pull_web_verdicts --accept-all
    python -m sync.pull_web_verdicts --reject 13 --note "the lagoon is the other city's plant"

Look at a plant first in the local viewer (http://localhost:8050/#id=<CWNS_ID>).

Accepting keeps the submitter as `reviewer` and the submission time as
`reviewed_at`, and sets queue_slice 'web' (the channel). A plant locked in a
review round is refused and stays pending. Only the newest pending submission
per plant can be accepted at a time (an earlier one would be overwritten).
"""
import argparse
import getpass
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "viewer"))
import verdicts   # noqa: E402  (viewer/verdicts.py: app.db round 900)
import webstore   # noqa: E402


def show(rows):
    if not rows:
        print("Nothing pending.")
        return
    print(f"{len(rows)} pending submission(s):")
    for r in rows:
        where = (f"parcel {r['selected_ll_uuid']}" if r["selected_ll_uuid"]
                 else f"point {r['truth_latitude']:.6f}, {r['truth_longitude']:.6f}" if r["truth_latitude"] is not None
                 else "")
        print(f"  #{r['id']:<5} {r['cwns_id']}  {r['plant_verdict']:<25} {where}")
        print(f"         by {r['reviewer']} at {r['reviewed_at']}"
              + (f" -- {r['reviewer_notes']}" if r["reviewer_notes"] else ""))
        print(f"         http://localhost:8050/#id={r['cwns_id']}")


def main():
    ap = argparse.ArgumentParser(description="Accept or reject deployed-viewer verdicts.")
    ap.add_argument("--db-url", default=os.environ.get("TPQA_WEB_DB_URL"))
    ap.add_argument("--accept", type=int, nargs="*", default=[])
    ap.add_argument("--accept-all", action="store_true")
    ap.add_argument("--reject", type=int, nargs="*", default=[])
    ap.add_argument("--note", default=None, help="recorded with the decision")
    a = ap.parse_args()
    if not a.db_url:
        raise SystemExit("Set TPQA_WEB_DB_URL (or pass --db-url): the database the deployed viewer writes to.")

    store = webstore.Store(a.db_url)
    pend = store.pending()
    by_id = {r["id"]: r for r in pend}
    me = getpass.getuser()

    if a.reject:
        bad = [i for i in a.reject if i not in by_id]
        if bad:
            raise SystemExit(f"not pending: {bad}")
        n = store.mark(a.reject, "rejected", me, a.note)
        print(f"rejected {n}")

    accept = [r["id"] for r in pend] if a.accept_all else a.accept
    accept = [i for i in accept if i not in a.reject]
    if accept:
        bad = [i for i in accept if i not in by_id]
        if bad:
            raise SystemExit(f"not pending: {bad}")
        newest = {}
        for r in pend:
            newest[r["cwns_id"]] = r["id"]
        done = []
        for i in accept:
            r = by_id[i]
            if newest[r["cwns_id"]] != i:
                print(f"  #{i} {r['cwns_id']}: skipped, a newer submission (#{newest[r['cwns_id']]}) is pending")
                continue
            try:
                verdicts.write_row(verdicts.from_web(r))
            except ValueError as e:
                print(f"  #{i} {r['cwns_id']}: refused ({e}); left pending")
                continue
            store.mark([i], "accepted", me, a.note)
            done.append(i)
            print(f"  #{i} {r['cwns_id']}: accepted -> app.db round {verdicts.VIEWER_ROUND}")
        if done:
            print(f"accepted {len(done)}. Next: python -m sync.close_round --round {verdicts.VIEWER_ROUND}")

    if not a.accept and not a.accept_all and not a.reject:
        show(pend)


if __name__ == "__main__":
    main()
