"""
webstore.py -- verdicts from the deployed viewer, in a hosted database
=====================================================================
The deployed viewer (Posit Connect) has no app.db: it runs on a server, for
many users. Its verdicts go to one table in a hosted PostgreSQL database
instead (SQLite for local tests), and reach the master only after the owner
accepts them (docs/09_DATA_FLOW.md, "Moderation"):

    deployed viewer --save--> viewer_verdicts (status 'pending')
    owner, work computer:  python -m sync.pull_web_verdicts            (from review_app/)
                           ... --accept <id> / --accept-all / --reject <id>
        accepted -> app.db round 900 (viewer/verdicts.save) -> close_round --round 900

CONNECTION
    VIEWER_DB_URL, e.g. postgresql://user:password@host:5432/dbname?sslmode=require
    (set as an environment variable on the Connect content, never in the
    bundle), or sqlite:///C:/path/web_verdicts.db for a local test.

THE TABLE (created on first use)
    One row per submission. The verdict columns mean exactly what they mean in
    app.db (the verdict record is the contract), plus who and the moderation
    state: pending -> accepted | rejected, or withdrawn (the submitter's undo,
    or replaced by their next verdict on the same plant).

WHAT THE MAP SHOWS
    status() returns the newest pending or accepted verdict per plant in the
    shape viewer/verdicts.status() gives app.db rows, so pending.py draws it as
    "Saved, not yet published" until a rebuilt 13 output reflects it. Plants
    locked in the review app (in a review round) come from the bundle's
    locks.json and are refused, as the local viewer refuses them.
"""
import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

VIEWER_ROUND = 900
VERDICTS = {"reported_correct", "candidate_correct", "truth_outside_candidates", "needs_info"}
COLS = ["cwns_id", "state_code", "plant_verdict", "selected_ll_uuid", "site_ll_uuids", "candidate_rank",
        "truth_latitude", "truth_longitude", "reviewer_notes", "reviewer", "reviewed_at",
        "latitude", "longitude", "reported_ll_uuid", "stage1_prob_correct", "trigger_reason", "pop_served",
        "status", "moderated_by", "moderated_at", "moderation_note"]
_TYPES = {"candidate_rank": "INTEGER", "truth_latitude": "DOUBLE PRECISION", "truth_longitude": "DOUBLE PRECISION",
          "latitude": "DOUBLE PRECISION", "longitude": "DOUBLE PRECISION",
          "stage1_prob_correct": "DOUBLE PRECISION", "pop_served": "DOUBLE PRECISION"}
TABLE = "viewer_verdicts"


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, url: str):
        self.url = url
        u = urlparse(url)
        self.pg = u.scheme.startswith("postgres")
        if not self.pg and u.scheme != "sqlite":
            raise ValueError(f"VIEWER_DB_URL must be postgresql://... or sqlite:///..., got {u.scheme}://")
        self._sqlite_path = url[len("sqlite:///"):] if not self.pg else None
        self.init()

    # -- plumbing -----------------------------------------------------------
    @contextmanager
    def _conn(self):
        if self.pg:
            import psycopg
            c = psycopg.connect(self.url, autocommit=False)
        else:
            c = sqlite3.connect(self._sqlite_path)
        try:
            yield c
        finally:
            c.close()

    def _sql(self, q: str) -> str:
        return q.replace("?", "%s") if self.pg else q

    def _rows(self, cur) -> list[dict]:
        names = [d[0] for d in cur.description]
        return [dict(zip(names, r)) for r in cur.fetchall()]

    def query(self, q: str, params=()) -> list[dict]:
        with self._conn() as c:
            cur = c.cursor()
            cur.execute(self._sql(q), params)
            return self._rows(cur)

    def init(self):
        idcol = "id BIGSERIAL PRIMARY KEY" if self.pg else "id INTEGER PRIMARY KEY AUTOINCREMENT"
        real = "DOUBLE PRECISION" if self.pg else "REAL"
        cols = ", ".join(f"{c} {_TYPES.get(c, 'TEXT').replace('DOUBLE PRECISION', real)}" for c in COLS)
        with self._conn() as c:
            cur = c.cursor()
            cur.execute(f"CREATE TABLE IF NOT EXISTS {TABLE} ({idcol}, {cols})")
            cur.execute(f"CREATE INDEX IF NOT EXISTS {TABLE}_plant ON {TABLE} (cwns_id, status)")
            c.commit()

    # -- what the app needs ---------------------------------------------------
    def status(self) -> dict:
        """{cwns_id: row} -- the newest pending or accepted verdict per plant, shaped like
        verdicts.status()'s app.db rows (viewer=True, review_round 900)."""
        rows = self.query(f"SELECT * FROM {TABLE} WHERE status IN ('pending', 'accepted') ORDER BY id")
        out = {}
        for r in rows:                                  # later ids overwrite earlier ones
            out[str(r["cwns_id"])] = {**r, "review_round": VIEWER_ROUND, "reviewed": 1, "is_holdout": 0,
                                      "viewer": True, "locked": False, "web_id": r["id"],
                                      "web_status": r["status"]}
        return out

    def save(self, row: dict) -> dict:
        """Insert a pending verdict; the same user's earlier pending verdict on the plant is withdrawn."""
        row = {**{c: None for c in COLS}, **row, "status": "pending"}
        with self._conn() as c:
            cur = c.cursor()
            cur.execute(self._sql(f"UPDATE {TABLE} SET status = 'withdrawn', moderated_at = ?, "
                                  f"moderation_note = 'replaced by a newer verdict' "
                                  f"WHERE cwns_id = ? AND reviewer = ? AND status = 'pending'"),
                        (now(), row["cwns_id"], row["reviewer"]))
            cur.execute(self._sql(f"INSERT INTO {TABLE} ({', '.join(COLS)}) VALUES ({', '.join('?' * len(COLS))})"),
                        [row[c] for c in COLS])
            c.commit()
        return row

    def withdraw(self, cwns_id: str, user: str) -> bool:
        """The submitter's undo: withdraws their pending verdict on the plant. Accepted ones stay."""
        with self._conn() as c:
            cur = c.cursor()
            cur.execute(self._sql(f"UPDATE {TABLE} SET status = 'withdrawn', moderated_at = ?, "
                                  f"moderation_note = 'withdrawn by submitter' "
                                  f"WHERE cwns_id = ? AND reviewer = ? AND status = 'pending'"),
                        (now(), cwns_id, user))
            n = cur.rowcount
            c.commit()
        return bool(n)

    # -- moderation (sync/pull_web_verdicts.py) --------------------------------
    def pending(self) -> list[dict]:
        return self.query(f"SELECT * FROM {TABLE} WHERE status = 'pending' ORDER BY id")

    def mark(self, ids: list[int], status: str, by: str, note: str = None) -> int:
        if status not in ("accepted", "rejected") or not ids:
            return 0
        with self._conn() as c:
            cur = c.cursor()
            cur.execute(self._sql(f"UPDATE {TABLE} SET status = ?, moderated_by = ?, moderated_at = ?, "
                                  f"moderation_note = ? WHERE status = 'pending' AND id IN "
                                  f"({', '.join('?' * len(ids))})"),
                        [status, by, now(), note, *ids])
            n = cur.rowcount
            c.commit()
        return n


def from_env():
    url = os.environ.get("VIEWER_DB_URL")
    return Store(url) if url else None


def load_locks(path: Path) -> dict:
    """locks.json written by deploy/stage_bundle.py: plants in a review round (not 900)."""
    if not path or not Path(path).exists():
        return {}
    return json.loads(Path(path).read_text(encoding="utf-8"))
