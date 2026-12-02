"""
stage_bundle.py
===============
Assembles a self-contained copy of the viewer for Posit Connect (DMAP): the
app code plus every file it reads, in one folder. Its verdicts go to a hosted
PostgreSQL database (VIEWER_DB_URL, set on the Connect content), pending the
owner's review (viewer/webstore.py); --readonly stages a copy that saves
nothing. From viewer/, after build_parcel_bundle.py:

    python deploy/stage_bundle.py                    # -> deploy/build/connect_bundle/
    python app.py --port 8060   (from that folder)   # try it locally first

THE FOLDER
    app.py build_data.py explore.py pending.py verdicts.py webstore.py www/
    requirements.txt          pinned to the versions installed here (+ psycopg)
    data/bundle.json          {"verdicts": "web", "readonly": false, ...} -- the
                              switch build_data looks for: paths below, bundled
                              parcels, verdicts to the hosted database
    data/locks.json           plants in a review round (app.db, not 900):
                              refused, as the local viewer refuses them
    data/cwns_corrected_locations.parquet, cwns_sites.parquet,
         cwns_detections.parquet, viewer_candidates.parquet,
         viewer_objects.parquet  13's output (output_multi/)
    data/Updates.gpkg         the master: names, cities, owner type
    data/review_logs/         review history per plant
    data/viewer_parcels.parquet  from build_parcel_bundle.py

Nothing in it reaches back to the repo, the Regrid mirror or app.db.
deploy/build/ is gitignored; the bundle is rebuilt from the repo each time.
"""
import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

VIEWER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VIEWER))
import build_data  # noqa: E402
import explore     # noqa: E402

OUT_DEFAULT = VIEWER / "deploy" / "build" / "connect_bundle"
PARCELS_DEFAULT = VIEWER / "deploy" / "build" / "viewer_parcels.parquet"
CODE = ["app.py", "build_data.py", "explore.py", "pending.py", "verdicts.py", "webstore.py"]
# what the deployed app imports (h3 is only for the live mirror; not needed)
PACKAGES = ["starlette", "uvicorn", "pandas", "numpy", "pyarrow", "geopandas", "pyogrio", "shapely", "duckdb"]


def git_commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(VIEWER), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def main():
    ap = argparse.ArgumentParser(description="Stage a read-only viewer bundle for Posit Connect.")
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--parcels", type=Path, default=PARCELS_DEFAULT)
    ap.add_argument("--readonly", action="store_true", help="a copy that saves no verdicts")
    ap.add_argument("--connect-python", default=None, metavar="X.Y",
                    help="Connect's Python when it differs from this one (e.g. 3.14): writes .python-version "
                         "for rsconnect and loosens the pins to >= the version here, < its next major, so "
                         "Connect installs releases built for its Python")
    a = ap.parse_args()
    if build_data.BUNDLE_DIR:
        raise SystemExit("Run this from the repo's viewer/, not from a staged bundle.")
    if not a.parcels.exists():
        raise SystemExit(f"{a.parcels} not found -- run deploy/build_parcel_bundle.py first.")

    share = build_data.SHARE
    data_files = {
        "cwns_corrected_locations.parquet": build_data.OUTPUT_PARQUET,
        "cwns_sites.parquet": build_data.SITES_PARQUET,
        "cwns_detections.parquet": build_data.DETECTIONS_PARQUET,
        "viewer_candidates.parquet": explore.CANDS_PARQUET,
        "viewer_objects.parquet": explore.OBJECTS_PARQUET,
        "Updates.gpkg": build_data.MASTER_GPKG,
        "viewer_parcels.parquet": a.parcels,
    }
    missing = [str(p) for p in data_files.values() if not Path(p).exists()]
    if missing:
        raise SystemExit("missing input(s):\n  " + "\n  ".join(missing))

    # Publishing tools keep which Connect content this folder deploys to inside it: rsconnect in
    # rsconnect-python/, Positron's Publisher in .posit/ (its configuration and deployment record).
    # Wiping them made every redeploy a NEW content item without the old one's VIEWER_DB_URL; carry
    # them over (2026-12-02).
    carried = []
    for name in ("rsconnect-python", ".posit"):
        keep, saved = a.out / name, a.out.parent / f"_{name.strip('.')}.keep"
        if saved.exists():
            shutil.rmtree(saved)
        if keep.exists():
            shutil.move(str(keep), str(saved))
            carried.append((saved, keep))
    if a.out.exists():
        shutil.rmtree(a.out)
    (a.out / "data" / "review_logs").mkdir(parents=True)
    for saved, keep in carried:
        shutil.move(str(saved), str(keep))
    for f in CODE:
        shutil.copy2(VIEWER / f, a.out / f)
    shutil.copytree(VIEWER / "www", a.out / "www")
    for name, src in data_files.items():
        shutil.copy2(src, a.out / "data" / name)
    logs = [f for f in sorted(build_data.REVIEW_DIR.glob("review_log_round*.parquet"))
            if f.name[len("review_log_round"):-len(".parquet")].isdigit()]
    for f in logs:
        shutil.copy2(f, a.out / "data" / "review_logs" / f.name)

    import pandas as pd
    built = str(pd.read_parquet(build_data.OUTPUT_PARQUET, columns=["built"])["built"].iloc[0])
    meta = {"readonly": a.readonly, "verdicts": "none" if a.readonly else "web", "output_built": built, "output_from": f"{share.parent.name}/{share.name}",
            "master_layer": build_data.latest_master_layer(), "git_commit": git_commit(),
            "staged_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (a.out / "data" / "bundle.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # locks: plants in a review round, from the review app's app.db (the same rule as verdicts.status)
    import sqlite3
    db = VIEWER.parent / "review_app" / "data" / "app.db"
    locks = {}
    if db.exists():
        con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
        for cid, rnd, rev, v in con.execute("SELECT cwns_id, review_round, reviewed, plant_verdict "
                                            "FROM plants WHERE review_round != 900"):
            locks[str(cid)] = {"review_round": rnd, "reviewed": rev, "plant_verdict": v}
        con.close()
    (a.out / "data" / "locks.json").write_text(json.dumps(locks), encoding="utf-8")

    def pin(name, version):
        """Exact pin for the Python here; with --connect-python, >= this version and < its next major
        (a release this old may have no wheels for a newer Python)."""
        if not a.connect_python:
            return f"{name}=={version}"
        major = int(version.split(".")[0])
        return f"{name}>={version},<{major + 1}"

    reqs = []
    for p in PACKAGES:
        try:
            reqs.append(pin(p, metadata.version(p)))
        except metadata.PackageNotFoundError:
            raise SystemExit(f"{p} is not installed here; install it so the bundle can pin its version")
    if not a.readonly:              # PostgreSQL driver: pinned when installed here, else a floor
        try:
            reqs.append(pin("psycopg[binary]", metadata.version("psycopg")))
        except metadata.PackageNotFoundError:
            reqs.append("psycopg[binary]>=3.2")
    (a.out / "requirements.txt").write_text("\n".join(reqs) + "\n", encoding="utf-8")
    if a.connect_python:
        (a.out / ".python-version").write_text(a.connect_python + "\n", encoding="utf-8")

    size = sum(f.stat().st_size for f in a.out.rglob("*") if f.is_file())
    print(f"staged {a.out}  ({size / 1e6:,.0f} MB)")
    print(json.dumps(meta, indent=2))
    print(f"review logs: {len(logs)}; locked plants: {len(locks)}; Python here: {sys.version.split()[0]}"
          + (f"; for Connect: Python {a.connect_python} (.python-version, loosened pins)" if a.connect_python else ""))
    if not a.readonly:
        print("\nOn the Connect content (Vars panel) set VIEWER_DB_URL =\n"
              "  postgresql://<user>:<password>@<host>:5432/<db>?sslmode=require\n"
              "To try it locally first, set VIEWER_DB_URL=sqlite:///C:/temp/web_verdicts.db")
    print("\nTry it:   cd", a.out, "&& python app.py --port 8060")
    print("Deploy:   rsconnect deploy fastapi --entrypoint app:app "
          "--title \"OWM_Infrastructure_Viewer\" -n <server-nickname>"
          + (f" --override-python-version <Connect's full version, e.g. {a.connect_python}.3>" if a.connect_python else ""),
          a.out)
    print("          (rsconnect-python/ in the folder remembers the content item: redeploys update it)")


if __name__ == "__main__":
    main()
