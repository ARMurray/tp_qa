"""
stage_bundle.py
===============
Assembles a self-contained, read-only copy of the viewer for Posit Connect
(DMAP): the app code plus every file it reads, in one folder. From viewer/,
after build_parcel_bundle.py:

    python deploy/stage_bundle.py                    # -> deploy/build/connect_bundle/
    python app.py --port 8060   (from that folder)   # try it locally first

THE FOLDER
    app.py build_data.py explore.py pending.py verdicts.py www/
    requirements.txt          pinned to the versions installed here
    data/bundle.json          {"readonly": true, ...} -- the switch build_data
                              looks for: paths below, bundled parcels, no saving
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
CODE = ["app.py", "build_data.py", "explore.py", "pending.py", "verdicts.py"]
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

    if a.out.exists():
        shutil.rmtree(a.out)
    (a.out / "data" / "review_logs").mkdir(parents=True)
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
    meta = {"readonly": True, "output_built": built, "output_from": f"{share.parent.name}/{share.name}",
            "master_layer": build_data.latest_master_layer(), "git_commit": git_commit(),
            "staged_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (a.out / "data" / "bundle.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    reqs = []
    for p in PACKAGES:
        try:
            reqs.append(f"{p}=={metadata.version(p)}")
        except metadata.PackageNotFoundError:
            raise SystemExit(f"{p} is not installed here; install it so the bundle can pin its version")
    (a.out / "requirements.txt").write_text("\n".join(reqs) + "\n", encoding="utf-8")

    size = sum(f.stat().st_size for f in a.out.rglob("*") if f.is_file())
    print(f"staged {a.out}  ({size / 1e6:,.0f} MB)")
    print(json.dumps(meta, indent=2))
    print(f"review logs: {len(logs)}; Python here: {sys.version.split()[0]}")
    print("\nTry it:   cd", a.out, "&& python app.py --port 8060")
    print("Deploy:   rsconnect deploy fastapi --entrypoint app:app "
          "--title \"CWNS Treatment Plant Locations\" -n <server-nickname>", a.out)


if __name__ == "__main__":
    main()
