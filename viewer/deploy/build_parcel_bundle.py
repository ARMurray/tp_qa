"""
build_parcel_bundle.py
======================
The parcels a deployed (read-only) viewer carries instead of the Regrid
mirror. Run on the computer that has the mirror, from viewer/:

    python deploy/build_parcel_bundle.py            # -> deploy/build/viewer_parcels.parquet

WHICH PARCELS
    Every parcel the viewer draws for a plant, nationally:
      - every scored candidate (viewer_candidates.parquet)
      - each plant's reported, CWNS-point, moved-to and re-rank #1 parcel and
        its site parcels (13's output)
      - every parcel a reviewer chose or marked as part of a site (the
        committed review logs)
      - the parcel under every detected object (viewer_objects.parquet)
    About 140k parcels, not the ~150M of the national mirror. The window layer
    of a deployed viewer shows these only ("Candidate parcels").

HOW
    Through explore.Parcels.by_uuids, the same code the local viewer uses, so
    the features (rounded GeoJSON + Regrid attributes) are exactly what it
    would serve. One row per parcel: ll_uuid, state, bounding box, and the
    feature as JSON, sorted by state then latitude so DuckDB's row-group
    statistics narrow a window query.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

VIEWER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VIEWER))
import build_data  # noqa: E402
import explore     # noqa: E402

OUT_DEFAULT = VIEWER / "deploy" / "build" / "viewer_parcels.parquet"
CHUNK = 20000


def _split(v) -> list[str]:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return []
    return [u for u in re.split(r"[;,\s]+", str(v)) if u and u.lower() not in ("nan", "none")]


def wanted() -> pd.DataFrame:
    """(state, ll_uuid) pairs to fetch, deduplicated."""
    rows = []
    c = pd.read_parquet(explore.CANDS_PARQUET, columns=["STATE_CODE", "ll_uuid"])
    rows.append(c.rename(columns={"STATE_CODE": "state"}))

    o = pd.read_parquet(build_data.OUTPUT_PARQUET)
    for col in ("reported_ll_uuid", "cwns_point_ll_uuid", "moved_to_ll_uuid", "rerank_top_ll_uuid"):
        if col in o.columns:
            rows.append(o[["STATE_CODE", col]].rename(columns={"STATE_CODE": "state", col: "ll_uuid"}))
    if "site_parcels" in o.columns:
        rows.append(pd.DataFrame([(s, u) for s, v in zip(o["STATE_CODE"], o["site_parcels"]) for u in _split(v)],
                                 columns=["state", "ll_uuid"]))
    state_of = dict(zip(o["CWNS_ID"].astype(str), o["STATE_CODE"]))

    for f in sorted(build_data.REVIEW_DIR.glob("review_log_round*.parquet")):
        if not re.fullmatch(r"review_log_round\d+\.parquet", f.name):
            continue
        d = pd.read_parquet(f)
        st = d["state_code"] if "state_code" in d.columns else d["cwns_id"].astype(str).map(state_of)
        for col in ("selected_ll_uuid", "reported_ll_uuid", "site_ll_uuids"):
            if col in d.columns:
                rows.append(pd.DataFrame([(s, u) for s, v in zip(st, d[col]) for u in _split(v)],
                                         columns=["state", "ll_uuid"]))

    if explore.OBJECTS_PARQUET.exists():
        ob = pd.read_parquet(explore.OBJECTS_PARQUET, columns=["CWNS_ID", "ll_uuid"])
        rows.append(pd.DataFrame({"state": ob["CWNS_ID"].astype(str).map(state_of), "ll_uuid": ob["ll_uuid"]}))

    w = pd.concat(rows, ignore_index=True).dropna()
    w["ll_uuid"] = w["ll_uuid"].astype(str)
    w = w[(w["ll_uuid"] != "") & (w["state"].astype(str) != "")]
    return w.drop_duplicates("ll_uuid")[["state", "ll_uuid"]]


def bbox(geom: dict) -> tuple[float, float, float, float]:
    xs, ys = [], []

    def walk(c):
        if isinstance(c, (list, tuple)) and c and isinstance(c[0], (int, float)):
            xs.append(c[0]); ys.append(c[1])
        else:
            for x in c:
                walk(x)
    if "coordinates" in geom:
        walk(geom["coordinates"])
    for g in geom.get("geometries", []):
        b = bbox(g)
        xs += [b[0], b[2]]; ys += [b[1], b[3]]
    return min(xs), min(ys), max(xs), max(ys)


def main():
    ap = argparse.ArgumentParser(description="Parcels for a deployed viewer.")
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--states", nargs="*", help="only these states (for a quick test)")
    a = ap.parse_args()
    if build_data.BUNDLE_DIR:
        raise SystemExit("Run this from the repo's viewer/, not from a staged bundle.")

    w = wanted()
    if a.states:
        w = w[w["state"].isin(a.states)]
    print(f"{len(w):,} parcels wanted in {w['state'].nunique()} states")
    store = explore.Parcels()
    out, missing, t0 = [], 0, time.time()
    for state, g in w.groupby("state"):
        uu = g["ll_uuid"].tolist()
        got = 0
        for i in range(0, len(uu), CHUNK):
            try:
                feats = store.by_uuids(state, uu[i:i + CHUNK])
            except Exception as e:
                print(f"  {state}: lookup failed ({str(e)[:120]}); skipped")
                feats = []
            for f in feats:
                x0, y0, x1, y1 = bbox(f["geometry"])
                out.append((f["properties"]["ll_uuid"], state, x0, y0, x1, y1,
                            json.dumps(f, separators=(",", ":"))))
            got += len(feats)
            store._by_uuid.clear()          # keep memory flat; the bundle is written once
        missing += len(uu) - got
        print(f"  {state}: {got:,} of {len(uu):,}  ({time.time() - t0:,.0f} s)")

    df = pd.DataFrame(out, columns=explore.BundledParcels.COLS).sort_values(["state", "ymin"])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out, index=False, compression="zstd", row_group_size=10000)
    print(f"\nwrote {a.out}: {len(df):,} parcels, {a.out.stat().st_size / 1e6:,.1f} MB"
          f"; not found in the mirror: {missing:,}")


if __name__ == "__main__":
    main()
