"""
publish_agol.py
===============
Publishes two read-only copies to ArcGIS Online as hosted feature layers, each from a zipped file
geodatabase:

  master      the newest CWNS_Locations layer of the master (Updates.gpkg): every plant's CWNS
              coordinates plus the human verdicts (Verified, Corrected_X/Y, Verified_By, Location_*)
  corrected   13's output (correction/diagnostics/output_multi/cwns_corrected_locations.parquet):
              every plant's best location, its status and where it came from

    python -m sync.publish_agol --build-only      # write the two zips, upload nothing
    python -m sync.publish_agol                   # publish the first time, overwrite after that
    python -m sync.publish_agol --only master     # one of them
    python -m sync.publish_agol --pro             # sign in through ArcGIS Pro instead of a saved profile

FIRST RUN publishes both as new, PRIVATE items and records their ids in data/agol_items.json (commit
it, so every computer updates the same layers). Share them in ArcGIS Online. LATER RUNS overwrite the
same layers in place: the item ids, URLs and sharing stay the same, so maps and people using them pick up
the new data. ArcGIS Online requires the overwrite file to have the original's name, so the zip names
are fixed. A dataset whose source file has not changed since it was last published is skipped
(--force publishes anyway).

These are COPIES for others to read. Do not edit them in ArcGIS Online: edits there never come back to the
master (docs/09_DATA_FLOW.md). Corrections go through the viewer or the review app, then close_round.

SIGN-IN. Default: a saved arcgis profile (--profile, default 'tpqa'). The first time, it asks for the
organisation URL, user name and password and the arcgis package stores them in the system keyring;
afterwards nothing is asked. --pro uses ArcGIS Pro's sign-in (needs Pro's Python, which has arcpy).

Needs: pip install arcgis   (in the review app's Python)
"""
import argparse
import getpass
import hashlib
import json
import shutil
import sys
import zipfile
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C

REPO = Path(__file__).resolve().parents[2]
STAGE_DIR = C.DATA_DIR / "agol"                # the zips; regenerated, not committed
ITEMS_JSON = C.DATA_DIR / "agol_items.json"    # item ids; committed
CORRECTED_PARQUET = REPO / "correction" / "diagnostics" / "output_multi" / "cwns_corrected_locations.parquet"

DATASETS = {
    "master": {
        "name": "tpqa_cwns_master",
        "title": "CWNS treatment plant locations -- master (verified)",
        "snippet": "CWNS treatment plant coordinates with human-verified corrections. Read-only copy of the "
                   "project master; updated when review rounds are published.",
    },
    "corrected": {
        "name": "tpqa_cwns_corrected",
        "title": "CWNS treatment plant locations -- corrected (model + review)",
        "snippet": "Best available location for every CWNS treatment plant: human-verified where reviewed, "
                   "otherwise the model's decision, with a status and source for each. Read-only copy.",
    },
}
TAGS = ["CWNS", "wastewater", "treatment plants", "locations", "tp_qa"]


# ---------------------------------------------------------------------------
# Building the file geodatabases
# ---------------------------------------------------------------------------
def gdb_safe(df: pd.DataFrame) -> pd.DataFrame:
    """Types a file geodatabase holds as they are: 64-bit integers become 32-bit (otherwise GDAL writes
    them as doubles for older ArcGIS), booleans become Y/N text, everything else object -> string."""
    out = df.copy()
    for c in out.columns:
        if c == out.geometry.name:
            continue
        s = out[c]
        if pd.api.types.is_bool_dtype(s) or str(s.dtype) == "boolean":
            out[c] = s.map({True: "Y", False: "N"}).astype("object")
        elif pd.api.types.is_integer_dtype(s):
            if s.isna().any() or s.abs().max() >= 2**31:
                out[c] = s.astype("float64")
            else:
                out[c] = s.astype("int32")
        elif s.dtype == object or pd.api.types.is_string_dtype(s):
            out[c] = s.astype("object").where(s.notna(), None)
            out[c] = out[c].map(lambda v: v if v is None or isinstance(v, str) else str(v))
    return out


def load_master():
    import geopandas as gpd
    from sync.update_master_locations import find_latest_layer
    layer = find_latest_layer(C.MASTER_GPKG)
    g = gpd.read_file(C.MASTER_GPKG, layer=layer)
    return g, f"{C.MASTER_GPKG.name} layer {layer}", C.MASTER_GPKG


def load_corrected():
    import geopandas as gpd
    if not CORRECTED_PARQUET.exists():
        raise FileNotFoundError(f"{CORRECTED_PARQUET} not found -- git pull (13 pushes it from the HPC)")
    df = pd.read_parquet(CORRECTED_PARQUET)
    built = df["built"].iloc[0] if "built" in df.columns and len(df) else "?"
    g = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df["out_lon"], df["out_lat"]), crs=4326)
    return g, f"13 output built {built}", CORRECTED_PARQUET


LOADERS = {"master": load_master, "corrected": load_corrected}


def build_zip(key: str) -> tuple[Path, str, str]:
    """Writes <name>.gdb and zips it to <name>.gdb.zip (the .gdb folder at the zip's root, which is what
    ArcGIS Online expects). Returns (zip path, source description, source hash)."""
    g, desc, src = LOADERS[key]()
    name = DATASETS[key]["name"]
    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    gdb = STAGE_DIR / f"{name}.gdb"
    if gdb.exists():
        shutil.rmtree(gdb)
    gdb_safe(g).to_file(gdb, layer=name, driver="OpenFileGDB")
    zp = STAGE_DIR / f"{name}.gdb.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(gdb.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(STAGE_DIR))
    shutil.rmtree(gdb)
    h = hashlib.sha1()
    with open(src, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    print(f"  {key}: {len(g):,} features from {desc} -> {zp.name} ({zp.stat().st_size / 1e6:.1f} MB)")
    return zp, desc, h.hexdigest()


# ---------------------------------------------------------------------------
# ArcGIS Online
# ---------------------------------------------------------------------------
def sign_in(args):
    from arcgis.gis import GIS
    if args.pro:
        return GIS("pro")
    try:
        gis = GIS(profile=args.profile)
        if gis.users.me is not None:
            return gis
    except Exception:
        pass
    print(f"No saved sign-in under profile '{args.profile}' -- signing in once; it is stored in the "
          f"system keyring for next time.")
    url = input("ArcGIS Online organisation URL [https://www.arcgis.com]: ").strip() or "https://www.arcgis.com"
    user = input("User name: ").strip()
    pw = getpass.getpass("Password: ")
    return GIS(url, user, pw, profile=args.profile)


def load_items() -> dict:
    return json.loads(ITEMS_JSON.read_text()) if ITEMS_JSON.exists() else {}


def save_items(items: dict) -> None:
    ITEMS_JSON.write_text(json.dumps(items, indent=2) + "\n")


def description(key: str, source_desc: str) -> str:
    return (f"{DATASETS[key]['snippet']}<br><br>Source: {source_desc}. Published "
            f"{datetime.now():%Y-%m-%d %H:%M} by tp_qa review_app/sync/publish_agol.py. "
            f"Do not edit here: changes made in ArcGIS Online are not carried back to the master.")


def add_item(gis, key: str, zp: Path, source_desc: str):
    """Upload the zipped file geodatabase as a new item (arcgis 2.3+ folder API, older content.add)."""
    props = dict(title=DATASETS[key]["title"], tags=TAGS, snippet=DATASETS[key]["snippet"],
                 description=description(key, source_desc))
    try:
        from arcgis.gis import ItemProperties, ItemTypeEnum
        folder = gis.content.folders.get()          # the user's root folder
        job = folder.add(ItemProperties(item_type=ItemTypeEnum.FILE_GEODATABASE, **props), file=str(zp))
        return job.result()
    except ImportError:
        return gis.content.add({"type": "File Geodatabase", **props}, data=str(zp))


def publish_one(gis, key: str, zp: Path, source_desc: str, items: dict) -> dict:
    from arcgis.features import FeatureLayerCollection
    rec = items.get(key)
    if rec and rec.get("layer_item_id"):
        layer_item = gis.content.get(rec["layer_item_id"])
        if layer_item is None:
            raise SystemExit(f"{key}: layer item {rec['layer_item_id']} (data/agol_items.json) is not in "
                             f"ArcGIS Online, or this account cannot see it. If it was deleted on purpose, "
                             f"remove '{key}' from data/agol_items.json to publish it as new.")
        print(f"  {key}: overwriting {layer_item.title} ({layer_item.id}) ...")
        res = FeatureLayerCollection.fromitem(layer_item).manager.overwrite(str(zp))
        if isinstance(res, dict) and not res.get("success", True):
            raise SystemExit(f"{key}: overwrite failed: {res}")
        layer_item.update(item_properties={"description": description(key, source_desc)})
        return {**rec, "layer_url": layer_item.url}
    print(f"  {key}: first publish -- uploading {zp.name} ...")
    data_item = add_item(gis, key, zp, source_desc)
    layer_item = data_item.publish()
    print(f"  {key}: published {layer_item.title}\n        {layer_item.homepage}")
    return {"data_item_id": data_item.id, "layer_item_id": layer_item.id, "layer_url": layer_item.url}


def main():
    ap = argparse.ArgumentParser(description="Publish the master and 13's output to ArcGIS Online.")
    ap.add_argument("--only", choices=sorted(DATASETS), help="publish one dataset")
    ap.add_argument("--build-only", action="store_true", help="write the zips, upload nothing")
    ap.add_argument("--force", action="store_true", help="publish even when the source is unchanged")
    ap.add_argument("--profile", default="tpqa", help="saved arcgis sign-in profile (default tpqa)")
    ap.add_argument("--pro", action="store_true", help="sign in through ArcGIS Pro (needs arcpy)")
    args = ap.parse_args()

    keys = [args.only] if args.only else list(DATASETS)
    items = load_items()
    print("=== publish_agol.py ===\nBuilding file geodatabases ...")
    built = {}
    for k in keys:
        zp, desc, h = build_zip(k)
        if not args.force and not args.build_only and items.get(k, {}).get("source_sha1") == h:
            print(f"  {k}: source unchanged since the last publish -- skipped (--force to publish anyway)")
            continue
        built[k] = (zp, desc, h)
    if args.build_only:
        print(f"\n--build-only: zips in {STAGE_DIR}, nothing uploaded.")
        return
    if not built:
        print("\nNothing to publish.")
        return

    gis = sign_in(args)
    print(f"\nSigned in to {gis.properties.get('name', gis.url)} as {gis.users.me.username}")
    for k, (zp, desc, h) in built.items():
        rec = publish_one(gis, k, zp, desc, items)
        items[k] = {**rec, "source": desc, "source_sha1": h,
                    "published_at": datetime.now().isoformat(timespec="seconds")}
        save_items(items)          # after each, so a failure on the second keeps the first's ids
    print(f"\nItem ids recorded in {ITEMS_JSON} -- commit it so every computer updates the same layers.")
    print("New items are PRIVATE: share them from ArcGIS Online (Content -> the item -> Share).")


if __name__ == "__main__":
    main()
