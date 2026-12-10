r"""
publish_agol.py
===============
Publishes four read-only copies to ArcGIS Online, each from a zipped file geodatabase:

  master       hosted feature layer: the newest CWNS_Locations layer of the master (Updates.gpkg): every
               facility's CWNS coordinates plus the human verdicts (Verified, Corrected_X/Y, Verified_By,
               Location_*)
  corrected    hosted feature layer: 13's output (correction/diagnostics/output_multi/
               cwns_corrected_locations.parquet): every plant's best location, its status and where it came from
  icis_scores  hosted table: the newest ICIS-NPDES location export (correction/diagnostics/exports/
               icis_location_scores_<date>.csv, from export_icis_scores.py): one row per NPDES permit
  survey_uncertain  hosted table: the newest CWNS survey uncertain-locations table (correction/diagnostics/
               exports/cwns_survey/uncertain_locations_<date>.csv, from build_survey_uncertain.py): one row
               per plant state coordinators are asked to check

    python -m sync.publish_agol --pro                    # build + upload, signed in through ArcGIS Pro
    python -m sync.publish_agol --client-id <ID>         # build + upload, browser sign-in (PIV works)
    python -m sync.publish_agol --build-only             # write the zips, upload nothing
    python -m sync.publish_agol --upload-only --pro      # upload zips an earlier --build-only wrote
    python -m sync.publish_agol --only icis_scores ...   # one of the four
    python -m sync.publish_agol --metadata-only --pro    # re-apply the metadata, data untouched

METADATA (agol_metadata.py, after the Guidance for EPA GeoPlatform Metadata v1.0) is applied on every publish:
title, summary, description, terms of use, tags, acknowledgement, categories, field display names and
descriptions, and the metadata record (metadata contact, topic category). Overwriting a layer resets its
field definitions, which is why they are re-applied each time. One step stays manual, once per item, as the
guidance describes: open the layer's "Edit metadata", then ... -> Synchronize, and ... -> Overwrite from the
item, so the layer's own record matches the item. Thumbnails: "Create thumbnail from map" in ArcGIS Online.

FIRST RUN publishes each as a new, PRIVATE item and records its ids in data/agol_items.json (commit it, so
every computer updates the same items). Share them in ArcGIS Online. LATER RUNS overwrite the same items in
place: the item ids, URLs and sharing stay the same, so maps and people using them pick up the new data.
ArcGIS Online requires the overwrite file to have the original's name, so the zip names are fixed. A
dataset whose source file has not changed since it was last published is skipped (--force publishes anyway).

These are COPIES for others to read. Do not edit them in ArcGIS Online: edits there never come back to the
master (docs/09_DATA_FLOW.md). Corrections go through the viewer or the review app, then close_round.

SIGN-IN (organisation single sign-on, e.g. PIV card + PIN; no password is ever stored):
  --pro              borrow ArcGIS Pro's current sign-in. Needs arcpy, i.e. Pro's Python:
                     <Pro>\bin\Python\envs\arcgispro-py3\python.exe, where <Pro> is
                     %LOCALAPPDATA%\Programs\ArcGIS\Pro for a per-user install (the owner's work computer)
                     or C:\Program Files\ArcGIS\Pro for an all-users one; a cloned environment lives in
                     %LOCALAPPDATA%\ESRI\conda\envs. Pro -> Settings -> Package Manager shows the active one.
                     That Python usually lacks geopandas, so build in the review app's Python first
                     (PowerShell, from review_app/):
                         python -m sync.publish_agol --build-only
                         & "$env:LOCALAPPDATA\Programs\ArcGIS\Pro\bin\Python\envs\arcgispro-py3\python.exe" -m sync.publish_agol --upload-only --pro
  --client-id ID     browser sign-in through the organisation's SSO page, then paste the code it shows.
                     ID is the Client ID of an OAuth application item in ArcGIS Online (Content -> New item
                     -> Developer credentials -> OAuth 2.0 credentials, redirect URL
                     urn:ietf:wg:oauth:2.0:oob). Not a secret: it is remembered in data/agol_items.json.
                     --portal is the organisation's URL (default https://www.arcgis.com).

Needs: the arcgis package in whichever Python uploads (Pro's Python already has it; elsewhere
pip install arcgis). Building needs geopandas + pyogrio (the review app's Python has them).
"""
import argparse
import hashlib
import json
import re
import shutil
import sys
import zipfile
import datetime as _dt
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from sync import agol_metadata as M

REPO = Path(__file__).resolve().parents[2]
STAGE_DIR = C.DATA_DIR / "agol"                # the zips; regenerated, not committed
ITEMS_JSON = C.DATA_DIR / "agol_items.json"    # item ids; committed
CORRECTED_PARQUET = REPO / "correction" / "diagnostics" / "output_multi" / "cwns_corrected_locations.parquet"
EXPORTS_DIR = REPO / "correction" / "diagnostics" / "exports"

DATASETS = M.ITEMS


# ---------------------------------------------------------------------------
# Building the file geodatabases
# ---------------------------------------------------------------------------
def gdb_safe(df: pd.DataFrame) -> pd.DataFrame:
    """Types a file geodatabase holds as they are: 64-bit integers become 32-bit (otherwise GDAL writes
    them as doubles for older ArcGIS), booleans (also object columns holding only booleans) become Y/N text,
    everything else object -> string."""
    out = df.copy()
    geom = out.geometry.name if hasattr(out, "geometry") and "geometry" in out else None
    for c in out.columns:
        if c == geom:
            continue
        s = out[c]
        nonnull = s.dropna()
        if (pd.api.types.is_bool_dtype(s) or str(s.dtype) == "boolean"
                or (s.dtype == object and len(nonnull) and nonnull.map(lambda v: isinstance(v, bool)).all())):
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


def latest_icis_export() -> Path:
    files = sorted(EXPORTS_DIR.glob("icis_location_scores_2*.csv"))
    if not files:
        raise FileNotFoundError(f"no icis_location_scores_<date>.csv in {EXPORTS_DIR} -- git pull "
                                f"(export_icis_scores.slurm pushes it from the HPC)")
    return files[-1]


def load_icis_scores():
    p = latest_icis_export()
    df = pd.read_csv(p, dtype={"npdes_permit": str, "facility_name": str, "city": str, "state": str,
                               "no_score_reason": str, "correction_made": str, "confirmed_by": str})
    if not df["npdes_permit"].is_unique:
        raise SystemExit(f"{p.name}: more than one row per permit -- rerun export_icis_scores.py")
    df["n_features_over_250m"] = df["n_features_over_250m"].astype("Int64")
    return df, f"{p.name} (ICIS-NPDES export)", p


def load_survey_uncertain():
    files = sorted((EXPORTS_DIR / "cwns_survey").glob("uncertain_locations_2*.csv"))
    if not files:
        raise FileNotFoundError(f"no cwns_survey/uncertain_locations_<date>.csv in {EXPORTS_DIR} -- run "
                                f"correction/scripts/build_survey_uncertain.py")
    p = files[-1]
    # CWNS IDs keep their leading zeros; built stays the text date it is in the file
    df = pd.read_csv(p, dtype={"CWNS_ID": str, "STATE_CODE": str, "FACILITY_NAME": str, "status": str,
                               "status_reason": str, "built": str, "survey_reason": str,
                               "sent_flag_20261005": str}, keep_default_na=False, na_values=[""])
    if not df["CWNS_ID"].is_unique:
        raise SystemExit(f"{p.name}: more than one row per plant -- rerun build_survey_uncertain.py")
    return df, f"{p.name} (CWNS survey uncertain locations)", p


LOADERS = {"master": load_master, "corrected": load_corrected, "icis_scores": load_icis_scores,
           "survey_uncertain": load_survey_uncertain}


def build_zip(key: str) -> tuple[Path, str, str]:
    """Writes <name>.gdb and zips it to <name>.gdb.zip (the .gdb folder at the zip's root, which is what
    ArcGIS Online expects). Returns (zip path, source description, source hash)."""
    g, desc, src = LOADERS[key]()
    name = DATASETS[key]["name"]
    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    gdb = STAGE_DIR / f"{name}.gdb"
    if gdb.exists():
        shutil.rmtree(gdb)
    safe = gdb_safe(g)
    if DATASETS[key]["kind"] == "table":
        import pyogrio
        pyogrio.write_dataframe(pd.DataFrame(safe), gdb, layer=name, driver="OpenFileGDB")
    else:
        safe.to_file(gdb, layer=name, driver="OpenFileGDB")
    _, missing = M.field_definitions(key, [c for c in safe.columns if c != "geometry"])
    if missing:
        print(f"  {key}: WARNING -- no field metadata in agol_metadata.py for: {', '.join(missing)}")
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
    what = "rows" if DATASETS[key]["kind"] == "table" else "features"
    print(f"  {key}: {len(g):,} {what} from {desc} -> {zp.name} ({zp.stat().st_size / 1e6:.1f} MB)")
    return zp, desc, h.hexdigest()


# ---------------------------------------------------------------------------
# ArcGIS Online
# ---------------------------------------------------------------------------
def sign_in(args, items: dict):
    from arcgis.gis import GIS
    if args.pro:
        return GIS("pro")
    cfg = items.get("_signin", {})
    client_id = args.client_id or cfg.get("client_id")
    portal = args.portal or cfg.get("portal") or "https://www.arcgis.com"
    if not client_id:
        raise SystemExit("Sign in with --pro (ArcGIS Pro's sign-in) or --client-id <ID> (browser sign-in; "
                         "see this script's docstring for where the ID comes from).")
    print(f"Browser sign-in to {portal}: sign in there (PIV card + PIN), then paste the code it shows.")
    gis = GIS(portal, client_id=client_id)
    items["_signin"] = {"client_id": client_id, "portal": portal}
    return gis


def load_items() -> dict:
    return json.loads(ITEMS_JSON.read_text()) if ITEMS_JSON.exists() else {}


def _now() -> str:
    """Local time, to the second. Looked up through an alias: run as `python -m sync.publish_agol` in
    ArcGIS Pro's Python, a layer overwrite rebinds the name `datetime` in __main__ to the module
    (AttributeError: module 'datetime' has no attribute 'now', 2026-12-10)."""
    return _dt.datetime.now().isoformat(timespec="seconds")


def save_items(items: dict) -> None:
    ITEMS_JSON.write_text(json.dumps(items, indent=2) + "\n")


def add_item(gis, key: str, zp: Path, source_desc: str):
    """Upload the zipped file geodatabase as a new item (arcgis 2.3+ folder API, older content.add)."""
    props = M.item_properties(key, source_desc)
    props["tags"] = DATASETS[key]["tags"]
    try:
        from arcgis.gis import ItemProperties, ItemTypeEnum
        folder = gis.content.folders.get()          # the user's root folder
        ip = ItemProperties(item_type=ItemTypeEnum.FILE_GEODATABASE, title=props["title"], tags=props["tags"],
                            snippet=props["snippet"], description=props["description"])
        job = folder.add(ip, file=str(zp))
        return job.result()
    except ImportError:
        return gis.content.add({"type": "File Geodatabase", **props}, data=str(zp))


def apply_metadata(gis, key: str, layer_item, data_item_id: str | None, source_desc: str) -> list[str]:
    """Item properties, categories, field display names / descriptions and the metadata record (module
    docstring). Each part is tried on its own; returns what failed, so one refusal does not stop the rest."""
    from arcgis.features import FeatureLayerCollection
    failed = []
    props = M.item_properties(key, source_desc)
    for it in [layer_item] + ([gis.content.get(data_item_id)] if data_item_id else []):
        if it is None:
            continue
        try:
            it.update(item_properties=props)
        except Exception as e:  # noqa: BLE001 -- report and carry on
            failed.append(f"item properties on {it.id}: {e}")
    try:
        gis.content.categories.assign_to_items(items=[{layer_item.id: {"categories": DATASETS[key]["categories"]}}])
    except Exception as e:  # noqa: BLE001
        failed.append(f"categories {DATASETS[key]['categories']}: {e}")
    try:
        flc = FeatureLayerCollection.fromitem(layer_item)
        for lyr in list(flc.layers) + list(flc.tables):
            defs, missing = M.field_definitions(key, [f["name"] for f in lyr.properties.fields])
            res = lyr.manager.update_definition({"fields": defs})
            if isinstance(res, dict) and not res.get("success", True):
                failed.append(f"field definitions: {res}")
            if missing:
                print(f"  {key}: fields without metadata: {', '.join(missing)}")
    except Exception as e:  # noqa: BLE001
        failed.append(f"field definitions: {e}")
    xml = STAGE_DIR / f"{DATASETS[key]['name']}_metadata.xml"
    try:
        STAGE_DIR.mkdir(parents=True, exist_ok=True)
        xml.write_text(M.iso_metadata_xml(key, source_desc), encoding="utf-8")
        layer_item.update(metadata=str(xml))
    except Exception as e:  # noqa: BLE001
        failed.append(f"metadata record ({xml.name}; the organisation may not have metadata enabled): {e}")
    print(f"  {key}: metadata applied" + (f", {len(failed)} part(s) failed" if failed else ""))
    for f in failed:
        print(f"    FAILED {f}")
    return failed


def leftover_item_id(err: Exception) -> str | None:
    """The item id in ArcGIS Online's "Item with this filename already exists" refusal (409 CONT_0027),
    else None."""
    m = re.search(r"CONT_0027.*?itemId=([0-9a-f]{32})", str(err), re.S)
    return m.group(1) if m else None


def published_service_id(err: Exception) -> str | None:
    """The service item id in "Item '...' has already been published to service item '<id>'", else None."""
    m = re.search(r"already been published to service item '([0-9a-f]{32})'", str(err))
    return m.group(1) if m else None


def publish_one(gis, key: str, zp: Path, source_desc: str, items: dict) -> dict:
    from arcgis.features import FeatureLayerCollection

    def overwrite(layer_item, data_item_id, rec=None) -> dict:
        res = FeatureLayerCollection.fromitem(layer_item).manager.overwrite(str(zp))
        if isinstance(res, dict) and not res.get("success", True):
            raise SystemExit(f"{key}: overwrite failed: {res}")
        apply_metadata(gis, key, layer_item, data_item_id, source_desc)
        return {**(rec or {}), "data_item_id": data_item_id, "layer_item_id": layer_item.id,
                "layer_url": layer_item.url}

    rec = items.get(key)
    if rec and rec.get("layer_item_id"):
        layer_item = gis.content.get(rec["layer_item_id"])
        if layer_item is None:
            raise SystemExit(f"{key}: layer item {rec['layer_item_id']} (data/agol_items.json) is not in "
                             f"ArcGIS Online, or this account cannot see it. If it was deleted on purpose, "
                             f"remove '{key}' from data/agol_items.json to publish it as new.")
        print(f"  {key}: overwriting {layer_item.title} ({layer_item.id}) ...")
        return overwrite(layer_item, rec.get("data_item_id"), rec)
    print(f"  {key}: first publish -- uploading {zp.name} ...")
    try:
        data_item = add_item(gis, key, zp, source_desc)
    except Exception as e:  # noqa: BLE001 -- only "file already there" is handled; anything else re-raised
        existing = leftover_item_id(e)
        if not existing:
            raise
        # An earlier first publish uploaded the zip (and maybe published it) and stopped before recording
        # it (icis_scores, 2026-12-10: 409 CONT_0027). Reuse it instead of asking for it to be deleted.
        data_item = gis.content.get(existing)
        me = gis.users.me.username
        if data_item is None or data_item.type != "File Geodatabase" or data_item.owner != me:
            raise SystemExit(f"{key}: ArcGIS Online already has a file named {zp.name} (item {existing}) "
                             f"that is not this account's file geodatabase; rename or delete it there, "
                             f"then publish again.") from e
        # the layer published from a data item is its Service2Data relative in the REVERSE direction
        services = (data_item.related_items("Service2Data", "reverse")
                    or data_item.related_items("Service2Data", "forward"))
        if services:
            layer_item = services[0]
            print(f"  {key}: {zp.name} was uploaded and published by an earlier attempt "
                  f"({data_item.id} -> {layer_item.id}); overwriting that layer ...")
            return overwrite(layer_item, data_item.id)
        print(f"  {key}: {zp.name} was uploaded by an earlier attempt ({data_item.id}); replacing its file ...")
        # current title too: publishing names the service after it (a refused publish left an over-long one)
        props = M.item_properties(key, source_desc)
        props["tags"] = ",".join(DATASETS[key]["tags"])
        if not data_item.update(item_properties=props, data=str(zp)):
            raise SystemExit(f"{key}: could not replace the file of item {data_item.id}") from e
    try:
        layer_item = data_item.publish()
    except Exception as e:  # noqa: BLE001 -- already published (relationship not reported): overwrite it
        sid = published_service_id(e)
        layer_item = gis.content.get(sid) if sid else None
        if layer_item is None:
            raise
        print(f"  {key}: {data_item.id} was already published as {layer_item.id}; overwriting that layer ...")
        return overwrite(layer_item, data_item.id)
    print(f"  {key}: published {layer_item.title}\n        {layer_item.homepage}")
    apply_metadata(gis, key, layer_item, data_item.id, source_desc)
    return {"data_item_id": data_item.id, "layer_item_id": layer_item.id, "layer_url": layer_item.url}


def metadata_only(gis, keys: list[str], items: dict) -> None:
    for k in keys:
        rec = items.get(k, {})
        layer_item = gis.content.get(rec["layer_item_id"]) if rec.get("layer_item_id") else None
        if layer_item is None:
            print(f"  {k}: not published yet (no layer item in data/agol_items.json) -- skipped")
            continue
        apply_metadata(gis, k, layer_item, rec.get("data_item_id"), rec.get("source", "see the item's history"))


def main():
    ap = argparse.ArgumentParser(description="Publish the master, 13's output and the ICIS export to ArcGIS Online.")
    ap.add_argument("--only", choices=sorted(DATASETS), help="publish one dataset")
    ap.add_argument("--build-only", action="store_true", help="write the zips, upload nothing")
    ap.add_argument("--force", action="store_true", help="publish even when the source is unchanged")
    ap.add_argument("--upload-only", action="store_true",
                    help="upload the zips an earlier --build-only wrote (for Pro's Python, which lacks geopandas)")
    ap.add_argument("--metadata-only", action="store_true",
                    help="re-apply the metadata to the published items; data untouched")
    ap.add_argument("--pro", action="store_true", help="sign in through ArcGIS Pro (needs Pro's Python)")
    ap.add_argument("--client-id", default=None, help="OAuth app Client ID for the browser sign-in")
    ap.add_argument("--portal", default=None, help="organisation URL for --client-id (default https://www.arcgis.com)")
    args = ap.parse_args()

    if args.build_only and args.upload_only:
        raise SystemExit("--build-only and --upload-only together do nothing")
    if args.metadata_only and (args.build_only or args.upload_only):
        raise SystemExit("--metadata-only uploads no data; leave out --build-only / --upload-only")
    keys = [args.only] if args.only else list(DATASETS)
    items = load_items()
    if not (args.build_only or args.pro or args.client_id or items.get("_signin", {}).get("client_id")):
        raise SystemExit("Sign in with --pro (ArcGIS Pro's sign-in) or --client-id <ID> (browser sign-in; "
                         "see this script's docstring), or pass --build-only.")
    print("=== publish_agol.py ===")
    if args.metadata_only:
        gis = sign_in(args, items)
        print(f"Signed in to {gis.properties.get('name', gis.url)} as {gis.users.me.username}")
        metadata_only(gis, keys, items)
        save_items(items)
        return
    manifest = STAGE_DIR / "built.json"           # what --build-only wrote, for --upload-only
    built_info = json.loads(manifest.read_text()) if manifest.exists() else {}
    built = {}
    for k in keys:
        if args.upload_only:
            if k not in built_info or not Path(built_info[k]["zip"]).exists():
                raise SystemExit(f"{k}: no zip from --build-only in {STAGE_DIR}; run --build-only first")
            zp, desc, h = Path(built_info[k]["zip"]), built_info[k]["source"], built_info[k]["source_sha1"]
            print(f"  {k}: {zp.name} built {built_info[k]['built_at']} from {desc}")
        else:
            if k == keys[0]:
                print("Building file geodatabases ...")
            zp, desc, h = build_zip(k)
            built_info[k] = {"zip": str(zp), "source": desc, "source_sha1": h,
                             "built_at": _now()}
            STAGE_DIR.mkdir(parents=True, exist_ok=True)
            manifest.write_text(json.dumps(built_info, indent=2))
        if not args.force and not args.build_only and items.get(k, {}).get("source_sha1") == h:
            print(f"  {k}: source unchanged since the last publish -- skipped (--force to publish anyway; "
                  f"--metadata-only to refresh its metadata)")
            continue
        built[k] = (zp, desc, h)
    if args.build_only:
        print(f"\n--build-only: zips in {STAGE_DIR}, nothing uploaded.")
        return
    if not built:
        print("\nNothing to publish.")
        return

    gis = sign_in(args, items)
    print(f"\nSigned in to {gis.properties.get('name', gis.url)} as {gis.users.me.username}")
    for k, (zp, desc, h) in built.items():
        rec = publish_one(gis, k, zp, desc, items)
        items[k] = {**rec, "source": desc, "source_sha1": h,
                    "published_at": _now()}
        save_items(items)          # after each, so a failure on the next keeps this one's ids
    print(f"\nItem ids recorded in {ITEMS_JSON} -- commit it so every computer updates the same items.")
    print("New items are PRIVATE: share them from ArcGIS Online (Content -> the item -> Share).")
    print("Once per new item: Edit metadata on its layer -> ... -> Synchronize, then ... -> Overwrite from the item.")


if __name__ == "__main__":
    main()
