"""
nearby.py
=========
Other CWNS treatment plants near the plant under review, for the map.

WHY (2026-12-02)
    When a town has more than one treatment plant, the reviewer could not see
    the others, so a candidate that is plainly a treatment plant looked like
    the answer even when it belongs to a different CWNS facility (round 7
    audit, CWNS 17009403002: a 701-person lagoon vs the same city's larger
    plant). Showing the neighbours makes "which plant is this one" visible.

WHAT IS SHOWN, AND WHAT IS NOT
    Identity and location only: CWNS_ID, name, city, population served, the
    distance, and whether the location is the CWNS-reported point or a
    reviewer's verified correction. Locations come from the master
    (Updates.gpkg, newest layer), which holds only reported points and human
    verdicts. Nothing from the models -- no status, score or model move --
    so audit plants stay blind. Population is read from 13's output, but
    only the pop_served column.

    Centred on the plant's reported (CWNS) point, the same point the map
    opens on. Loaded once per master file version (the cache is keyed on the
    file's modification time), so a close_round while the app is running is
    picked up on the next plant.
"""
import re
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

import config as C

RADIUS_M = 5000      # far enough to catch the other plants of a town
MAX_SHOWN = 25       # nearest first
LAYER_RE = re.compile(r"^CWNS_Locations_\d{8}$")
POP_PATHS = [C.APP_ROOT.parent / "correction" / "diagnostics" / d / "cwns_corrected_locations.parquet"
             for d in ("output_multi", "output")]
COLS = ["CWNS_ID", "FACILITY_NAME", "CITY", "STATE_CODE", "FACILITY_TYPE", "LATITUDE", "LONGITUDE",
        "Corrected", "Corrected_X", "Corrected_Y", "Verified"]

_cache = {"key": None, "plants": None}


def newest_layer(conn) -> str | None:
    names = [r[0] for r in conn.execute("SELECT table_name FROM gpkg_contents")]
    names = sorted(n for n in names if LAYER_RE.match(n))
    return names[-1] if names else None


def load_plants(master_path: Path, pop_paths=POP_PATHS) -> pd.DataFrame:
    """Treatment plants with the location to show: the reviewer's corrected
    point where there is one, else the reported point."""
    with sqlite3.connect(f"file:{master_path}?mode=ro", uri=True) as conn:
        layer = newest_layer(conn)
        if layer is None:
            return pd.DataFrame(columns=["CWNS_ID", "name", "city", "lat", "lon", "location", "pop_served"])
        have = {r[1] for r in conn.execute(f'PRAGMA table_info("{layer}")')}
        cols = ", ".join(f'"{c}"' for c in COLS if c in have)
        df = pd.read_sql(f'SELECT {cols} FROM "{layer}"', conn)

    if "FACILITY_TYPE" in df:
        df = df[df["FACILITY_TYPE"] == "Treatment Plant"]
    df = df.copy()
    df["CWNS_ID"] = df["CWNS_ID"].astype(str)
    for c in ("LATITUDE", "LONGITUDE", "Corrected_X", "Corrected_Y"):
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ("Corrected", "Corrected_X", "Corrected_Y", "Verified"):
        if c not in df:
            df[c] = None
    corrected = (df["Corrected"] == "Yes") & df["Corrected_X"].notna() & df["Corrected_Y"].notna()
    df["lat"] = df["Corrected_Y"].where(corrected, df["LATITUDE"])
    df["lon"] = df["Corrected_X"].where(corrected, df["LONGITUDE"])
    df["location"] = np.where(corrected, "reviewer-corrected",
                              np.where(df["Verified"] == "Yes", "reported (confirmed)", "reported"))
    df = df.rename(columns={"FACILITY_NAME": "name", "CITY": "city"})
    df = df[df["lat"].notna() & df["lon"].notna()]

    df["pop_served"] = None
    for p in pop_paths:
        if Path(p).exists():
            pop = pd.read_parquet(p, columns=["CWNS_ID", "pop_served"])
            pop["CWNS_ID"] = pop["CWNS_ID"].astype(str)
            df["pop_served"] = df["CWNS_ID"].map(pop.drop_duplicates("CWNS_ID").set_index("CWNS_ID")["pop_served"])
            break
    return df[["CWNS_ID", "name", "city", "lat", "lon", "location", "pop_served"]].reset_index(drop=True)


def _plants() -> pd.DataFrame:
    path = C.MASTER_GPKG
    key = (str(path), path.stat().st_mtime) if path.exists() else None
    if key is None:
        return pd.DataFrame(columns=["CWNS_ID", "name", "city", "lat", "lon", "location", "pop_served"])
    if _cache["key"] != key:
        _cache["plants"] = load_plants(path)
        _cache["key"] = key
    return _cache["plants"]


def find_nearby(plants: pd.DataFrame, cwns_id: str, lat: float, lon: float,
                radius_m: float = RADIUS_M, limit: int = MAX_SHOWN) -> list[dict]:
    """Plants within radius_m of (lat, lon), nearest first, excluding cwns_id."""
    if plants.empty or lat is None or lon is None:
        return []
    la1, lo1 = np.radians(lat), np.radians(lon)
    la2, lo2 = np.radians(plants["lat"].to_numpy(float)), np.radians(plants["lon"].to_numpy(float))
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    dist = 2 * 6371000 * np.arcsin(np.sqrt(h))
    keep = (dist <= radius_m) & (plants["CWNS_ID"].to_numpy() != str(cwns_id))
    out = plants[keep].assign(distance_m=dist[keep].round(0)).sort_values("distance_m").head(limit)
    out = out.astype(object).where(out.notna(), None)
    return out.to_dict("records")


def nearby_for(plant: dict) -> list[dict]:
    """For a plant row from app.db; never raises (the map works without it)."""
    try:
        return find_nearby(_plants(), plant["cwns_id"], plant.get("latitude"), plant.get("longitude"))
    except Exception as e:  # noqa: BLE001 -- context layer, not worth failing a plant over
        print(f"  WARNING: nearby plants unavailable: {e}")
        return []
