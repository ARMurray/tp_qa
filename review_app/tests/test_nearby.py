"""Nearby treatment plants (backend/nearby.py) on a synthetic master, no real data. From review_app/:
    python tests/test_nearby.py"""
import sqlite3
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend import nearby as N

tmp = Path(tempfile.mkdtemp())
master = tmp / "Updates.gpkg"
rows = [
    # id,  name,          type,              lat,    lon,    Corrected, CX,    CY,    Verified
    ("A1", "Town STP",    "Treatment Plant", 40.000, -90.000, "No",  None,  None,  "No"),    # the plant under review
    ("A2", "Town Lagoon", "Treatment Plant", 40.010, -90.000, "No",  None,  None,  "Yes"),   # 1.1 km
    ("A3", "Moved STP",   "Treatment Plant", 41.000, -90.000, "Yes", -90.0, 40.02, "Yes"),   # reported far, corrected 2.2 km
    ("A4", "Far STP",     "Treatment Plant", 40.100, -90.000, "No",  None,  None,  "No"),    # 11 km: outside
    ("A5", "Lift station", "Collection",     40.001, -90.000, "No",  None,  None,  "No"),    # not a plant
    ("A6", "Twin",        "Treatment Plant", 40.000, -90.000, "No",  None,  None,  "No"),    # same point as A1
]
with sqlite3.connect(master) as c:
    c.execute("CREATE TABLE gpkg_contents (table_name TEXT)")
    c.executemany("INSERT INTO gpkg_contents VALUES (?)", [("CWNS_Locations_20260101",), ("CWNS_Locations_20261202",)])
    cols = "CWNS_ID, FACILITY_NAME, FACILITY_TYPE, LATITUDE, LONGITUDE, Corrected, Corrected_X, Corrected_Y, Verified"
    c.execute(f"CREATE TABLE CWNS_Locations_20261202 ({cols}, CITY TEXT)")
    c.executemany(f"INSERT INTO CWNS_Locations_20261202 ({cols}) VALUES (?,?,?,?,?,?,?,?,?)", rows)
    # an older layer that must be ignored
    c.execute(f"CREATE TABLE CWNS_Locations_20260101 ({cols})")
    c.execute(f"INSERT INTO CWNS_Locations_20260101 ({cols}) VALUES ('OLD','x','Treatment Plant',40,-90,'No',NULL,NULL,'No')")

pop = tmp / "out.parquet"
pd.DataFrame({"CWNS_ID": ["A2", "A3"], "pop_served": [701.0, 1608.0], "status": ["moved", "kept_model"]}).to_parquet(pop)

plants = N.load_plants(master, pop_paths=[tmp / "missing.parquet", pop])
assert set(plants["CWNS_ID"]) == {"A1", "A2", "A3", "A4", "A6"}, plants["CWNS_ID"].tolist()   # newest layer, plants only
assert "status" not in plants.columns                                                         # nothing from the models

near = N.find_nearby(plants, "A1", 40.0, -90.0)
assert [p["CWNS_ID"] for p in near] == ["A6", "A2", "A3"], near                               # nearest first, A1 and A4 out
a3 = next(p for p in near if p["CWNS_ID"] == "A3")
assert a3["location"] == "reviewer-corrected" and abs(a3["lat"] - 40.02) < 1e-9 and a3["pop_served"] == 1608.0
a2 = next(p for p in near if p["CWNS_ID"] == "A2")
assert a2["location"] == "reported (confirmed)" and a2["pop_served"] == 701.0 and 1000 < a2["distance_m"] < 1200
assert next(p for p in near if p["CWNS_ID"] == "A6")["pop_served"] is None and near[0]["distance_m"] == 0
assert set(near[0]) == {"CWNS_ID", "name", "city", "lat", "lon", "location", "pop_served", "distance_m"}
assert N.find_nearby(plants, "A1", None, None) == []
assert len(N.find_nearby(plants, "A1", 40.0, -90.0, limit=1)) == 1
print("nearby tests passed")
