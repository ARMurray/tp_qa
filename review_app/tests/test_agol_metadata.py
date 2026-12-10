"""ArcGIS Online metadata (sync/agol_metadata.py) and how publish_agol applies it, with stand-ins for the arcgis
objects (no sign-in, no network). From review_app/:
    python tests/test_agol_metadata.py"""
import json
import sys
import types
import xml.dom.minidom
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sync import agol_metadata as M

# --- every item meets the guidance's required elements
for k, it in M.ITEMS.items():
    p = M.item_properties(k, "source X")
    assert p["title"].endswith("U.S. EPA (Internal)"), p["title"]
    # a first publish names the hosted service after the title; a 104-character title was refused
    # ("Unknown error, please check the data or the title of the item", survey_uncertain, 2026-12-10)
    assert len(p["title"]) <= 95, (k, len(p["title"]))
    assert 1 <= p["snippet"].count(". ") + 1 <= 3
    d = p["description"]
    assert "Last refreshed" in d and "Last reviewed" in d and M.CONTACT_EMAIL in d and "source X" in d
    assert "internal (organizational)" in p["licenseInfo"]
    assert p["accessInformation"].startswith("U.S. Environmental Protection Agency")
    assert len(it["tags"]) >= 3 and "SEGS" not in it["tags"] and it["categories"]
    xml.dom.minidom.parseString(M.iso_metadata_xml(k, "source X").encode("utf-8"))   # well-formed

# --- field payload: ArcGIS's own fields skipped, unknown fields reported
defs, missing = M.field_definitions("icis_scores", ["OBJECTID", "npdes_permit", "stage1_score", "mystery"])
assert [f["name"] for f in defs] == ["npdes_permit", "stage1_score"] and missing == ["mystery"]
assert json.loads(defs[1]["description"]) == {"value": M.ICIS_FIELDS["stage1_score"][2],
                                              "fieldValueType": "percentageOrRatio"}
assert defs[0]["alias"] == "NPDES Permit"

# --- apply_metadata against stand-ins
calls = []


class Item:
    def __init__(self, id_):
        self.id = id_

    def update(self, item_properties=None, metadata=None):
        calls.append(("update", self.id, sorted(item_properties) if item_properties else None,
                      Path(metadata).name if metadata else None))


class Layer:
    def __init__(self, names):
        self.properties = types.SimpleNamespace(fields=[{"name": n} for n in names])
        self.manager = types.SimpleNamespace(update_definition=lambda d: calls.append(("fields", len(d["fields"])))
                                             or {"success": True})


fake_arcgis = types.ModuleType("arcgis")
fake_features = types.ModuleType("arcgis.features")
fake_features.FeatureLayerCollection = types.SimpleNamespace(
    fromitem=lambda it: types.SimpleNamespace(layers=[], tables=[Layer(["OBJECTID", "npdes_permit", "state"])]))
sys.modules["arcgis"] = fake_arcgis
sys.modules["arcgis.features"] = fake_features

from sync import publish_agol as P   # noqa: E402

items = {"L1": Item("L1"), "D1": Item("D1")}
gis = types.SimpleNamespace(
    content=types.SimpleNamespace(
        get=items.get,
        categories=types.SimpleNamespace(assign_to_items=lambda items: calls.append(("categories", items)))))
failed = P.apply_metadata(gis, "icis_scores", items["L1"], "D1", "export X")
assert failed == [], failed
props = sorted(M.item_properties("icis_scores", "x"))
assert ("update", "L1", props, None) in calls and ("update", "D1", props, None) in calls
assert ("categories", [{"L1": {"categories": M.ITEMS["icis_scores"]["categories"]}}]) in calls
assert ("fields", 2) in calls
assert ("update", "L1", None, "tpqa_icis_location_scores_metadata.xml") in calls

# a refused part is reported, the rest still applied
calls.clear()
gis.content.categories.assign_to_items = lambda items: (_ for _ in ()).throw(RuntimeError("no such category"))
failed = P.apply_metadata(gis, "icis_scores", items["L1"], None, "export X")
assert len(failed) == 1 and failed[0].startswith("categories") and ("fields", 2) in calls
print("agol metadata tests passed")
