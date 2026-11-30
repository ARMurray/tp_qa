"""
pending.py -- show saved verdicts on the map before they reach the master
=========================================================================
A verdict is written to review_app/data/app.db the moment it is saved (viewer
or review app). It reaches the master only when close_round runs, and the
map's plants only when 13 is rebuilt from that master. Until then the map
showed the plant as if nothing had happened.

This overlays every saved verdict the map's data does not reflect yet:

    reported_correct          -> status pending_correct,   drawn at the reported point
    candidate_correct         -> status pending_corrected, drawn at the parcel's
                                 point-on-surface (what update_master_locations
                                 will write), with the move line from the reported point
    truth_outside_candidates  -> status pending_corrected, drawn at the clicked point

A verdict counts as "not reflected yet" when the plant is not verified in the
map's data, or when the verdict was saved after that data was built (a
re-verdict). needs_info changes nothing, and holdout verdicts never reach the
master, so neither is overlaid.

The overlay is display only. It writes nothing; the master still changes only
through close_round.
"""
import copy
import math

import pandas as pd

PENDING_STATUSES = {"reported_correct": "pending_correct",
                    "candidate_correct": "pending_corrected",
                    "truth_outside_candidates": "pending_corrected"}
VERIFIED = {"verified_correct", "verified_corrected"}


def _hav_m(lat1, lon1, lat2, lon2):
    if None in (lat1, lon1, lat2, lon2):
        return None
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 6371008.8 * 2 * math.asin(math.sqrt(a))


def _ts(v):
    try:
        t = pd.Timestamp(v)
    except (ValueError, TypeError):
        return None
    if pd.isna(t):
        return None
    return t.tz_convert("UTC").tz_localize(None) if t.tzinfo else t


def is_pending(base: dict, v: dict, built) -> bool:
    if not v.get("reviewed") or v.get("plant_verdict") not in PENDING_STATUSES or v.get("is_holdout"):
        return False
    if base.get("status") not in VERIFIED:
        return True
    at, b = _ts(v.get("reviewed_at")), _ts(built)
    return at is not None and b is not None and at > b


def overlay(base: dict, v: dict, point_of_parcel) -> dict:
    """A copy of the plant record as the verdict will leave it. point_of_parcel(state, ll_uuid) -> (lat, lon)
    or None."""
    p = copy.copy(base)
    verdict = v["plant_verdict"]
    lat = lon = None
    if verdict == "reported_correct":
        lat, lon = base.get("rlat"), base.get("rlon")
    elif verdict == "truth_outside_candidates":
        lat, lon = v.get("truth_latitude"), v.get("truth_longitude")
    elif verdict == "candidate_correct" and v.get("selected_ll_uuid"):
        pt = point_of_parcel(base.get("state"), v["selected_ll_uuid"])
        if pt:
            lat, lon = pt
        p["parcel"] = v["selected_ll_uuid"]
    p["status"] = PENDING_STATUSES[verdict]
    p["reason"] = None                        # the model's reason no longer describes what is shown
    p["coord"] = "reviewer" if verdict != "reported_correct" else "reported"
    if lat is not None and lon is not None:
        p["lat"], p["lon"] = round(float(lat), 6), round(float(lon), 6)
        d = _hav_m(base.get("rlat"), base.get("rlon"), p["lat"], p["lon"])
        p["moved_m"] = None if d is None else round(d)
    p["pv"] = {
        "verdict": verdict,
        "round": v.get("review_round"),
        "at": v.get("reviewed_at"),
        "notes": v.get("reviewer_notes"),
        "was": base.get("status"),
        "unplaced": lat is None or lon is None,
    }
    return p


def apply(base_by_id: dict, saved: dict, built, point_of_parcel) -> dict:
    """{cwns_id: overlaid record} for the plants whose saved verdict the map does not reflect yet."""
    out = {}
    for pid, v in saved.items():
        base = base_by_id.get(pid)
        if base is not None and is_pending(base, v, built):
            out[pid] = overlay(base, v, point_of_parcel)
    return out
