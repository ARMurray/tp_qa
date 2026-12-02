"""
app.py -- CWNS treatment-plant location viewer
==============================================
Every CWNS treatment plant on a map, coloured by location status (verified,
moved, kept, flagged, not assessed). Modelled on sewershed_plus's viewer
(deck.gl front end, one Python process), but with no tiles: ~18k points go
to the browser as one gzipped JSON, so nothing needs tippecanoe or WSL.

Run (work computer, from this folder):
    python app.py                      # http://localhost:8050
    python app.py --port 8051

Data is assembled at startup by build_data.py: the 13 output if
correction/diagnostics/output_multi/cwns_corrected_locations.parquet exists
(output/ with TPQA_SEED_MODE=cwns_only), otherwise a preview from the
master. Restart after pulling new output, or
hit /api/reload.

Requires: starlette, uvicorn, pandas, pyarrow, geopandas (all already in
the review app's environment).

DEPLOYED (2026-12-02): a bundle staged by deploy/stage_bundle.py (Posit
Connect) reads everything from its data/ folder, parcels from the bundled file
(explore.BundledParcels), and writes verdicts to a hosted database
(VIEWER_DB_URL, webstore.py) as 'pending' under the signed-in Connect user,
for the owner to accept into app.db round 900 (review_app/sync/
pull_web_verdicts.py). No app.db there, no /api/reload. VIEWER_READONLY=1 (or
"readonly": true in bundle.json) turns saving off altogether.
"""
import getpass
import time
import argparse
import json
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.gzip import GZipMiddleware
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

import build_data
import explore
import pending
import verdicts
import webstore
from starlette.concurrency import run_in_threadpool

WWW = Path(__file__).resolve().parent / "www"

_lock = threading.Lock()
_payload: bytes = b""
_sites: bytes = b""
_dets: bytes = b""
_meta: dict = {}
_plant_xy = None            # (ids, states, lon, lat) numpy arrays, for "which state is this view in"
_by_id: dict = {}
_base: dict = {}            # plant records as the 13 output has them, before pending verdicts
_data: dict = {}
SCORED = explore.Scored()
PARCELS = explore.make_parcels()
WEB = None                  # webstore.Store when build_data.VERDICT_STORE == "web"
LOCKS: dict = {}            # web: plants in a review round (bundle locks.json), refused like app.db's locks
_refreshed = 0.0
REFRESH_S = 60              # web: other users' verdicts appear within a minute


def _web():
    global WEB, LOCKS
    if WEB is None:
        WEB = webstore.from_env()
        if WEB is None:
            raise RuntimeError("VIEWER_DB_URL is not set: the deployed viewer needs its database "
                               "(an environment variable on the Connect content)")
        LOCKS = webstore.load_locks(build_data.BUNDLE_DIR / "locks.json" if build_data.BUNDLE_DIR else None)
    return WEB


def _saved() -> dict:
    """{cwns_id: verdict row} from wherever this viewer's verdicts live, plus the locks."""
    if build_data.READONLY:
        return {}
    if build_data.VERDICT_STORE == "web":
        rows = {pid: {**l, "cwns_id": pid, "viewer": False, "locked": True} for pid, l in LOCKS.items()}
        rows.update(_web().status())
        return rows
    return verdicts.status()


def _user(request) -> str:
    """The signed-in user: Posit Connect passes it in RStudio-Connect-Credentials. Locally, the OS user."""
    raw = request.headers.get("RStudio-Connect-Credentials")
    if raw:
        try:
            u = json.loads(raw).get("user")
            if u:
                return str(u)
        except ValueError:
            pass
    return getpass.getuser()


def _point_of_parcel(state, uuid):
    """(lat, lon) of a parcel's point-on-surface -- the point update_master_locations writes for a
    candidate_correct verdict (GEOS PointOnSurface there and here). None when the lookup fails."""
    if not state or not uuid:
        return None
    try:
        from shapely.geometry import shape
        feats = PARCELS.by_uuids(state, [uuid])
        if not feats or not feats[0].get("geometry"):
            return None
        pt = shape(feats[0]["geometry"]).representative_point()
        return pt.y, pt.x
    except Exception as e:
        print(f"[viewer] parcel point for {uuid} ({state}) failed: {e}")
        return None


def _refresh_pending() -> None:
    """Overlay saved verdicts the map's data does not reflect yet (pending.py), re-serialize."""
    global _payload, _meta, _by_id, _refreshed
    _refreshed = time.monotonic()
    try:
        saved = _saved()
        if build_data.VERDICT_STORE == "web":     # locks.json rows refuse saves; they are not verdicts to draw
            saved = {k: v for k, v in saved.items() if not v.get("locked")}
    except Exception as e:
        print(f"[viewer] verdicts unreadable ({build_data.VERDICT_STORE}), no pending verdicts shown: {e}")
        saved = {}
    over = pending.apply(_base, saved, _data.get("built"), _point_of_parcel)
    plants = [over.get(p["id"], p) for p in _data["plants"]]
    counts: dict = {}
    for p in plants:
        counts[p["status"]] = counts.get(p["status"], 0) + 1
    d = {**_data, "plants": plants, "counts": counts}
    with _lock:
        _payload = json.dumps(d, separators=(",", ":")).encode("utf-8")
        _meta = {**_meta, **{k: d[k] for k in ("source", "cutoff", "counts")}}
        _by_id = {p["id"]: p for p in plants}
    if over:
        print(f"[viewer] pending verdicts shown: {len(over)}")


def load() -> None:
    global _sites, _dets, _plant_xy, _base, _data
    d = build_data.build()
    sites = build_data.build_sites()
    dets = build_data.build_detections()
    with _lock:
        _data = d
        _base = {p["id"]: p for p in d["plants"]}
        _sites = json.dumps(sites, separators=(",", ":")).encode("utf-8")
        _dets = json.dumps(dets, separators=(",", ":")).encode("utf-8")
        import numpy as np
        ps = [p for p in d["plants"] if p["lat"] is not None]
        _plant_xy = (np.array([p["state"] or "" for p in ps]),
                     np.array([p["lon"] for p in ps]), np.array([p["lat"] for p in ps]))
    _meta["readonly"] = build_data.READONLY
    _meta["verdicts"] = "none" if build_data.READONLY else build_data.VERDICT_STORE
    if build_data.VERDICT_STORE == "web" and not build_data.READONLY:
        _web()
    _meta["parcels"] = "bundled" if build_data.PARCELS_BUNDLE else "mirror"
    _refresh_pending()
    SCORED.load()
    _meta["explore"] = SCORED.source
    print(f"[viewer] explore: {SCORED.source}")
    print(f"[viewer] {d['source']}: {len(d['plants']):,} plants, "
          f"{len(sites['features']):,} sites, {len(dets):,} detections")


class NoCacheStatic(StaticFiles):
    """The viewer's JS/CSS change with every git pull; never serve a stale copy."""

    async def get_response(self, path, scope):
        resp = await super().get_response(path, scope)
        resp.headers["Cache-Control"] = "no-cache"
        return resp


async def index(request):
    return FileResponse(WWW / "index.html", headers={"Cache-Control": "no-cache"})


async def plants(request):
    if build_data.VERDICT_STORE == "web" and time.monotonic() - _refreshed > REFRESH_S:
        await run_in_threadpool(_refresh_pending)       # pick up other users' verdicts
    with _lock:
        body = _payload
    return Response(body, media_type="application/json",
                    headers={"Cache-Control": "no-store"})


async def sites(request):
    with _lock:
        body = _sites
    return Response(body, media_type="application/geo+json",
                    headers={"Cache-Control": "no-store"})


async def detections(request):
    with _lock:
        body = _dets
    return Response(body, media_type="application/json",
                    headers={"Cache-Control": "no-store"})


def _bbox(request):
    q = request.query_params
    return tuple(float(q[k]) for k in ("w", "s", "e", "n"))


def _states_near(w, s, e, n) -> list[str]:
    """States of the plants in or near the window -- the parcel store is
    split by state, and a window on a border needs both."""
    st, lon, lat = _plant_xy
    pad = 0.25
    m = (lon >= w - pad) & (lon <= e + pad) & (lat >= s - pad) & (lat <= n + pad)
    found = sorted(set(st[m]) - {""})
    if not found and len(lon):
        cx, cy = (w + e) / 2, (s + n) / 2
        found = [st[int(((lon - cx) ** 2 + (lat - cy) ** 2).argmin())]]
    return found


def _annotate(features):
    for f in features:
        f["properties"]["cand"] = SCORED.by_parcel.get(f["properties"]["ll_uuid"], [])
    return features


async def plant_candidates(request):
    pid = request.path_params["pid"]
    return JSONResponse({"candidates": SCORED.candidates_of(pid),
                         "loaded": bool(len(SCORED.cands))})


async def parcels_by_id(request):
    q = request.query_params
    state = q.get("state", "")
    ids = [u for u in q.get("ids", "").split(",") if u]
    if not state or not ids:
        return JSONResponse({"type": "FeatureCollection", "features": []})
    try:
        feats = await run_in_threadpool(PARCELS.by_uuids, state, ids)
    except Exception as e:
        return JSONResponse({"error": f"parcel lookup failed: {e}"}, status_code=500)
    return JSONResponse({"type": "FeatureCollection", "features": _annotate(feats)})


async def parcels_in_view(request):
    try:
        w, s, e, n = _bbox(request)
    except (KeyError, ValueError):
        return JSONResponse({"error": "need w,s,e,n"}, status_code=400)
    states = _states_near(w, s, e, n)
    try:
        res = await run_in_threadpool(PARCELS.in_view, states, w, s, e, n)
    except Exception as e:
        return JSONResponse({"error": f"parcel lookup failed: {e}"}, status_code=500)
    return JSONResponse({"type": "FeatureCollection", "features": _annotate(res["features"]),
                         "too_big": res["too_big"], "truncated": res.get("truncated", False),
                         "states": states, "skipped": res.get("skipped", [])})


async def objects_in_view(request):
    try:
        w, s, e, n = _bbox(request)
    except (KeyError, ValueError):
        return JSONResponse({"error": "need w,s,e,n"}, status_code=400)
    return JSONResponse(SCORED.objects_in(w, s, e, n))


def _refused():
    return JSONResponse({"error": "read-only copy of the viewer: verdicts are not saved here"}, status_code=403)


async def verdict_status(request):
    if build_data.READONLY:
        return JSONResponse({"round": verdicts.VIEWER_ROUND, "plants": {}, "readonly": True})
    try:
        st = await run_in_threadpool(_saved)
    except Exception as e:
        return JSONResponse({"error": f"verdicts unreadable: {e}"}, status_code=500)
    return JSONResponse(json.loads(json.dumps(
        {"round": verdicts.VIEWER_ROUND, "plants": st, "web": build_data.VERDICT_STORE == "web",
         "user": _user(request)}, default=str)))


async def verdict_save(request):
    if build_data.READONLY:
        return _refused()
    payload = await request.json()
    pid = str(payload.get("cwns_id") or "")
    plant = _base.get(pid)          # the model's record, not a pending overlay of an earlier verdict
    user = _user(request)

    def web_save():
        if pid in LOCKS:
            l = LOCKS[pid]
            raise ValueError(verdicts.locked_message(pid, l.get("review_round"), l.get("reviewed")))
        row = verdicts.build_row(payload, plant, SCORED.candidates_of(pid), reviewer=user)
        return _web().save({k: v for k, v in row.items() if k in webstore.COLS})
    try:
        if build_data.VERDICT_STORE == "web":
            row = await run_in_threadpool(web_save)
        else:
            row = await run_in_threadpool(verdicts.save, payload, plant, SCORED.candidates_of(pid))
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    except Exception as e:
        return JSONResponse({"error": f"could not write app.db: {e}"}, status_code=500)
    await run_in_threadpool(_refresh_pending)
    return JSONResponse(json.loads(json.dumps({"saved": row, "plant": _by_id.get(pid)}, default=str)))


async def verdict_undo(request):
    if build_data.READONLY:
        return _refused()
    payload = await request.json()
    pid = str(payload.get("cwns_id") or "")
    if build_data.VERDICT_STORE == "web":
        ok = await run_in_threadpool(_web().withdraw, pid, _user(request))
    else:
        ok = await run_in_threadpool(verdicts.undo, pid)
    await run_in_threadpool(_refresh_pending)
    return JSONResponse({"undone": ok, "plant": _by_id.get(pid)})


async def meta(request):
    with _lock:
        return JSONResponse(_meta)


async def reload(request):
    if build_data.READONLY or build_data.BUNDLE_DIR:     # a deployed copy reloads by redeploying
        return JSONResponse({"error": "reload is off in a deployed copy; redeploy instead"}, status_code=403)
    load()
    return JSONResponse({"status": "reloaded", **_meta})


@asynccontextmanager
async def lifespan(app):
    load()
    yield


app = Starlette(
    routes=[
        Route("/", index),
        Route("/data/plants.json", plants),
        Route("/data/sites.geojson", sites),
        Route("/data/detections.json", detections),
        Route("/api/meta", meta),
        Route("/api/plant/{pid}/candidates", plant_candidates),
        Route("/api/parcels", parcels_by_id),
        Route("/api/parcels_in_view", parcels_in_view),
        Route("/api/objects", objects_in_view),
        Route("/api/verdicts", verdict_status),
        Route("/api/verdict", verdict_save, methods=["POST"]),
        Route("/api/verdict/undo", verdict_undo, methods=["POST"]),
        Route("/api/reload", reload, methods=["GET", "POST"]),
        Mount("/static", NoCacheStatic(directory=WWW), name="static"),
    ],
    middleware=[Middleware(GZipMiddleware, minimum_size=1000)],
    lifespan=lifespan,
)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8050)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)
