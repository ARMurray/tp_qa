"""
10_build_review_queue.py
==========================
Assembles a reviewable batch from 05_run_inference.py's output, per
REVIEW_LOOP_PLAN.md Phase 3.

STAGE 2B: this now uses the OD-aware re-ranker (05b_rerank_candidates.py's
rerank_score) as stage2b_score, ranking candidates by it when available.
stage2a_score (Stage 2a's stage2_prob_correct) is always kept alongside it
so a reviewer can compare both. Falls back to Stage 2a-only scoring (with
stage2b_score left null) if 05b hasn't been run for the requested states --
see the coverage check in main().

TWO REVIEW TASK TYPES, not one -- the plan's per-candidate schema assumes
every queued plant has candidates to choose from. It doesn't, for a reason
the plan itself calls out: the "random" slice exists specifically to catch
CONFIDENT-AND-WRONG STAGE 1 FAILURES, and a plant Stage 1 passed as correct
never went through Stage 2a and has no candidates at all. So:
  - candidate_pick : flagged plants (trigger_reason != "none") with >=1
                      candidate. Reviewer picks from top-K, or says the truth
                      isn't in the list.
  - confirm_reported: plants Stage 1 passed (trigger_reason == "none"), OR
                      flagged plants that lost every candidate (K_RINGS +
                      reported-parcel exclusion left nothing). Reviewer
                      confirms or rejects the REPORTED location directly --
                      there is nothing to rank.
Both task types can appear in the "random" slice. Only candidate_pick can
appear in "uncertain" (there's no uncertainty to measure without candidates).
"holdout" draws from whichever type each holdout plant naturally falls into.

QUEUE COMPOSITION per batch (Phase 3 table):
  holdout    : round 1 only, unlabeled-bin manifest members needing their
               one-time review, not counted against the uncertain/random split
  uncertain  : ~70% of the remainder -- small top1/top2 margin, or Stage 1
               says wrong but best candidate score is low, or nothing above
               the Stage 2a threshold
  random     : ~30% of the remainder -- uniform over ALL scored plants
               (both task types), not just flagged ones. Not droppable.
  audit      : --audit-size N (2026-10-08, round 6 on). A uniform random
               sample of the plants 13_build_corrected_output.py MOVED, drawn
               before the other slices. The only unbiased read of the move
               rule's precision: uncertain over-samples small margins and
               random rarely lands on a move. Needs a current 13 output.
               Multi-source: stratified by how the move was made (Stage 1
               accepting another source's site vs a Stage 2 move), split by
               --audit-stage2-share; each stratum is a uniform sample of its
               own moves, and the weights to combine them are written next to
               the queue (review_queue_round{N}_audit.csv).

MULTI-SOURCE (2026-11-30). Two things the single-seed design got wrong:
  1. plant_summary's reported_ll_uuid is the parcel of the site Stage 1 judged
     BEST, which can be an ICIS / CWNS-geocode site, not the CWNS point's
     parcel. Shown as "the reported location", a reported_correct verdict on it
     would be written to the master as "the CWNS coordinates are right" while
     the reviewer was looking at another source's site. Here reported_ll_uuid
     is reset to the parcel under the CWNS point (01f's seed match); the best
     site's parcel is kept as stage1_best_ll_uuid. Stage 2 pools can hold the
     CWNS point's parcel in multi mode, and picking it as a candidate would be
     recorded as a correction, so it is dropped from the shown candidates: it
     is on the map as the reported parcel, and "reported location is correct"
     is the verdict for it.
  2. A plant Stage 1 accepted at a site WITHOUT the CWNS point (13 moves it:
     loc_basis stage1_accept_seed) had no candidates, so it became a
     confirm_reported task and the audit could not sample it. It is now a
     candidate_pick task (site_pick in site_task): the accepted site's parcel
     plus the plant's other Stage 1 sites, the CWNS point's parcel drawn as
     the reported one. Picking the accepted site confirms the move;
     "reported location is correct" rejects it.

Usage:
    python 10_build_review_queue.py --states OH,MS,DE --round 1
    python 10_build_review_queue.py --states OH,MS,DE --round 1 --batch-size 150
"""
import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C

TOP_K_SHOWN = 5           # candidates actually shown to the reviewer per plant
UNCERTAIN_SHARE = 0.70
RANDOM_SHARE = 0.30
MARGIN_UNCERTAIN_THRESHOLD = 0.10   # top1 - top2 score below this = uncertain
LOW_SCORE_UNCERTAIN_THRESHOLD = 0.60  # best candidate below this = uncertain


def load_stage2a_threshold() -> float:
    path = C.MODELS_DIR / "stage2_optimal_threshold.joblib"
    if not path.exists():
        print(f"  WARNING: {path} not found -- 'no candidate above threshold' "
              f"uncertainty rule will be skipped")
        return None
    return float(joblib.load(path))


def load_holdout_unreviewed() -> set:
    """CWNS_IDs of unlabeled-bin holdout members that don't yet have truth --
    the ones round 1 needs reviewed to make holdout scoring possible at all.
    Labeled-bin holdout members (correct/corrections) already have derivable
    truth and don't need review; see 09_build_holdout.py."""
    manifest_path = C.DATA_DIR / "holdout" / "holdout_manifest.parquet"
    truth_path = C.DATA_DIR / "holdout" / "holdout_truth.parquet"
    if not manifest_path.exists():
        print(f"  WARNING: {manifest_path} not found -- no holdout slice this round")
        return set()
    manifest = pd.read_parquet(manifest_path)
    unlabeled = set(manifest.loc[manifest["bin"] == "unlabeled", "CWNS_ID"].astype(str))
    if truth_path.exists() and len(unlabeled):
        truth = pd.read_parquet(truth_path)
        already_reviewed = set(truth["CWNS_ID"].astype(str))
        unlabeled -= already_reviewed
    return unlabeled


def build_candidate_pick_rows(plant_summary: pd.DataFrame,
                              candidates: pd.DataFrame) -> pd.DataFrame:
    """One row per (plant, candidate), top TOP_K_SHOWN. Ranked by
    stage2b_score normally, but stage2a_score for plants where the
    re-ranker fell back (nothing in the pool fired OD, so stage2b_score
    carries no ranking signal there -- see 05b's own docstring). Both raw
    scores are always kept in the output regardless of which one is used
    to rank."""
    cand = candidates.copy()
    cand = cand.rename(columns={"stage2_prob_correct": "stage2a_score"})

    has_rerank = "rerank_score" in cand.columns
    if has_rerank:
        cand = cand.rename(columns={"rerank_score": "stage2b_score"})
    else:
        cand["stage2b_score"] = np.nan
    if "rerank_fallback" not in cand.columns:
        cand["rerank_fallback"] = False

    if has_rerank:
        cand["_rank_score"] = np.where(
            cand["rerank_fallback"], cand["stage2a_score"], cand["stage2b_score"])
    else:
        cand["_rank_score"] = cand["stage2a_score"]

    cand = cand.sort_values(["CWNS_ID", "_rank_score"], ascending=[True, False])
    cand["candidate_rank"] = cand.groupby("CWNS_ID").cumcount() + 1
    cand = cand[cand["candidate_rank"] <= TOP_K_SHOWN].copy()

    margins = (cand[cand["candidate_rank"].isin([1, 2])]
               .pivot(index="CWNS_ID", columns="candidate_rank", values="_rank_score"))
    if 2 in margins.columns:
        margins["score_margin"] = margins[1] - margins[2]
    else:
        margins["score_margin"] = 0.0
    margins = margins[["score_margin"]].reset_index()

    cand = cand.merge(margins, on="CWNS_ID", how="left")
    cand = cand.drop(columns=["_rank_score"])
    cand["review_task"] = "candidate_pick"
    cand = attach_candidate_od(cand)
    return cand


# Detection summary carried through to the reviewer, per candidate parcel.
# Deliberately a short list: n objects and max confidence are what a human
# can actually weigh while deciding, and the dominant class says what the
# detector thinks it saw. The full od_* feature set (per-class counts, tile
# fractions) belongs in training tables, not on screen.
OD_DISPLAY_COLS = ["od_ran", "od_has_detection", "od_n_objects",
                   "od_max_confidence", "od_dominant_class"]


def attach_candidate_od(cand: pd.DataFrame) -> pd.DataFrame:
    """Join 01e's per-candidate detection results onto the queue rows.

    WHY THIS IS HERE: the reviewer needs to see whether the detector fired on
    a candidate, and the tile-selection step after a review round needs the
    same fact to decide what is worth labelling next (a parcel that fired but
    was NOT chosen is a false positive, which is the most informative thing
    the round can produce). Both happen on the local machine, and neither can
    reach the HPC's od_features_candidates_train/. So it travels with the
    queue.

    ORDERING: this requires 01e to have run BEFORE the queue is built. That
    works out -- 01e and this script both read data/inference/, so 01e slots
    between 05 (+ merge_05_shards) and 10 with no reordering.

    MISSING OD IS NOT AN ERROR. If 01e has not run for these plants the
    columns come through null and the review app shows "not run" rather than
    a misleading zero. An absent detection and a detection of nothing are
    different things, and od_ran is what separates them.
    """
    # Queue root FIRST: it is the one written specifically for this purpose, by
    # 01e --from-queue, and it is the only one that covers the uncertain/random
    # slices at all. The other two are read as a fallback because a plant that
    # happens to be in the holdout or corrections bins may already have a
    # result there, and recomputing it would be waste.
    #
    # Ordering matters because of the keep="last" dedup below: later frames win,
    # so the fallbacks are listed after the queue root, not before.
    roots = [C.OD_CAND_TRAIN_DIR / "candidates",
             C.OD_CAND_DIR / "candidates",
             C.OD_CAND_QUEUE_DIR / "candidates"]
    if C.MULTI:
        # confirm_reported rows show the site Stage 1 judged (a seed site); its detections are in 01e
        # --seed-sites output. First = lowest priority under the keep="last" dedup below.
        roots.insert(0, C.OD_SEED_SITES_DIR / "candidates")
    frames = []
    for root in roots:
        if not root.exists():
            continue
        for f in sorted(root.rglob("*.parquet"), key=lambda p: p.stat().st_mtime):
            try:
                # Provenance travels with each row (dropped before the queue is
                # written): which root it came from, and whether the file
                # predates the deployed best.pt -- i.e. whether it can have
                # been produced by the current detector at all.
                frames.append(pd.read_parquet(f).assign(
                    _od_root=root.parent.name, _od_mtime=f.stat().st_mtime))
            except Exception as e:
                print(f"  WARNING: could not read {f.name}: {e}")

    if not frames:
        print("  No 01e candidate detection output found -- queue will carry no "
              "detection stats. Run 01e before 10 if the reviewer should see them.")
        for c in OD_DISPLAY_COLS:
            cand[c] = None
        return cand

    od = pd.concat(frames, ignore_index=True)
    od["CWNS_ID"] = od["CWNS_ID"].astype(str)
    od["ll_uuid"] = od["ll_uuid"].astype(str)
    # mtime-sorted, keep last: same resume/reflush dedup every other reader of
    # these append-only dirs uses.
    od = od.drop_duplicates(subset=["CWNS_ID", "ll_uuid"], keep="last")
    keep = (["CWNS_ID", "ll_uuid"] + [c for c in OD_DISPLAY_COLS if c in od.columns]
            + ["_od_root", "_od_mtime"])
    missing = [c for c in OD_DISPLAY_COLS if c not in od.columns]
    if missing:
        print(f"  NOTE: 01e output has no {missing} -- older run? Those will be null.")

    n_before = len(cand)
    cand["CWNS_ID"] = cand["CWNS_ID"].astype(str)
    cand["ll_uuid"] = cand["ll_uuid"].astype(str)
    # The re-ranked candidates already carry these columns: 05b joins 01e's
    # holdout output and FILLS the gaps (od_ran/od_has_detection -> False,
    # od_n_* -> 0) because the model needs a value. Merging on top of them
    # makes pandas suffix both sides _x/_y, leaving no plain od_has_detection
    # (KeyError, 2026-09-24). Drop 05b's copies and take the raw 01e values,
    # where null still means "never examined" -- the distinction the review
    # card's "not run" relies on, and the one 05b's fill erases.
    cand = cand.drop(columns=[c for c in OD_DISPLAY_COLS if c in cand.columns])
    cand = cand.merge(od[keep], on=["CWNS_ID", "ll_uuid"], how="left")
    assert len(cand) == n_before, \
        "detection join changed the row count -- duplicate (CWNS_ID, ll_uuid) in 01e output"
    for c in missing:
        cand[c] = None

    n_hit = int(cand["od_has_detection"].fillna(False).astype(bool).sum())
    n_known = int(cand["od_ran"].notna().sum())
    print(f"  Detection stats attached: {n_known}/{len(cand)} candidate(s) have "
          f"an 01e result, {n_hit} fired")
    return cand


def report_od_provenance(rows: pd.DataFrame) -> None:
    """Where the QUEUED candidates' detection stats came from.

    attach_candidate_od runs over every candidate before plants are chosen, so
    its own count describes the national table. This one describes what the
    reviewer will actually see. A result older than the deployed best.pt was
    written by a previous detector -- 01e's resume cannot tell, and the
    national od_features_candidates/ root can hold a whole --all run from one.
    """
    if "_od_root" not in rows.columns or rows.empty:
        return
    pts = sorted((C.OD_MODEL_DIR).rglob("*.pt"),
                 key=lambda p: p.stat().st_mtime, reverse=True)
    model_mtime = pts[0].stat().st_mtime if pts else None
    have = rows[rows["_od_root"].notna()]
    print(f"\n  Queued candidates with detection stats: {len(have)}/{len(rows)}")
    for root, n in have["_od_root"].value_counts().items():
        print(f"    from {root:<32} {n}")
    if model_mtime is not None and len(have):
        stale = int((have["_od_mtime"] < model_mtime).sum())
        print(f"    written BEFORE the deployed best.pt: {stale}"
              + ("  <-- a previous detector's output; re-run 01e SCOPE=queue "
                 "with NORESUME=1, then 10 again" if stale else ""))


def build_confirm_reported_rows(plant_summary: pd.DataFrame,
                                cwns_ids: set) -> pd.DataFrame:
    """One row per plant with nothing to rank -- reviewer confirms/rejects the
    reported location directly."""
    rows = plant_summary[plant_summary["CWNS_ID"].isin(cwns_ids)].copy()
    rows["candidate_rank"] = pd.NA
    rows["ll_uuid"] = rows["reported_ll_uuid"]
    rows["stage2a_score"] = np.nan
    rows["stage2b_score"] = np.nan
    rows["score_margin"] = np.nan
    rows["rerank_fallback"] = False
    rows["review_task"] = "confirm_reported"
    keep_cols = ["CWNS_ID", "STATE_CODE", "ll_uuid", "candidate_rank",
                 "stage2a_score", "stage2b_score", "score_margin",
                 "rerank_fallback", "review_task"]
    return rows[[c for c in keep_cols if c in rows.columns]]


def load_cwns_point_parcels(plant_summary: pd.DataFrame) -> pd.Series:
    """CWNS_ID -> ll_uuid of the parcel the CWNS point falls on, from 01f's seed -> parcel match (the same
    lookup 13's add_provenance uses for cwns_point_ll_uuid). Missing = the point is on no parcel."""
    import seed_sites as SS
    states = sorted(plant_summary["STATE_CODE"].dropna().astype(str).unique())
    _, sp = SS.load_sites(states=states, cwns_ids=set(plant_summary["CWNS_ID"].astype(str)))
    sp = sp[sp["source"] == "cwns_point"].drop_duplicates("CWNS_ID")
    return sp.set_index(sp["CWNS_ID"].astype(str))["ll_uuid"].astype(str)


def apply_multi_reported(plant_summary: pd.DataFrame, cwns_parcel: pd.Series) -> pd.DataFrame:
    """Multi-source: reported_ll_uuid := the CWNS point's parcel (module docstring, point 1)."""
    ps = plant_summary.copy()
    ps["stage1_best_ll_uuid"] = ps["reported_ll_uuid"]
    ps["reported_ll_uuid"] = ps["CWNS_ID"].astype(str).map(cwns_parcel)
    differs = ps["stage1_best_ll_uuid"].notna() & (
        ps["stage1_best_ll_uuid"].astype(str) != ps["reported_ll_uuid"].fillna("").astype(str))
    print(f"  Multi-source: reported parcel reset to the CWNS point's parcel; "
          f"{int(differs.sum()):,} plant(s) had another site's parcel there "
          f"({int(ps['reported_ll_uuid'].isna().sum()):,} CWNS points on no parcel)")
    return ps


def seed_accept_ids(plant_summary: pd.DataFrame) -> set:
    """Plants Stage 1 accepted at a site WITHOUT the CWNS point -- 13's seed_move rule, same test."""
    if "accepted_sources" not in plant_summary.columns:
        return set()
    acc = plant_summary["accepted_sources"]
    m = ((plant_summary["trigger_reason"] == "none") & acc.notna()
         & ~acc.fillna("").astype(str).str.contains("cwns_point"))
    return set(plant_summary.loc[m, "CWNS_ID"].astype(str))


def _hav_m(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = (np.radians(pd.to_numeric(v, errors="coerce").astype(float))
                              for v in (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371008.8 * 2 * np.arcsin(np.sqrt(a))


def build_site_pick_rows(plant_summary: pd.DataFrame, sites: pd.DataFrame,
                         cwns_ids: set) -> pd.DataFrame:
    """candidate_pick rows for Stage 1 seed-site accepts: rank 1 is the accepted site's parcel, then the
    plant's other Stage 1 sites by Stage 1 score. Sites on the CWNS point's parcel are left out (that parcel is
    the reported one on the map). No Stage 2 scores; distance_m is from the CWNS point."""
    ps = plant_summary[plant_summary["CWNS_ID"].astype(str).isin(cwns_ids)].copy()
    ps["CWNS_ID"] = ps["CWNS_ID"].astype(str)
    s = sites.copy()
    s["CWNS_ID"] = s["CWNS_ID"].astype(str)
    s = s[s["CWNS_ID"].isin(cwns_ids) & s["rep_ll_uuid"].notna()]
    s = s.merge(ps[["CWNS_ID", "STATE_CODE", "accepted_site_id", "reported_ll_uuid",
                    "LATITUDE", "LONGITUDE"]], on="CWNS_ID", how="inner")
    s["ll_uuid"] = s["rep_ll_uuid"].astype(str)
    s = s[s["ll_uuid"] != s["reported_ll_uuid"].fillna("").astype(str)]
    s["_accepted"] = s["site_id"] == s["accepted_site_id"]
    s = s.sort_values(["CWNS_ID", "_accepted", "stage1_prob_correct"], ascending=[True, False, False])
    s = s.drop_duplicates(["CWNS_ID", "ll_uuid"])
    s["candidate_rank"] = s.groupby("CWNS_ID").cumcount() + 1
    s = s[s["candidate_rank"] <= TOP_K_SHOWN].copy()
    lost = cwns_ids - set(s.loc[s["_accepted"], "CWNS_ID"])
    if lost:
        print(f"  WARNING: {len(lost)} seed-site accept(s) have no accepted-site parcel to show "
              f"(e.g. {sorted(lost)[:5]}); their rows are built without it")
    s["distance_m"] = _hav_m(s["LATITUDE"], s["LONGITUDE"], s["site_lat"], s["site_lon"]).round(0)
    s["within_1km"] = s["distance_m"] <= 1000
    s["within_5km"] = s["distance_m"] <= 5000
    s["stage2a_score"] = np.nan
    s["stage2b_score"] = np.nan
    s["score_margin"] = np.nan
    s["rerank_fallback"] = False
    s["review_task"] = "candidate_pick"
    s["site_task"] = "site_pick"
    s["osm_ww"] = s["osm_site"] if "osm_site" in s.columns else pd.NA
    keep = ["CWNS_ID", "STATE_CODE", "ll_uuid", "candidate_rank", "stage2a_score", "stage2b_score",
            "score_margin", "rerank_fallback", "review_task", "site_task", "distance_m",
            "within_1km", "within_5km", "osm_ww"]
    out = attach_candidate_od(s[keep].reset_index(drop=True))
    print(f"  Seed-site accepts as candidate_pick: {out['CWNS_ID'].nunique():,} plant(s), "
          f"{len(out):,} site candidate(s)")
    return out


def classify_uncertain(plant_summary: pd.DataFrame, cand_pick_rows: pd.DataFrame,
                       stage2a_threshold: float | None) -> set:
    """Plants eligible for the 'uncertain' slice -- candidate_pick only, per
    the module docstring. Three OR'd rules, matching Phase 3's table with
    stage2a substituted for stage2b."""
    if cand_pick_rows.empty:
        return set()

    per_plant = cand_pick_rows.groupby("CWNS_ID").agg(
        top_score=("stage2a_score", "max"),
        margin=("score_margin", "first"),
    ).reset_index()

    small_margin = per_plant.loc[per_plant["margin"] < MARGIN_UNCERTAIN_THRESHOLD, "CWNS_ID"]
    low_top_score = per_plant.loc[per_plant["top_score"] < LOW_SCORE_UNCERTAIN_THRESHOLD, "CWNS_ID"]

    below_threshold = set()
    if stage2a_threshold is not None:
        below_threshold = set(per_plant.loc[
            per_plant["top_score"] < stage2a_threshold, "CWNS_ID"])

    return set(small_margin) | set(low_top_score) | below_threshold


def load_plant_display_info(plant_summary: pd.DataFrame) -> pd.DataFrame:
    """Descriptive info for the docked plant-info panel -- population served
    and address/city/county for identifying the plant, plus a few discharge
    facts. Two sources, both re-read directly here rather than plumbed
    through 05_run_inference.py's output, since plant_summary.parquet was
    deliberately kept narrow (see 05's docstring) and reopening that
    contract risked destabilizing an already-tested script.

    NOTE, UNVERIFIED: no CWNS table I've seen has an explicit facility NAME
    field -- only ADDRESS/CITY/COUNTY_NAME/ZIP_CODE (from PHYSICAL_LOCATION.
    txt, confirmed via CWNSDatabaseDictionaryJanuary2025.xlsx). Using those as
    the identifying info for now. If a name table exists elsewhere in the
    CWNS export and I've missed it, this should be extended, not replaced --
    address/city stay useful regardless."""
    ids = set(plant_summary["CWNS_ID"].astype(str))

    loc = pd.read_csv(C.CWNS_DIR / "PHYSICAL_LOCATION.txt", dtype=str, encoding="latin1")
    loc = loc[loc["CWNS_ID"].isin(ids)]
    loc_cols = ["CWNS_ID", "ADDRESS", "CITY", "COUNTY_NAME", "ZIP_CODE"]
    loc = loc[[c for c in loc_cols if c in loc.columns]].drop_duplicates(subset="CWNS_ID")

    plant_features_path = C.FEATURES_OUTPUT_DIR / "05_plant_features.parquet"
    pf_cols = ["CWNS_ID", "pop_served", "subdivision", "place", "county", "is_rural",
               "surface_water_discharge", "requires_npdes", "any_reuse"]
    if plant_features_path.exists():
        pf = pd.read_parquet(plant_features_path)
        pf["CWNS_ID"] = pf["CWNS_ID"].astype(str)
        pf = pf[pf["CWNS_ID"].isin(ids)]
        pf = pf[[c for c in pf_cols if c in pf.columns]].drop_duplicates(subset="CWNS_ID")
    else:
        print(f"  WARNING: {plant_features_path} not found -- pop_served/discharge "
              f"info will be missing from the plant-info panel")
        pf = pd.DataFrame(columns=pf_cols)

    return loc.merge(pf, on="CWNS_ID", how="outer")


def load_previously_reviewed_ids() -> set:
    """Every CWNS_ID that appears in ANY previously-uploaded review_log_round*
    or holdout_truth_round* parquet, regardless of round -- these are the
    same files review_app/sync/close_round.py already writes into
    data/outgoing/, so this needs no new plumbing. Covers every verdict type including needs_info: a plant that
    was reviewed and skipped as needs_info still shouldn't silently
    resurface in the very next round's random/uncertain draw -- if you want
    to deliberately re-queue it, that's a choice to make explicitly, not a
    default.

    Added 2026-08-28 after realizing this script had no awareness of prior
    rounds at all -- holdout already excluded correctly (round>1 skips that
    slice), uncertain/random did not, and nothing stopped a round 2 draw
    from re-selecting plants already reviewed in round 1."""
    incoming_dir = C.DATA_DIR / "review_log_incoming"
    if not incoming_dir.exists():
        return set()
    ids = set()
    for pattern in ("review_log_round*.parquet", "holdout_truth_round*.parquet"):
        for path in incoming_dir.glob(pattern):
            try:
                df = pd.read_parquet(path, columns=None)
            except Exception as e:
                print(f"  WARNING: could not read {path.name} for prior-round "
                      f"exclusion: {e}")
                continue
            id_col = "cwns_id" if "cwns_id" in df.columns else "CWNS_ID"
            ids |= set(df[id_col].astype(str))
    return ids


AUDIT_STRATA = {"stage1_accept_seed": "stage1_site", "stage2_move": "stage2"}


def draw_audit(n: int, plant_summary: pd.DataFrame, pickable: set,
               holdout_ids: set, reranked_summary: Path, rng,
               allow_stale: bool, stage2_share: float = 0.5) -> tuple[set, pd.DataFrame]:
    """Random sample of n plants that 13 marked status == 'moved', restricted to plants still in the pool
    (not reviewed before, not holdout) and with candidates to pick from -- the moved-to parcel is among those
    shown (the app shows audit candidates shuffled and unscored), so the reviewer judges the move by picking
    the true parcel.

    Multi-source: stratified by loc_basis -- Stage 1 accepting another source's site (stratum stage1_site) vs a
    Stage 2 move (stage2) -- with round(n * stage2_share) drawn from stage2. Each stratum is a uniform sample of
    ITS eligible moves; weight = eligible / drawn is what combines them into one national rate. Single-seed: one
    stratum, as before. Returns (chosen ids, one row per chosen plant with stratum and weight)."""
    path = C.OUTPUT_DIR / "cwns_corrected_locations.parquet"
    if not path.exists():
        print(f"ERROR: --audit-size needs 13's output at {path}. Run "
              f"13_build_corrected_output.slurm first.")
        sys.exit(2)
    if (reranked_summary.exists() and path.stat().st_mtime < reranked_summary.stat().st_mtime
            and not allow_stale):
        print(f"ERROR: {path.name} is older than {reranked_summary.name}: 05b ran "
              f"after 13, so 13's moves may not match the current re-rank. Re-run "
              f"13 (or pass --allow-stale-output).")
        sys.exit(2)
    out = pd.read_parquet(path)
    moved = out.loc[out["status"] == "moved"].copy()
    moved["CWNS_ID"] = moved["CWNS_ID"].astype(str)
    if "loc_basis" in moved.columns:
        moved["audit_stratum"] = moved["loc_basis"].map(AUDIT_STRATA).fillna("other")
    else:
        moved["audit_stratum"] = "stage2"
    pool = set(moved["CWNS_ID"]) & set(plant_summary["CWNS_ID"].astype(str))
    pool &= set(map(str, pickable))
    pool -= set(map(str, holdout_ids))
    moved["eligible"] = moved["CWNS_ID"].isin(pool)
    cut = moved["move_cutoff"].iloc[0] if "move_cutoff" in moved and len(moved) else "?"
    print(f"\nAudit slice: {len(moved):,} plant(s) moved in {path.name} (cutoff {cut}); "
          f"{len(pool):,} eligible (not reviewed before, not holdout, with candidates)")

    strata = sorted(moved["audit_stratum"].unique())
    if len(strata) == 1:
        want = {strata[0]: n}
    else:
        n2 = int(round(n * stage2_share)) if "stage2" in strata else 0
        others = [s for s in strata if s != "stage2"]
        want = {"stage2": n2} if "stage2" in strata else {}
        # what is left goes to the other strata (stage1_site; 'other' only if 13 grows a new basis)
        left = n - n2
        for i, s in enumerate(others):
            want[s] = left // len(others) + (1 if i < left % len(others) else 0)

    chosen, rows = set(), []
    for s in strata:
        elig = sorted(moved.loc[(moved["audit_stratum"] == s) & moved["eligible"], "CWNS_ID"])
        rng.shuffle(elig)
        pick = elig[:want.get(s, 0)]
        n_moved = int((moved["audit_stratum"] == s).sum())
        w = len(elig) / len(pick) if pick else np.nan
        print(f"  {s:<12} moved {n_moved:>6,}  eligible {len(elig):>6,}  drawn {len(pick):>4} "
              f"(target {want.get(s, 0)})  weight {w:.1f}")
        if len(pick) < want.get(s, 0):
            print(f"    NOTE: only {len(pick)} eligible -- {s} is short of {want.get(s, 0)}")
        chosen |= set(pick)
        rows += [(cw, s, len(elig), len(pick), w) for cw in pick]
    side = pd.DataFrame(rows, columns=["CWNS_ID", "audit_stratum", "stratum_eligible",
                                       "stratum_drawn", "weight"])
    extra = [c for c in ["STATE_CODE", "pop_band", "loc_basis", "moved_m", "loc_sources",
                         "nearest_source", "dist_to_final_cwns_addr_m"] if c in moved.columns]
    side = side.merge(moved[["CWNS_ID"] + extra], on="CWNS_ID", how="left")
    if "pop_band" in moved.columns and chosen:
        bands = side["pop_band"].value_counts()
        allb = moved[moved["eligible"]]["pop_band"].value_counts()
        print("  by population band (audit / eligible): " + ", ".join(
            f"{b} {int(bands.get(b, 0))}/{int(allb.get(b, 0))}" for b in allb.index))
    return chosen, side


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", type=str, required=True,
                     help="must match the states 05_run_inference.py was run for")
    ap.add_argument("--round", type=int, required=True,
                     help="review round number. Round 1 includes the holdout slice; "
                          "later rounds should not re-queue holdout plants.")
    ap.add_argument("--batch-size", type=int, default=150)
    ap.add_argument("--model-version", type=str, default=None,
                     help="tag for provenance. Defaults to today's date if omitted -- "
                          "there is no formal model-versioning scheme yet "
                          "(round_manifest.json doesn't exist yet either, see "
                          "TPQA_MASTER_REFERENCE.md S4 Phase 7).")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--audit-size", type=int, default=0,
                    help="plants to draw at random from 13's moved plants, "
                         "before the uncertain/random split (default 0)")
    ap.add_argument("--audit-stage2-share", type=float, default=0.5,
                    help="multi-source: share of the audit drawn from Stage 2 "
                         "moves; the rest from Stage 1 seed-site accepts (default 0.5)")
    ap.add_argument("--allow-stale-output", action="store_true",
                    help="with --audit-size: use a 13 output older than "
                         "plant_summary_reranked.parquet")
    ap.add_argument("--keep-selection", action="store_true",
                    help="reuse the plants and slices of the existing "
                         "review_queue_round{N}.parquet and rebuild only their "
                         "rows -- for the rebuild after 01e --from-queue and 05b")
    ap.add_argument("--allow-partial-rerank", action="store_true",
                     help="proceed even if some states with flagged plants have no "
                          "reranked candidates (those plants get empty candidate "
                          "lists). Off by default -- the script exits instead.")
    ap.add_argument("--allow-stale-rerank", action="store_true",
                    help="with --keep-selection: build even when 05b's fallback "
                         "flag contradicts the attached detection stats")
    args = ap.parse_args()

    from datetime import date
    model_version = args.model_version or f"unversioned-{date.today().isoformat()}"

    print("=== 10_build_review_queue.py ===")
    print(f"States: {args.states}  |  Round: {args.round}  |  "
          f"Model version tag: {model_version}")

    inference_dir = C.INFERENCE_DIR
    reranked_summary = inference_dir / "plant_summary_reranked.parquet"
    reranked_cands = inference_dir / "stage2_candidates_reranked.parquet"
    if reranked_summary.exists() and reranked_cands.exists():
        print("Using re-ranked (OD-aware) inference output")
        plant_summary = pd.read_parquet(reranked_summary)
        candidates = pd.read_parquet(reranked_cands)

        flagged_states = set(plant_summary.loc[plant_summary["n_candidates"] > 0, "STATE_CODE"])
        reranked_states = set(candidates["STATE_CODE"])
        missing_states = flagged_states - reranked_states
        requested_states = set(s.strip() for s in args.states.split(","))
        missing_states &= requested_states

        if missing_states:
            n_affected_plants = int(plant_summary.loc[
                plant_summary["STATE_CODE"].isin(missing_states)
                & (plant_summary["n_candidates"] > 0), "CWNS_ID"].nunique())
            msg = (f"{len(missing_states)} requested state(s) have flagged plants "
                   f"but NO reranked candidates -- {n_affected_plants} plant(s) "
                   f"would get EMPTY candidate lists: {sorted(missing_states)}\n"
                   f"Run 05b_rerank_candidates.py for these states first, or "
                   f"remove them from --states, or pass --allow-partial-rerank "
                   f"to proceed anyway (NOT recommended for a live review round).")
            if args.allow_partial_rerank:
                print(f"  WARNING (proceeding, --allow-partial-rerank set): {msg}")
            else:
                print(f"  ERROR: {msg}")
                sys.exit(2)
    else:
        print("WARNING: reranked output not found -- run 05b_rerank_candidates.py "
              "first for OD-aware scores. Falling back to Stage 2a-only.")
        plant_summary = pd.read_parquet(inference_dir / "plant_summary.parquet")
        candidates = pd.read_parquet(inference_dir / "stage2_candidates.parquet")

    print(f"\nLoaded {len(plant_summary)} scored plants, "
          f"{len(candidates)} candidate rows")

    # Exclude anything already reviewed in a prior round BEFORE any slice
    # logic runs, so it's structurally impossible for a downstream slice to
    # re-select it -- filtering plant_summary itself rather than filtering
    # each slice separately.
    already_reviewed = load_previously_reviewed_ids()
    if already_reviewed:
        n_before = len(plant_summary)
        plant_summary = plant_summary[~plant_summary["CWNS_ID"].isin(already_reviewed)].copy()
        candidates = candidates[~candidates["CWNS_ID"].isin(already_reviewed)].copy()
        print(f"  Excluding {n_before - len(plant_summary)} plant(s) already "
              f"reviewed in a prior round ({len(already_reviewed)} total prior "
              f"reviews found across all uploaded review_log/holdout_truth files)")

    print("\nLoading plant display info (address/city/county, pop_served, "
          "discharge facts)...")
    plant_display = load_plant_display_info(plant_summary)
    plant_summary = plant_summary.merge(plant_display, on="CWNS_ID", how="left")

    stage2a_threshold = load_stage2a_threshold()

    # ---- Multi-source: the real reported parcel, and Stage 1 seed-site accepts (module docstring) ----
    site_ids = set()
    site_rows = pd.DataFrame()
    if C.MULTI:
        plant_summary["CWNS_ID"] = plant_summary["CWNS_ID"].astype(str)
        candidates["CWNS_ID"] = candidates["CWNS_ID"].astype(str)
        plant_summary = apply_multi_reported(plant_summary, load_cwns_point_parcels(plant_summary))
        rep_of = plant_summary.set_index("CWNS_ID")["reported_ll_uuid"]
        on_rep = candidates["ll_uuid"].astype(str) == candidates["CWNS_ID"].map(rep_of).fillna("").astype(str)
        print(f"  Stage 2 candidates on the CWNS point's parcel, dropped (shown as the reported parcel): "
              f"{int(on_rep.sum()):,} in {candidates.loc[on_rep, 'CWNS_ID'].nunique():,} plant(s)")
        candidates = candidates[~on_rep].copy()
        site_ids = seed_accept_ids(plant_summary)
        sites_path = inference_dir / "stage1_sites.parquet"
        if site_ids and not sites_path.exists():
            print(f"ERROR: {len(site_ids):,} Stage 1 seed-site accepts but no {sites_path}; "
                  f"run merge_05_shards.py (it writes stage1_sites.parquet)")
            sys.exit(2)
        if site_ids:
            site_rows = build_site_pick_rows(plant_summary, pd.read_parquet(sites_path), site_ids)
            site_ids = set(site_rows["CWNS_ID"])

    # ---- Build both review-task row sets ----
    flagged_with_cands = set(
        plant_summary.loc[plant_summary["n_candidates"] > 0, "CWNS_ID"]) - site_ids
    flagged_with_cands &= set(candidates["CWNS_ID"])  # every candidate dropped above -> confirm_reported
    cand_pick_rows = build_candidate_pick_rows(
        plant_summary, candidates[candidates["CWNS_ID"].isin(flagged_with_cands)])
    cand_pick_rows["site_task"] = "stage2_pick"
    uncertain_source = cand_pick_rows   # site picks have no Stage 2 scores to be uncertain about
    if len(site_rows):
        cand_pick_rows = pd.concat([cand_pick_rows, site_rows], ignore_index=True)
    pickable = flagged_with_cands | site_ids

    confirm_ids = set(plant_summary["CWNS_ID"]) - pickable
    confirm_rows = build_confirm_reported_rows(plant_summary, confirm_ids)
    confirm_rows["site_task"] = "confirm_reported"
    print(f"\nReview tasks: {plant_summary['CWNS_ID'].nunique()} plants -- "
          f"{len(flagged_with_cands)} candidate_pick (Stage 2), {len(site_ids)} candidate_pick "
          f"(Stage 1 seed site), {len(confirm_ids)} confirm_reported")

    # ---- Holdout slice (round 1 only) ----
    holdout_ids = load_holdout_unreviewed() if args.round == 1 else set()
    holdout_ids &= set(plant_summary["CWNS_ID"])  # scope to this pilot's states
    print(f"\nHoldout slice: {len(holdout_ids)} unreviewed unlabeled-bin plant(s) "
          f"in this pilot's scope" + ("" if args.round == 1 else " (skipped -- round > 1)"))

    rng = np.random.default_rng(args.seed)

    # ---- Audit: random sample of 13's moved plants, before anything else ----
    audit_selected = set()
    audit_side = None
    if args.audit_size and not args.keep_selection:
        audit_selected, audit_side = draw_audit(
            args.audit_size, plant_summary, pickable, holdout_ids, reranked_summary, rng,
            args.allow_stale_output, args.audit_stage2_share)

    # ---- Uncertain / random, drawn from the NON-holdout pool ----
    non_holdout_ids = set(plant_summary["CWNS_ID"]) - holdout_ids - audit_selected
    uncertain_ids = classify_uncertain(
        plant_summary, uncertain_source[uncertain_source["CWNS_ID"].isin(non_holdout_ids)],
        stage2a_threshold) & non_holdout_ids

    remaining_slots = max(0, args.batch_size - len(holdout_ids) - len(audit_selected))
    n_uncertain_target = round(remaining_slots * UNCERTAIN_SHARE)
    n_random_target = remaining_slots - n_uncertain_target

    uncertain_pool = sorted(uncertain_ids)  # sorted for reproducibility pre-shuffle
    rng.shuffle(uncertain_pool)
    uncertain_selected = set(uncertain_pool[:n_uncertain_target])

    random_pool = sorted(non_holdout_ids - uncertain_selected)
    rng.shuffle(random_pool)
    random_selected = set(random_pool[:n_random_target])

    print(f"\nBatch composition (target size {args.batch_size}):")
    print(f"  holdout   : {len(holdout_ids)}")
    print(f"  audit     : {len(audit_selected)}")
    print(f"  uncertain : {len(uncertain_selected)} (of {len(uncertain_ids)} eligible, "
          f"target {n_uncertain_target})")
    print(f"  random    : {len(random_selected)} (target {n_random_target})")
    if len(uncertain_selected) < n_uncertain_target:
        shortfall = n_uncertain_target - len(uncertain_selected)
        print(f"  NOTE: uncertain pool undersized by {shortfall} -- consider widening "
              f"MARGIN_UNCERTAIN_THRESHOLD/LOW_SCORE_UNCERTAIN_THRESHOLD, or accept a "
              f"smaller batch. Not silently backfilling from random -- that would quietly "
              f"change what 'uncertain' means batch to batch.")

    queue_plant_ids = holdout_ids | audit_selected | uncertain_selected | random_selected
    slice_map = {**{i: "holdout" for i in holdout_ids},
                 **{i: "audit" for i in audit_selected},
                 **{i: "uncertain" for i in uncertain_selected},
                 **{i: "random" for i in random_selected}}

    # --keep-selection: reuse an existing queue's plants and slices, rebuilding
    # only their rows (2026-09-30). The queue is built, 01e runs detection on
    # exactly its candidates, 05b re-ranks them -- and that re-rank changes the
    # score margins the 'uncertain' rule selects on, so a plain rebuild would
    # pick DIFFERENT plants, ones 01e never examined. Same --seed is not enough.
    existing_q = C.REVIEW_QUEUE_DIR / f"review_queue_round{args.round}.parquet"
    if args.keep_selection:
        if not existing_q.exists():
            print(f"ERROR: --keep-selection but {existing_q} does not exist -- build "
                  f"the queue once without it first.")
            sys.exit(2)
        prev = pd.read_parquet(existing_q, columns=["CWNS_ID", "queue_slice"]) \
                 .drop_duplicates(subset="CWNS_ID")
        prev["CWNS_ID"] = prev["CWNS_ID"].astype(str)
        slice_map = dict(zip(prev["CWNS_ID"], prev["queue_slice"]))
        queue_plant_ids = set(slice_map) & set(plant_summary["CWNS_ID"].astype(str))
        lost = set(slice_map) - queue_plant_ids
        print(f"\n--keep-selection: reusing the {len(slice_map)} plant(s) and slices "
              f"of {existing_q.name}")
        if lost:
            print(f"  WARNING: {len(lost)} of them are no longer in the scored "
                  f"output and are dropped: {sorted(lost)[:10]}")

    # ---- Assemble final queue: candidate_pick rows + confirm_reported rows,
    #      for exactly the selected plants, tagged with queue_slice/provenance ----
    cp = cand_pick_rows[cand_pick_rows["CWNS_ID"].isin(queue_plant_ids)].copy()
    report_od_provenance(cp)

    # 05b's re-rank must have SEEN the detections shown next to it. If a plant
    # is marked rerank_fallback ("nothing fired") while a queued candidate
    # carries a detection, 05b ran before 01e --from-queue finished: the
    # scores and order are Stage 2a's with every OD feature empty. Round 5
    # (2026-10-04) shipped like that for all 134 candidate_pick plants.
    if {"rerank_fallback", "od_has_detection"}.issubset(cp.columns) and len(cp):
        per = cp.groupby("CWNS_ID").agg(
            fb=("rerank_fallback", lambda s: bool(s.fillna(False).astype(bool).any())),
            hit=("od_has_detection", lambda s: bool(s.fillna(False).astype(bool).any())))
        bad = int((per["fb"] & per["hit"]).sum())
        print(f"    marked 'nothing fired' by 05b but a detection is attached: {bad}"
              + ("  <-- 05b did not see these detections" if bad else ""))
        if bad and args.keep_selection and not args.allow_stale_rerank:
            print("\nRefusing: re-run 05b_rerank_candidates.slurm AFTER 01e "
                  "--from-queue has finished, then this again. "
                  "(--allow-stale-rerank overrides.)")
            sys.exit(1)
    cr = confirm_rows[confirm_rows["CWNS_ID"].isin(queue_plant_ids)].copy()

    # PARCEL_INFO_COLS: was silently dropped by an earlier version of this
    # script (common_cols only kept CWNS_ID/STATE_CODE/ll_uuid/candidate_rank/
    # stage2a_score/score_margin/review_task) even though owner/lbcs_*/acreage
    # ARE present in cand_pick_rows the whole time -- they're merged in by
    # 05_run_inference.py's run_stage2a() and never removed until this
    # script's final column select threw them away. Confirmed 2026-08-26 by a
    # live reviewer asking for exactly this info and it not being there.
    PARCEL_INFO_COLS = ["owner", "lbcs_activity", "lbcs_ownership", "lbcs_function",
                        "lbcs_structure", "lbcs_site", "ll_gisacre", "ll_bldg_count",
                        "dominant_class_group", "has_ww_keyword", "osm_ww",
                        "distance_m", "within_1km", "within_5km", "data_quality_score"]
    common_cols = ["CWNS_ID", "STATE_CODE", "ll_uuid", "candidate_rank",
                   "stage2a_score", "stage2b_score", "score_margin",
                   "rerank_fallback", "review_task", "site_task"]
    # OD_DISPLAY_COLS: attached by attach_candidate_od() and then dropped right
    # here by an earlier version, which never listed them -- so every review
    # card said "not run" and extract_review_tiles.py could not identify a
    # single false positive (found 2026-09-25, first round with 01e results).
    all_row_cols = common_cols + PARCEL_INFO_COLS + OD_DISPLAY_COLS
    for df in (cp, cr):
        for c in all_row_cols:
            if c not in df.columns:
                df[c] = pd.NA

    queue = pd.concat([cp[all_row_cols], cr[all_row_cols]], ignore_index=True)
    queue["queue_slice"] = queue["CWNS_ID"].map(slice_map)
    queue["model_version"] = model_version
    queue["review_round"] = args.round
    queue["is_holdout"] = queue["queue_slice"] == "holdout"

    # PLANT_INFO_COLS: identifying/descriptive info for the docked plant-info
    # panel. See load_plant_display_info()'s docstring for the "no facility
    # NAME field found" caveat.
    PLANT_INFO_COLS = ["ADDRESS", "CITY", "COUNTY_NAME", "ZIP_CODE",
                       "pop_served", "subdivision", "place", "county", "is_rural",
                       "surface_water_discharge", "requires_npdes", "any_reuse"]
    plant_cols_present = [c for c in PLANT_INFO_COLS if c in plant_summary.columns]

    plant_cols_present += [c for c in ["stage1_best_ll_uuid", "accepted_sources"]
                           if c in plant_summary.columns]
    queue = queue.merge(
        plant_summary[["CWNS_ID", "LATITUDE", "LONGITUDE", "reported_ll_uuid",
                       "stage1_prob_correct", "trigger_reason"] + plant_cols_present],
        on="CWNS_ID", how="left")

    queue = queue.sort_values(
        ["queue_slice", "CWNS_ID", "candidate_rank"],
        na_position="first"
    ).reset_index(drop=True)

    out_dir = C.REVIEW_QUEUE_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"review_queue_round{args.round}.parquet"
    queue.to_parquet(out_path, index=False)
    if audit_side is not None and len(audit_side):
        side_path = out_dir / f"review_queue_round{args.round}_audit.csv"
        audit_side.to_csv(side_path, index=False)
        print(f"Written: {side_path} (audit strata and weights)")

    print(f"\n=== Summary ===")
    print(f"  Plants queued : {len(queue_plant_ids)}")
    print(f"  Queue rows    : {len(queue)} "
          f"({len(cp)} candidate_pick, {len(cr)} confirm_reported)")
    print(f"\nWritten: {out_path}")


if __name__ == "__main__":
    main()