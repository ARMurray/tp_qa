/*
review.js
=========
Drives the review flow: load next plant -> render candidates/task -> collect
verdict -> submit -> load next. Two review_task branches, matching
10_build_review_queue.py's design (see that script's docstring):
  - candidate_pick   : reviewer picks from up to 5 ranked candidates, or says
                        the reported point was right, or says truth is outside
                        the whole list.
  - confirm_reported : nothing to rank -- reviewer confirms/rejects the
                        reported point directly. Still has the
                        truth_outside_candidates path (Phase 4 #1) since
                        Stage 1 could be wrong in a way the reviewer can spot
                        even with no candidates generated.
*/

let map;
let currentPlant = null;
let currentCandidates = [];
let selectedVerdict = null;
let selectedCandidate = null;   // {ll_uuid, candidate_rank}
// Split-parcel plants (2026-10-05): other candidate parcels the reviewer marks
// "also part of this plant". Sent with reported_correct / candidate_correct.
let siteExtras = new Set();
let capturedTruth = null;       // {lat, lng}
let confirmationType = null;    // auto-determined, see setVerdict()

document.addEventListener("DOMContentLoaded", async () => {
    map = ReviewMap.init();
    loadReviewerName();
    await loadRounds();       // sets currentRound
    refreshStatus();
    refreshNavList();
    loadNextPlant();          // now safe, currentRound is set

    document.getElementById("submit-verdict-btn").addEventListener("click", submitVerdict);
    document.getElementById("reviewer-name").addEventListener("change", saveReviewerName);
});

// Browser errors go to the server's data/outgoing/review_debug.log, so a
// failure can be read from git without copy-paste (2026-10-13).
function reportClientError(kind, detail) {
    try {
        fetch("/api/plants/debug/client_error", {
            method: "POST", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ kind, detail, plant: currentPlant ? currentPlant.cwns_id : null }),
        });
    } catch (e) { /* never let reporting break the app */ }
}
window.addEventListener("error", (e) =>
    reportClientError("error", `${e.message} at ${e.filename}:${e.lineno}:${e.colno}`));
window.addEventListener("unhandledrejection", (e) =>
    reportClientError("promise", String(e.reason && (e.reason.stack || e.reason.message) || e.reason)));

function formatScores(c) {
    const b = c.stage2b_score;
    const a = c.stage2a_score;
    if (b != null) {
        return `${b.toFixed(3)}${a != null ? ` (2a: ${a.toFixed(3)})` : ""}`;
    }
    return a != null ? `${a.toFixed(3)} (2a only)` : "n/a";
}

function loadReviewerName() {
    const saved = localStorage.getItem("reviewer_name");
    if (saved) document.getElementById("reviewer-name").value = saved;
}
function saveReviewerName() {
    localStorage.setItem("reviewer_name", document.getElementById("reviewer-name").value);
}
function getReviewerName() {
    return document.getElementById("reviewer-name").value.trim();
}

async function refreshStatus() {
    const res = await fetch("/api/plants/status");
    const status = await res.json();
    const pct = status.total ? Math.round((status.reviewed / status.total) * 100) : 0;
    document.getElementById("progress-text").textContent =
        `${status.reviewed} / ${status.total} reviewed (${status.remaining} remaining)`;
    document.getElementById("progress-bar-fill").style.width = `${pct}%`;
}

async function loadNextPlant() {
    resetVerdictState();
    const res = await fetch(`/api/plants/next?review_round=${currentRound}`);
    const data = await res.json();

    if (data.done) {
        document.getElementById("plant-cwns-id").textContent = "Queue complete";
        document.getElementById("task-panel").innerHTML =
            "<p>No unreviewed plants remain in this round's queue.</p>";
        document.getElementById("verdict-panel").classList.add("hidden");
        ReviewMap.clearAll();
        document.getElementById("nearby-plants").innerHTML = "";
        resetDock();
        return;
    }

    currentPlant = data.plant;
    currentCandidates = data.candidates;
    renderPlant(data.plant, data.candidates, data.reported_geometry, data.reported_context, data.nearby);
    highlightCurrentInNav(data.plant.cwns_id);
}

async function loadPlantById(cwnsId) {
    resetVerdictState();
    const res = await fetch(`/api/plants/${cwnsId}`);
    if (!res.ok) return;
    const data = await res.json();
    currentPlant = data.plant;
    currentCandidates = data.candidates;
    renderPlant(data.plant, data.candidates, data.reported_geometry, data.reported_context, data.nearby);
    highlightCurrentInNav(data.plant.cwns_id);
}

let currentRound = null;

async function loadRounds() {
    const res = await fetch("/api/plants/rounds");
    const data = await res.json();
    const select = document.getElementById("round-select");
    select.innerHTML = "";
    data.rounds.forEach(r => {
        const opt = document.createElement("option");
        opt.value = r;
        opt.textContent = `Round ${r}`;
        select.appendChild(opt);
    });
    currentRound = data.latest;
    select.value = currentRound;
    select.addEventListener("change", () => {
        currentRound = parseInt(select.value, 10);
        refreshNavList();
        refreshStatus();
        loadNextPlant();   // jump to next unreviewed plant in the newly selected round
    });
}

async function refreshNavList() {
    const res = await fetch(`/api/plants/list?review_round=${currentRound}`);
    const plants = await res.json();

    document.getElementById("nav-count").textContent =
        `(${plants.filter(p => p.reviewed).length} / ${plants.length})`;

    // Holdout apart; every other slice in ONE list ordered by id, so the list
    // does not reveal which plants are audit moves (see isBlind). Unknown
    // slices are no longer dropped (the audit slice was invisible here).
    const groups = { holdout: [], queue: [] };
    plants.forEach(p => (p.queue_slice === "holdout" ? groups.holdout : groups.queue).push(p));
    groups.queue.sort((a, b) => String(a.cwns_id).localeCompare(String(b.cwns_id)));

    const container = document.getElementById("plant-nav-list");
    container.innerHTML = "";
    for (const [slice, items] of Object.entries(groups)) {
        if (items.length === 0) continue;
        const label = document.createElement("div");
        label.className = "nav-group-label";
        label.textContent = `${slice} (${items.length})`;
        container.appendChild(label);

        items.forEach(p => {
            const row = document.createElement("div");
            row.className = "nav-item";
            row.dataset.cwnsId = p.cwns_id;
            const label = p.facility_name ? `${p.facility_name}` : p.cwns_id;
            row.title = p.facility_name ? `${p.facility_name} (${p.cwns_id})` : p.cwns_id;
            row.innerHTML = `
                <span class="nav-slice-dot ${p.queue_slice === "holdout" ? "holdout" : "queue"}"></span>
                <span class="nav-item-label">${label}</span>
                ${p.reviewed ? '<span class="nav-reviewed-badge">&#10003;</span>' : ''}
            `;
            row.addEventListener("click", () => loadPlantById(p.cwns_id));
            container.appendChild(row);
        });
    }
    if (currentPlant) highlightCurrentInNav(currentPlant.cwns_id);
}

function highlightCurrentInNav(cwnsId) {
    document.querySelectorAll(".nav-item").forEach(el => {
        el.classList.toggle("current", el.dataset.cwnsId === cwnsId);
    });
}

function renderPlant(plant, candidates, reportedGeometry, reportedContext, nearby = []) {
    document.getElementById("plant-cwns-id").textContent =
        plant.facility_name ? `${plant.facility_name} (CWNS ${plant.cwns_id})` : `CWNS ${plant.cwns_id}`;
    document.getElementById("plant-meta").innerHTML = `
        <div>State: ${plant.state_code}</div>
        <div>Stage 1 confidence (reported correct): ${
            plant.stage1_prob_correct !== null ? plant.stage1_prob_correct.toFixed(3) : "n/a (no parcel)"}</div>
        <div>Trigger: ${plant.trigger_reason}</div>
        ${isBlind(plant) ? "" : `<div>Queue slice: ${plant.queue_slice}</div>`}
        ${plant.owner_type ? `<div>Owner type: ${plant.owner_type}</div>` : ""}
    `;
    if (plant.reviewed) {
        document.getElementById("plant-meta").innerHTML +=
            `<div class="already-reviewed-note">Already reviewed by ${plant.reviewer} -- verdict: ${plant.plant_verdict}</div>`;
    }

    document.getElementById("holdout-badge").classList.toggle("hidden", !plant.is_holdout);
    renderDock(plant);

    ReviewMap.clearAll();
    if (plant.latitude && plant.longitude) {
        ReviewMap.addReportedPoint(plant.latitude, plant.longitude, reportedGeometry,
            buildReportedPopup(reportedContext));
    }

    const taskPanel = document.getElementById("task-panel");
    if (plant.review_task === "candidate_pick") {
        renderCandidatePickTask(candidates, taskPanel, isBlind(plant));
    } else {
        renderConfirmReportedTask(taskPanel);
    }

    ReviewMap.setNearby(nearby);
    renderNearbyList(nearby);
    ReviewMap.fitToAllLayers();
    renderVerdictButtons(plant.review_task, candidates.length > 0);
    reportClientError("rendered", `rows=${document.querySelectorAll(".candidate-row").length} ` +
        `outlines=${candidates.filter(c => c.geometry).length}/${candidates.length} ` +
        `reported_outline=${reportedGeometry ? "yes" : "no"}`);
}

// Other treatment plants within 5 km (backend/nearby.py): name, distance and
// population, nearest first. Click one to pan the map to it. Identity only,
// nothing from the models.
function renderNearbyList(nearby) {
    const el = document.getElementById("nearby-plants");
    if (!nearby || nearby.length === 0) {
        el.innerHTML = `<div class="nearby-none">No other treatment plants within 5 km.</div>`;
        return;
    }
    const esc = ReviewMap.esc;
    el.innerHTML = `<div class="nearby-head">Other treatment plants within 5 km: ${nearby.length}</div>` +
        nearby.map(p => {
            const pop = p.pop_served != null ? Math.round(p.pop_served).toLocaleString() : "?";
            return `<div class="nearby-item" data-cwns-id="${esc(p.CWNS_ID)}" title="CWNS ${esc(p.CWNS_ID)}">` +
                   `<span class="nearby-dot"></span>${esc(p.name) || "CWNS " + esc(p.CWNS_ID)}` +
                   ` <span class="nearby-meta">${(p.distance_m / 1000).toFixed(1)} km &middot; pop ${pop}</span></div>`;
        }).join("");
    el.querySelectorAll(".nearby-item").forEach(item =>
        item.addEventListener("click", () => ReviewMap.showNearby(item.dataset.cwnsId)));
}

function renderDock(plant) {
    const identity = [plant.facility_name, plant.address, plant.city, plant.county_name, plant.zip_code]
        .filter(Boolean).join(", ");
    document.getElementById("dock-identity").textContent = identity || "Not available";

    document.getElementById("dock-population").textContent =
        plant.pop_served != null ? `${Math.round(plant.pop_served).toLocaleString()} residents served` : "Not available";

    const discharge = [];
    if (plant.surface_water_discharge) discharge.push("surface water discharge");
    if (plant.requires_npdes) discharge.push("requires NPDES");
    if (plant.any_reuse) discharge.push("reuse");
    document.getElementById("dock-discharge").textContent = discharge.length ? discharge.join(", ") : "None flagged";

    const geo = [plant.subdivision, plant.place, plant.county].filter(Boolean).join(" / ");
    document.getElementById("dock-geography").textContent =
        (geo || "Not available") + (plant.is_rural ? " (rural)" : "");
}

function resetDock() {
    ["dock-identity", "dock-population", "dock-discharge", "dock-geography"].forEach(id => {
        document.getElementById(id).textContent = "--";
    });
}

// AUDIT BLINDING (2026-10-13). The audit slice measures how often the model's
// moves are right. Showing its pick on top with a 0.95+ score anchors the
// verdict and inflates exactly that number, so for audit plants the
// candidates are shown in a fixed shuffled order, lettered A-E, with no
// scores, no ranks and no slice label. The real candidate_rank is still what
// is submitted. Detection results and parcel facts stay visible -- they are
// evidence, not the model's opinion.
function isBlind(plant) {
    return plant && plant.queue_slice === "audit";
}

function blindOrder(candidates) {
    const h = (s) => { let x = 2166136261; for (const ch of s) { x ^= ch.charCodeAt(0); x = Math.imul(x, 16777619); } return x >>> 0; };
    return [...candidates].sort((a, b) => h(a.ll_uuid) - h(b.ll_uuid));
}

function renderCandidatePickTask(candidates, panel, blind = false) {
    panel.innerHTML = "<h3>Candidates</h3><div id='candidate-list'></div>";
    const list = document.getElementById("candidate-list");
    if (blind) {
        candidates = blindOrder(candidates);
        list.insertAdjacentHTML("beforebegin",
            "<div class='blind-note'>Candidates are in random order, without scores.</div>");
    }

    candidates.forEach((c, i) => {
        const shown = blind ? String.fromCharCode(65 + i) : c.candidate_rank;
        const slot = blind ? i + 1 : c.candidate_rank;
        const popup = buildCandidatePopup(c, blind ? shown : null);
        ReviewMap.addCandidate(c.candidate_rank, c.ll_uuid, c.geometry, popup, shown, slot);

        const row = document.createElement("div");
        row.className = "candidate-row";
        row.innerHTML = `
            <span class="rank-swatch rank-${slot}">${shown}</span>
            ${blind ? "" : `<span>score ${formatScores(c)}</span>`}
            ${!blind && c.rerank_fallback ? '<span class="fallback-badge" title="No candidate in this pool fired OD -- ordered by Stage 2a instead">2a fallback</span>' : ''}
            <span>${c.distance_m !== null ? Math.round(c.distance_m) + "m" : ""}</span>
            <button data-uuid="${c.ll_uuid}" data-rank="${c.candidate_rank}" data-label="${shown}" class="pick-candidate-btn">
                This is correct
            </button>
            <label class="site-chk-label" title="This parcel is ALSO part of the plant (plant spans several parcels). Tick it in addition to choosing the main parcel or 'Reported location is correct'.">
                <input type="checkbox" class="site-chk" data-uuid="${c.ll_uuid}"> also part
            </label>
        `;
        list.appendChild(row);

        const detail = document.createElement("div");
        detail.className = "candidate-detail";
        detail.innerHTML = buildCandidateDetailLine(c);
        list.appendChild(detail);
    });

    list.querySelectorAll(".pick-candidate-btn").forEach(btn => {
        btn.addEventListener("click", () => {
            selectedCandidate = { ll_uuid: btn.dataset.uuid, candidate_rank: parseInt(btn.dataset.rank),
                                  label: btn.dataset.label };
            // The main parcel cannot also be an "extra" one.
            siteExtras.delete(btn.dataset.uuid);
            const own = list.querySelector(`.site-chk[data-uuid="${btn.dataset.uuid}"]`);
            if (own) own.checked = false;
            setVerdict("candidate_correct");
        });
    });

    list.querySelectorAll(".site-chk").forEach(chk => {
        chk.addEventListener("change", () => {
            if (selectedCandidate && chk.dataset.uuid === selectedCandidate.ll_uuid) {
                chk.checked = false;   // already the main parcel
                return;
            }
            if (chk.checked) siteExtras.add(chk.dataset.uuid);
            else siteExtras.delete(chk.dataset.uuid);
            updateVerdictStatus();
        });
    });
}

function buildCandidatePopup(c, blindLabel = null) {
    const lines = blindLabel != null
        ? [`<b>Candidate ${blindLabel}</b>`]
        : [`<b>Rank ${c.candidate_rank}</b>`, `Score: ${formatScores(c)}`];
    if (blindLabel == null && c.rerank_fallback) lines.push(`<i>No OD detections in this pool -- ranked by Stage 2a</i>`);
    if (c.distance_m != null) lines.push(`Distance: ${Math.round(c.distance_m)}m`);
    if (c.owner) lines.push(`Owner: ${c.owner}`);
    if (c.lbcs_activity_desc) lines.push(`Activity: ${c.lbcs_activity_desc}`);
    if (c.lbcs_ownership_desc) lines.push(`Ownership: ${c.lbcs_ownership_desc}`);
    if (c.ll_gisacre != null) lines.push(`Size: ${c.ll_gisacre.toFixed(2)} acres`);
    if (c.zoning_type) lines.push(`Zoning: ${c.zoning_type}`);
    lines.push(buildDetectionLine(c));
    return lines.join("<br>");
}


// Detection summary for one candidate parcel, from 01e via the review queue.
//
// od_ran === 0 and od_ran == null mean different things and are shown
// differently on purpose. "Detector found nothing here" is evidence a
// reviewer can weigh; "the detector never looked here" is not, and showing
// the second as if it were the first would quietly argue against a parcel
// that was simply never examined.
function buildDetectionLine(c) {
    if (c.od_ran == null) return '<span class="od od-unknown">detector: not run</span>';
    if (!c.od_ran)         return '<span class="od od-unknown">detector: no result</span>';
    if (!c.od_has_detection || !c.od_n_objects) {
        return '<span class="od od-none">detector: nothing found</span>';
    }
    const n = c.od_n_objects;
    const conf = (c.od_max_confidence != null)
        ? ` &middot; max ${(c.od_max_confidence * 100).toFixed(0)}%` : "";
    const cls = c.od_dominant_class ? ` &middot; ${c.od_dominant_class}` : "";
    return `<span class="od od-hit">detector: ${n} object${n === 1 ? "" : "s"}${conf}${cls}</span>`;
}

function buildCandidateDetailLine(c) {
    const bits = [];
    if (c.owner) bits.push(c.owner);
    if (c.lbcs_activity_desc) bits.push(c.lbcs_activity_desc);
    if (c.ll_gisacre != null) bits.push(`${c.ll_gisacre.toFixed(1)} ac`);
    const attrs = bits.length ? bits.join(" &middot; ") : "<i>No parcel attribute data</i>";
    return `${attrs}<br>${buildDetectionLine(c)}`;
}

function buildReportedPopup(ctx) {
    if (!ctx) return "Reported location";
    const lines = ["<b>Reported location</b>"];
    if (ctx.owner) lines.push(`Owner: ${ctx.owner}`);
    if (ctx.lbcs_activity_desc) lines.push(`Activity: ${ctx.lbcs_activity_desc}`);
    if (ctx.lbcs_ownership_desc) lines.push(`Ownership: ${ctx.lbcs_ownership_desc}`);
    if (ctx.ll_gisacre != null) lines.push(`Size: ${ctx.ll_gisacre.toFixed(2)} acres`);
    if (ctx.zoning_type) lines.push(`Zoning: ${ctx.zoning_type}`);
    if (lines.length === 1) lines.push("<i>No parcel attribute data (no parcel found here)</i>");
    return lines.join("<br>");
}

function renderConfirmReportedTask(panel) {
    panel.innerHTML = `
        <h3>No candidates generated</h3>
        <p>Stage 1 ${currentPlant.trigger_reason === "none" ? "passed this plant as correct" : "flagged this plant, but no candidate parcel survived filtering"}.
        Confirm whether the reported location (white marker/outline) is actually correct.</p>
    `;
}

function renderVerdictButtons(reviewTask, hasCandidates) {
    const container = document.getElementById("verdict-buttons");
    container.innerHTML = "";

    const btn = (label, verdict) => {
        const b = document.createElement("button");
        b.textContent = label;
        b.className = "verdict-btn";
        b.dataset.verdict = verdict;
        b.addEventListener("click", () => setVerdict(verdict));
        return b;
    };

    container.appendChild(btn("Reported location is correct", "reported_correct"));
    container.appendChild(btn("Truth is not shown here (click map)", "truth_outside_candidates"));
    container.appendChild(btn("Needs more info / skip", "needs_info"));

    document.getElementById("verdict-panel").classList.remove("hidden");
    updateVerdictStatus();
}

function updateVerdictStatus() {
    const statusEl = document.getElementById("verdict-status");
    if (!statusEl) return;

    document.querySelectorAll(".verdict-btn").forEach(b => b.classList.remove("selected"));
    document.querySelectorAll(".pick-candidate-btn").forEach(b => b.classList.remove("selected"));

    if (!selectedVerdict) {
        statusEl.textContent = "No verdict selected yet.";
        statusEl.className = "";
        return;
    }

    if (selectedVerdict === "candidate_correct" && selectedCandidate) {
        statusEl.textContent = isBlind(currentPlant)
            ? `Selected: Candidate ${selectedCandidate.label} is correct. Submit when ready.`
            : `Selected: Candidate rank ${selectedCandidate.candidate_rank} is correct. Choose a confirmation type below, then Submit.`;
        const pickBtn = document.querySelector(`.pick-candidate-btn[data-rank="${selectedCandidate.candidate_rank}"]`);
        if (pickBtn) pickBtn.classList.add("selected");
    } else {
        const labels = {
            reported_correct: "Selected: Reported location is correct.",
            truth_outside_candidates: "Selected: Truth is not shown here -- click the map to mark it.",
            needs_info: "Selected: Needs more info / skip.",
        };
        statusEl.textContent = labels[selectedVerdict] || "";
        const activeBtn = document.querySelector(`.verdict-btn[data-verdict="${selectedVerdict}"]`);
        if (activeBtn) activeBtn.classList.add("selected");
    }
    const takesExtras = selectedVerdict === "candidate_correct" || selectedVerdict === "reported_correct";
    if (siteExtras.size && takesExtras) {
        statusEl.textContent += ` Plus ${siteExtras.size} more parcel(s) marked as part of the plant.`;
    } else if (siteExtras.size) {
        statusEl.textContent += " (The 'also part' ticks are ignored for this verdict.)";
    }
    statusEl.className = "verdict-status-active";
}

function setVerdict(verdict) {
    selectedVerdict = verdict;
    capturedTruth = null;
    confirmationType = null;
    ReviewMap.setCaptureMode(false);
    document.getElementById("confirmation-type-display").classList.add("hidden");
    document.getElementById("truth-capture-panel").classList.add("hidden");

    // confirmation_type is DETERMINED, not chosen -- Phase 4's definition is
    // specifically about the model's TOP-RANKED pick, not "any shown
    // candidate". Asking reviewers to self-classify this proved confusing
    // in practice (2026-08-26): picking a non-top candidate left neither
    // radio option feeling correct, since "confirmed_proposal" only applies
    // to rank 1. This removes that judgment call entirely.
    if (verdict === "candidate_correct" && selectedCandidate) {
        confirmationType = selectedCandidate.candidate_rank === 1
            ? "confirmed_proposal" : "independent";
        const display = document.getElementById("confirmation-type-display");
        display.textContent = confirmationType === "confirmed_proposal"
            ? "Confirmation type: confirmed the model's top pick (rank 1)."
            : `Confirmation type: independent -- rank ${selectedCandidate.candidate_rank} was not the model's top pick.`;
        // Recorded either way; not shown on blinded audit plants (it names the rank).
        if (!isBlind(currentPlant)) display.classList.remove("hidden");
    } else if (verdict === "reported_correct") {
        // The reported point isn't a Stage 2 candidate at all -- there is no
        // model "proposal" being confirmed here, only Stage 1 flagging
        // uncertainty. Always independent verification, not agreement with
        // a specific proposed answer.
        confirmationType = "independent";
        const display = document.getElementById("confirmation-type-display");
        display.textContent = "Confirmation type: independent (direct verification, not a candidate proposal).";
        display.classList.remove("hidden");
    } else if (verdict === "truth_outside_candidates") {
        document.getElementById("truth-capture-panel").classList.remove("hidden");
        document.getElementById("truth-coords").textContent = "No point selected yet.";
        ReviewMap.setCaptureMode(true, (lat, lng) => {
            capturedTruth = { lat, lng };
            document.getElementById("truth-coords").textContent =
                `Selected: ${lat.toFixed(6)}, ${lng.toFixed(6)}`;
            updateSubmitEnabled();
        });
    }
    updateVerdictStatus();
    updateSubmitEnabled();
}

function updateSubmitEnabled() {
    const btn = document.getElementById("submit-verdict-btn");
    if (!selectedVerdict) { btn.disabled = true; return; }
    if (!getReviewerName()) { btn.disabled = true; return; }

    if (selectedVerdict === "candidate_correct" && !selectedCandidate) { btn.disabled = true; return; }
    if (selectedVerdict === "truth_outside_candidates" && !capturedTruth) { btn.disabled = true; return; }

    const needsConfirmation = selectedVerdict === "reported_correct" || selectedVerdict === "candidate_correct";
    if (needsConfirmation && !confirmationType) { btn.disabled = true; return; }

    btn.disabled = false;
}

document.addEventListener("input", (e) => {
    if (e.target.id === "reviewer-name") updateSubmitEnabled();
});

async function submitVerdict() {
    if (currentPlant && currentPlant.reviewed) {
        document.getElementById("submit-status").textContent =
            "This plant was already reviewed -- use the nav list to pick an unreviewed plant.";
        return;
    }

    const payload = {
        cwns_id: currentPlant.cwns_id,
        plant_verdict: selectedVerdict,
        reviewer: getReviewerName(),
        selected_ll_uuid: selectedCandidate ? selectedCandidate.ll_uuid : null,
        candidate_rank: selectedCandidate ? selectedCandidate.candidate_rank : null,
        site_ll_uuids: (selectedVerdict === "candidate_correct" || selectedVerdict === "reported_correct")
            && siteExtras.size ? [...siteExtras] : null,
        truth_latitude: capturedTruth ? capturedTruth.lat : null,
        truth_longitude: capturedTruth ? capturedTruth.lng : null,
        confirmation_type: confirmationType,
        reviewer_notes: document.getElementById("reviewer-notes").value || null,
    };

    const statusEl = document.getElementById("submit-status");
    statusEl.textContent = "Submitting...";

    const res = await fetch("/api/verdict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
    });

    if (!res.ok) {
        const err = await res.json();
        statusEl.textContent = `Error: ${err.detail || res.statusText}`;
        return;
    }

    statusEl.textContent = "";
    await refreshStatus();
    await refreshNavList();
    await loadNextPlant();
}

function resetVerdictState() {
    selectedVerdict = null;
    selectedCandidate = null;
    siteExtras = new Set();
    capturedTruth = null;
    confirmationType = null;
    ReviewMap.setCaptureMode(false);
    document.getElementById("reviewer-notes").value = "";
    document.getElementById("submit-status").textContent = "";
    document.getElementById("confirmation-type-display").classList.add("hidden");
    document.getElementById("truth-capture-panel").classList.add("hidden");
    document.getElementById("submit-verdict-btn").disabled = true;
    const statusEl = document.getElementById("verdict-status");
    if (statusEl) { statusEl.textContent = "No verdict selected yet."; statusEl.className = ""; }
}
