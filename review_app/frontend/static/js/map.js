/*
map.js
======
Leaflet map: Esri World Imagery basemap, reported-location marker + parcel
polygon, candidate markers + polygons (color-coded by rank), and click-to-
capture for the truth_outside_candidates verdict path.
*/

const ReviewMap = (() => {
    let map = null;
    let reportedLayer = null;
    let candidateLayers = [];       // [{layerGroup, ll_uuid, rank}]
    let truthMarker = null;
    let captureMode = false;
    let onTruthCaptured = null;     // callback(lat, lng)
    // Other CWNS treatment plants near this one (backend/nearby.py). One
    // group for the whole session so the layer switch remembers on/off.
    let nearbyLayer = null;
    let nearbyById = {};

    const CANDIDATE_COLORS = ["#e74c3c", "#e67e22", "#f1c40f", "#2ecc71", "#3498db"];
    // rank 1 = red (most confident guess -- draw attention first), fading
    // through the palette to rank 5 = blue. Arbitrary but consistent.

    function init() {
        map = L.map("map").setView([39.5, -82.0], 7); // rough Ohio-ish default

        L.tileLayer(
            "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
            {
                attribution: "Tiles &copy; Esri",
                maxZoom: 20,
            }
        ).addTo(map);

        nearbyLayer = L.layerGroup().addTo(map);
        L.control.layers(null, { "Other treatment plants (5 km)": nearbyLayer },
                         { collapsed: false, position: "topright" }).addTo(map);

        map.on("click", (e) => {
            if (!captureMode) return;
            setTruthMarker(e.latlng.lat, e.latlng.lng);
            if (onTruthCaptured) onTruthCaptured(e.latlng.lat, e.latlng.lng);
        });

        return map;
    }

    function clearAll() {
        if (reportedLayer) { map.removeLayer(reportedLayer); reportedLayer = null; }
        candidateLayers.forEach(c => map.removeLayer(c.layerGroup));
        candidateLayers = [];
        clearTruthMarker();
        if (nearbyLayer) nearbyLayer.clearLayers();
        nearbyById = {};
    }

    function esc(v) {
        return String(v ?? "").replace(/[&<>"']/g, ch =>
            ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[ch]);
    }

    // Identity and location only -- nothing from the models, so audit plants
    // stay blind. Not included in fitToAllLayers: the map still frames the
    // plant and its candidates.
    function nearbyPopup(p) {
        const pop = p.pop_served != null ? Math.round(p.pop_served).toLocaleString() : "unknown";
        return `<b>${esc(p.name) || "(no name)"}</b><br>CWNS ${esc(p.CWNS_ID)}` +
               `${p.city ? ` &middot; ${esc(p.city)}` : ""}<br>Population served: ${pop}` +
               `<br>${(p.distance_m / 1000).toFixed(1)} km from this plant's reported point` +
               `<br><i>Location: ${esc(p.location)}</i>`;
    }

    function setNearby(plants) {
        nearbyLayer.clearLayers();
        nearbyById = {};
        (plants || []).forEach(p => {
            const m = L.circleMarker([p.lat, p.lon], {
                radius: 8, color: "#ffffff", weight: 2, fillColor: "#8e44ad", fillOpacity: 0.9,
            }).bindPopup(nearbyPopup(p)).bindTooltip(esc(p.name) || `CWNS ${esc(p.CWNS_ID)}`);
            nearbyLayer.addLayer(m);
            nearbyById[p.CWNS_ID] = m;
        });
    }

    function showNearby(cwnsId) {
        const m = nearbyById[cwnsId];
        if (!m) return;
        if (!map.hasLayer(nearbyLayer)) nearbyLayer.addTo(map);
        map.setView(m.getLatLng(), Math.max(map.getZoom(), 15));
        m.openPopup();
    }

    function geojsonToLatLngBounds(geometry) {
        try {
            const layer = L.geoJSON(geometry);
            return layer.getBounds();
        } catch (e) {
            return null;
        }
    }

    function addReportedPoint(lat, lng, geometry, contextHtml) {
        const group = L.layerGroup();
        const marker = L.marker([lat, lng], {
            icon: L.divIcon({ className: "reported-marker", html: "&#9733;", iconSize: [24, 24] })
        }).bindPopup(contextHtml || "Reported location");
        group.addLayer(marker);

        if (geometry) {
            const poly = L.geoJSON(geometry, {
                style: { color: "#ffffff", weight: 2, fillOpacity: 0.1, dashArray: "4 4" }
            }).bindPopup(contextHtml || "Reported parcel");
            group.addLayer(poly);
        }

        group.addTo(map);
        reportedLayer = group;
        return group;
    }

    // shownLabel / slot: what to show and which colour to use. Default to the
    // rank; blinded audit plants pass a shuffled letter and position instead.
    // (Not called `label`: the marker below is a `const label`, and the name
    // clash threw "Cannot access 'label' before initialization" -- 2026-10-13.)
    function addCandidate(rank, ll_uuid, geometry, popupHtml, shownLabel = null, slot = null) {
        const pos = slot != null ? slot : rank;
        const color = CANDIDATE_COLORS[Math.min(pos - 1, CANDIDATE_COLORS.length - 1)];
        const group = L.layerGroup();

        if (geometry) {
            const poly = L.geoJSON(geometry, {
                style: { color, weight: 3, fillOpacity: 0.25 }
            }).bindPopup(popupHtml);
            group.addLayer(poly);

            const bounds = geojsonToLatLngBounds(geometry);
            if (bounds && bounds.isValid()) {
                const center = bounds.getCenter();
                const label = L.marker(center, {
                    icon: L.divIcon({
                        className: "candidate-rank-label",
                        html: `<div style="background:${color}">${shownLabel != null ? shownLabel : rank}</div>`,
                        iconSize: [22, 22],
                    })
                }).bindPopup(popupHtml);
                group.addLayer(label);
            }
        }

        group.addTo(map);
        candidateLayers.push({ layerGroup: group, ll_uuid, rank });
        return group;
    }

    // Fits polygons AND point markers. It used to fit polygons only, so a plant
    // whose parcel geometry did not come back from the local Regrid lookup had
    // nothing to fit and the map silently stayed on the previous plant
    // (2026-10-13). Markers have getLatLng, not getBounds.
    function fitToAllLayers() {
        const allBounds = [];
        const add = (l) => {
            if (l.getBounds) allBounds.push(l.getBounds());
            else if (l.getLatLng) allBounds.push(L.latLngBounds([l.getLatLng(), l.getLatLng()]));
            else if (l.eachLayer) l.eachLayer(add);
        };
        if (reportedLayer) reportedLayer.eachLayer(add);
        candidateLayers.forEach(c => c.layerGroup.eachLayer(add));
        if (allBounds.length === 0) return;
        let combined = allBounds[0];
        allBounds.slice(1).forEach(b => { combined = combined.extend(b); });
        map.fitBounds(combined, { padding: [40, 40], maxZoom: 17 });
    }

    function setCaptureMode(enabled, callback) {
        captureMode = enabled;
        onTruthCaptured = callback || null;
        document.getElementById("map").style.cursor = enabled ? "crosshair" : "";
    }

    function setTruthMarker(lat, lng) {
        clearTruthMarker();
        truthMarker = L.marker([lat, lng], {
            icon: L.divIcon({ className: "truth-marker", html: "&#10060;", iconSize: [24, 24] })
        }).addTo(map).bindPopup("Marked true location").openPopup();
    }

    function clearTruthMarker() {
        if (truthMarker) { map.removeLayer(truthMarker); truthMarker = null; }
    }

    return {
        init, clearAll, addReportedPoint, addCandidate, fitToAllLayers,
        setCaptureMode, clearTruthMarker, setNearby, showNearby, esc,
    };
})();
