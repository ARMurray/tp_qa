"""
agol_metadata.py
================
Metadata for the ArcGIS Online (EPA GeoPlatform) copies publish_agol.py writes, following the Guidance for
EPA GeoPlatform Metadata, v1.0 (last updated 2026-09-29; SEGS repo, "DRAFT Metadata Guidance for GeoPlatform
20260723.docx"):

  item (required)   title (Geographic Area + Subject, Year if static, Source), summary (1-3 sentences),
                    description (what, how made, how to use, refresh date / schedule, review schedule / date,
                    point of contact), terms of use, at least one category, at least 3 tags, acknowledgement
                    beginning "U.S. Environmental Protection Agency"
  fields            display name (alias), description and value type for every field
  metadata record   (Edit metadata) metadata contact U.S. EPA with an email, a topic category matching the
                    GeoPlatform category, and the item elements above

Decided by the owner (2026-12-01): internal (organizational) use, no SEGS tag, contact Andrew Murray.
Thumbnails are left to ArcGIS Online's "Create thumbnail from map", which the guidance recommends.
"""
from datetime import datetime
from html import escape
from xml.sax.saxutils import escape as xml_escape

CONTACT_NAME = "Andrew Murray"
CONTACT_EMAIL = "Murray.andrewr@epa.gov"
ACCESS = "internal (organizational)"
LICENSE_HTML = (
    f"This content item is licensed under the US EPA Data Licensing Agreement for <b>{ACCESS}</b> use.<br>"
    "<a href='https://edg.epa.gov/EPA_Data_License.html' target='_blank'>License Summary</a> | "
    "<a href='https://www.usa.gov/government-works' target='_blank'>Terms of Use</a><br><br>"
    "Locations were chosen with the help of licensed parcel data (Regrid). Parcel boundaries and parcel "
    "attributes are not included in this item.")
SOURCES = {
    "cwns": "U.S. EPA Office of Water, 2022 Clean Watersheds Needs Survey (CWNS)",
    "icis": "U.S. EPA Office of Enforcement and Compliance Assurance, ICIS-NPDES",
    "parcels": "Regrid parcels (licensed)",
    "naip": "USDA National Agriculture Imagery Program (NAIP) aerial imagery",
}
# ISO 19115 topic categories, ArcGIS metadata codes
TOPIC_UTILITIES = "019"   # utilitiesCommunication: energy, water and waste systems


def credits(*keys: str) -> str:
    return ("U.S. Environmental Protection Agency. Data sources: " + "; ".join(SOURCES[k] for k in keys) + ".")


# ---------------------------------------------------------------------------
# Field metadata: name -> (display name, value type, description)
# Value types are ArcGIS Online's field value types.
# ---------------------------------------------------------------------------
SRC_NOTE = ("Sources: cwns_point = the CWNS coordinates; cwns_addr = our geocode of the CWNS address; "
            "icis_fac_frs = the ICIS-NPDES facility coordinate (FRS); icis_fac_addr = our geocode of the ICIS "
            "address; icis_feat_INF / icis_feat_INO = ICIS influent-structure / internal-outfall points")

MASTER_FIELDS = {
    "CWNS_ID": ("CWNS ID", "uniqueIdentifier", "Clean Watersheds Needs Survey facility ID"),
    "INFRASTRUCTURE_TYPE": ("Infrastructure Type", "typeOrCategory", "CWNS infrastructure type, e.g. Wastewater, Stormwater"),
    "FACILITY_NAME": ("Facility Name", "nameOrTitle", "CWNS facility name"),
    "OWNER_TYPE": ("Owner Type", "typeOrCategory", "CWNS owner type: Public, Private or Federal"),
    "FACILITY_TYPE": ("Facility Type", "typeOrCategory", "CWNS facility type, e.g. Treatment Plant, Collection: Separate Sewers"),
    "LOCATION_TYPE": ("Location Type", "typeOrCategory", "What the CWNS coordinates represent: Point, City, County, Watershed or State"),
    "LATITUDE": ("CWNS Latitude", "coordinate", "Latitude reported in CWNS (NAD83)"),
    "LONGITUDE": ("CWNS Longitude", "coordinate", "Longitude reported in CWNS (NAD83)"),
    "ADDRESS": ("Address", "locationOrPlaceName", "CWNS street address"),
    "ADDRESS_2": ("Address Line 2", "locationOrPlaceName", "CWNS street address, second line"),
    "CITY": ("City", "locationOrPlaceName", "CWNS city"),
    "STATE_CODE": ("State", "locationOrPlaceName", "Two-letter state code"),
    "ZIP_CODE": ("ZIP Code", "locationOrPlaceName", "CWNS ZIP code"),
    "COUNTY_FIPS": ("County FIPS", "uniqueIdentifier", "County FIPS code"),
    "COUNTY_NAME": ("County", "locationOrPlaceName", "County name"),
    "Original_Correct": ("CWNS Location Correct", "binary", "Reviewer verdict on the CWNS coordinates: Yes = correct, No = wrong. Blank = not reviewed"),
    "Original_X": ("Original Longitude", "coordinate", "CWNS longitude as first received (NAD83)"),
    "Original_Y": ("Original Latitude", "coordinate", "CWNS latitude as first received (NAD83)"),
    "Original_Source": ("Original Source", "description", "Where the original coordinates came from (2022 CWNS)"),
    "Corrected_X": ("Corrected Longitude", "coordinate", "Verified corrected longitude, where the CWNS location was wrong (NAD83)"),
    "Corrected_Y": ("Corrected Latitude", "coordinate", "Verified corrected latitude, where the CWNS location was wrong (NAD83)"),
    "How_Corrected": ("How Corrected", "typeOrCategory", "How the corrected location was found: Model (a reviewer picked a model-suggested parcel), Manual_Review (a reviewer placed the point), Viewer (corrected in the location viewer); Parcel and Early Review are from early review rounds"),
    "Corrected": ("Corrected", "binary", "Yes = a verified corrected location replaces the CWNS coordinates; No = verified, CWNS coordinates kept"),
    "ReGrid_UUID": ("Parcel ID", "uniqueIdentifier", "Regrid parcel ID (ll_uuid) of the plant's parcel"),
    "Has_OSM": ("OSM Wastewater Tag", "binary", "1 = the plant's parcel carries an OpenStreetMap wastewater-plant tag"),
    "Duplicate_Parcel_Flag": ("Shared Parcel Flag", "binary", "1 = parcel flagged as shared with another facility. Legacy flag, known to be unreliable"),
    "Original_Correct_prior": ("Earlier CWNS Verdict", "binary", "Original_Correct from an earlier review, kept where a later review replaced it"),
    "Verified": ("Verified", "binary", "Yes = a person has checked this facility's location"),
    "Site_UUIDs": ("Site Parcel IDs", "uniqueIdentifier", "Regrid parcel IDs (ll_uuid) that make up the plant, ';'-separated, main parcel first"),
    "Verified_By": ("Verified By", "typeOrCategory", "How the verdict was made: review_round_<N> (review app round N) or viewer (location viewer)"),
    "Verified_At": ("Verified At", "dateAndTime", "When the verdict was made (UTC, ISO 8601)"),
    "Location_Sources": ("Location Sources", "typeOrCategory", "Every source with a location within 250 m of the verified location, '+'-joined. " + SRC_NOTE),
    "Location_Nearest_Source": ("Nearest Source", "typeOrCategory", "The source closest to the verified location (ties within 1 m joined)"),
    "Location_Nearest_Source_m": ("Nearest Source Distance (m)", "measurement", "Distance from the verified location to the nearest source, in metres"),
}

CORRECTED_FIELDS = {
    "CWNS_ID": ("CWNS ID", "uniqueIdentifier", "Clean Watersheds Needs Survey facility ID"),
    "STATE_CODE": ("State", "locationOrPlaceName", "Two-letter state code"),
    "FACILITY_NAME": ("Facility Name", "nameOrTitle", "CWNS facility name"),
    "pop_served": ("Population Served", "countOrAmount", "Population served, from CWNS"),
    "pop_band": ("Population Band", "typeOrCategory", ">1k, 100-1k, below_floor (100 or less) or unknown"),
    "confidence_tier": ("Confidence Tier", "orderedOrRanked", "How far to trust the location: verified (a person checked it) > model (model decision, plant serving over 1,000) > model_small_plant (model decision, 100-1,000; precision not yet measured) > none"),
    "status": ("Status", "typeOrCategory", "verified_correct / verified_corrected (a reviewer kept / corrected it); moved (the model moved it); kept_model, kept_osm, kept_site (the model kept the location); flagged_not_moved (the model doubts it but found no better site); not_assessed (outside the model's scope)"),
    "status_reason": ("Status Reason", "description", "Why the status was given, where there is more to say"),
    "reported_lat": ("CWNS Latitude", "coordinate", "Latitude reported in CWNS"),
    "reported_lon": ("CWNS Longitude", "coordinate", "Longitude reported in CWNS"),
    "out_lat": ("Best Latitude", "coordinate", "Latitude of the plant's best available location (the point shown)"),
    "out_lon": ("Best Longitude", "coordinate", "Longitude of the plant's best available location (the point shown)"),
    "moved_m": ("Moved (m)", "measurement", "Distance from the CWNS coordinates to the best location, in metres, for moved and corrected plants"),
    "coord_method": ("Point Method", "typeOrCategory", "How the point was placed: reported (CWNS coordinates), reviewer, detections (centre of detected plant structures), centroid or polylabel (centre of the parcel)"),
    "coord_in_site": ("Point Inside Site", "binary", "For moved plants: Y when the point falls inside the plant's site parcels"),
    "n_objects": ("Detected Structures", "countOrAmount", "Treatment structures detected in aerial imagery at the site"),
    "site_parcels": ("Site Parcel IDs", "uniqueIdentifier", "Regrid parcel IDs (ll_uuid) that make up the plant's site, ';'-separated"),
    "n_site_parcels": ("Site Parcels", "countOrAmount", "Number of parcels in the plant's site"),
    "moved_to_ll_uuid": ("Moved-To Parcel ID", "uniqueIdentifier", "Regrid parcel ID the plant moved to"),
    "reported_ll_uuid": ("Best Stage 1 Parcel ID", "uniqueIdentifier", "Regrid parcel ID of the site the first model stage judged best (may hold another source's point, not the CWNS coordinates)"),
    "stage1_route": ("Stage 1 Route", "typeOrCategory", "How the first model stage handled the plant: model, osm_confirmed (OpenStreetMap tag) or no_parcel"),
    "stage1_prob_correct": ("Stage 1 Score", "percentageOrRatio", "Model probability (0-1) that the plant is at the best Stage 1 site"),
    "rerank_top_ll_uuid": ("Top Candidate Parcel ID", "uniqueIdentifier", "Regrid parcel ID of the second model stage's top candidate"),
    "rerank_score": ("Top Candidate Score", "percentageOrRatio", "Second-stage score (0-1) of the top candidate"),
    "rerank_fallback": ("Ranked Without Detections", "binary", "Y = nothing was detected among the candidates, so the ranking used parcel features only"),
    "move_cutoff": ("Move Cutoff", "percentageOrRatio", "Score a top candidate had to reach for the plant to be moved"),
    "require_detection": ("Detection Required", "binary", "Y = moves also required a detected structure"),
    "built": ("Built", "dateAndTime", "Date this output was built"),
    "loc_basis": ("Location Basis", "typeOrCategory", "How the location was decided: reviewer, stage1_accept (the CWNS point's site), stage1_accept_seed (a site found from another source), stage2_move, kept_site, flagged_not_moved, not_assessed"),
    "loc_sources": ("Location Sources", "typeOrCategory", "Every source with a location within 250 m of the best location, '+'-joined. " + SRC_NOTE),
    "loc_n_origins": ("Independent Sources", "countOrAmount", "Independent origins among loc_sources (a copy of another source counts once)"),
    "nearest_source": ("Nearest Source", "typeOrCategory", "The source closest to the best location (ties within 1 m joined)"),
    "led_by": ("Found By", "typeOrCategory", "For moved plants: the source that led to the new location"),
    "cwns_point_ll_uuid": ("CWNS Point Parcel ID", "uniqueIdentifier", "Regrid parcel ID the CWNS coordinates fall on"),
    "dist_to_final_cwns_point_m": ("Distance: CWNS Coordinates (m)", "measurement", "Distance from the CWNS coordinates to the best location, in metres"),
    "dist_to_final_cwns_addr_m": ("Distance: CWNS Address Geocode (m)", "measurement", "Distance from the geocoded CWNS address to the best location, in metres"),
    "dist_to_final_icis_fac_frs_m": ("Distance: ICIS Facility Coordinate (m)", "measurement", "Distance from the ICIS-NPDES facility coordinate (FRS) to the best location, in metres (nearest, if several permits)"),
    "dist_to_final_icis_fac_addr_m": ("Distance: ICIS Address Geocode (m)", "measurement", "Distance from the geocoded ICIS-NPDES address to the best location, in metres"),
    "dist_to_final_icis_feat_INF_m": ("Distance: ICIS Influent Point (m)", "measurement", "Distance from the nearest ICIS influent-structure point to the best location, in metres"),
    "dist_to_final_icis_feat_INO_m": ("Distance: ICIS Internal Outfall (m)", "measurement", "Distance from the nearest ICIS internal-outfall point to the best location, in metres"),
    "best_site_id": ("Best Site ID", "uniqueIdentifier", "ID of the site the first model stage scored highest"),
    "best_site_sources": ("Best Site Sources", "typeOrCategory", "Sources whose points fall on the best site, '+'-joined"),
    "best_site_n_origins": ("Best Site Independent Sources", "countOrAmount", "Independent origins among the best site's sources"),
    "best_site_n_seeds": ("Best Site Points", "countOrAmount", "Source points on the best site"),
    "accepted_site_id": ("Accepted Site ID", "uniqueIdentifier", "ID of the site the first model stage accepted, if any"),
    "accepted_sources": ("Accepted Site Sources", "typeOrCategory", "Sources whose points fall on the accepted site, '+'-joined"),
    "alt_site_id": ("Runner-Up Site ID", "uniqueIdentifier", "ID of the second-best site"),
    "alt_site_sources": ("Runner-Up Site Sources", "typeOrCategory", "Sources whose points fall on the second-best site"),
    "alt_site_prob": ("Runner-Up Site Score", "percentageOrRatio", "First-stage score (0-1) of the second-best site"),
    "alt_site_dist_m": ("Runner-Up Site Distance (m)", "measurement", "Distance between the best and second-best sites, in metres"),
    "multi_pass": ("Several Sites Passed", "binary", "Y = more than one site cleared the first stage's threshold"),
    "n_sites": ("Candidate Sites", "countOrAmount", "Sites the first model stage scored for the plant"),
}

ICIS_FIELDS = {
    "npdes_permit": ("NPDES Permit", "uniqueIdentifier", "NPDES permit ID (one row per permit)"),
    "facility_name": ("Facility Name", "nameOrTitle", "ICIS facility name"),
    "city": ("City", "locationOrPlaceName", "ICIS facility city"),
    "state": ("State", "locationOrPlaceName", "ICIS facility state"),
    "icis_lat": ("ICIS Latitude", "coordinate", "Latitude of the facility coordinate ICIS stores for the permit (FRS, WGS84)"),
    "icis_lon": ("ICIS Longitude", "coordinate", "Longitude of the facility coordinate ICIS stores for the permit (FRS, WGS84)"),
    "stage1_score": ("Location Score", "percentageOrRatio", "Model probability (0-1) that the treatment plant is on the parcel the ICIS point falls in (neighbouring parcels with the same owner count as one). Blank: see No Score Reason"),
    "no_score_reason": ("No Score Reason", "description", "Why Location Score is blank"),
    "correction_made": ("Correction Made", "binary", "Y = the plant's confirmed location is more than 250 m from the ICIS point; N = within 250 m; blank = no confirmed location yet"),
    "corrected_lat": ("Confirmed Latitude", "coordinate", "The plant's confirmed location (WGS84), where there is one. If the permit covers more than one treatment plant, the confirmed location nearest the ICIS point"),
    "corrected_lon": ("Confirmed Longitude", "coordinate", "The plant's confirmed location (WGS84), where there is one"),
    "distance_m": ("Distance to Confirmed (m)", "measurement", "Distance from the ICIS point to the confirmed location, in metres"),
    "confirmed_by": ("Confirmed By", "typeOrCategory", "reviewer = a person checked it; model = the model's decision at high confidence"),
    "n_features": ("Permit Features", "countOrAmount", "Influent-structure and internal-outfall points ICIS stores for the permit (distinct coordinates)"),
    "n_features_over_250m": ("Permit Features over 250 m", "countOrAmount", "How many of those are more than 250 m from the confirmed location. Blank = no confirmed location yet"),
}

SURVEY_FIELDS = {
    "CWNS_ID": ("CWNS ID", "uniqueIdentifier", "Clean Watersheds Needs Survey facility ID (one row per plant); joins to the CWNS facility tables"),
    "STATE_CODE": ("State", "locationOrPlaceName", "Two-letter state code"),
    "FACILITY_NAME": ("Facility Name", "nameOrTitle", "CWNS facility name"),
    "status": ("Status", "typeOrCategory", "The plant's location status in the model output: flagged_not_moved (the model doubts the CWNS coordinates but found no better site), reviewed_unresolved (a reviewer could not place it), moved (the model moved it at high confidence), verified_corrected (a reviewer corrected it), kept_model / kept_osm / kept_site / verified_correct (the CWNS coordinates or the earlier location kept)"),
    "status_reason": ("Status Reason", "description", "Why the status was given, where there is more to say"),
    "reported_lat": ("CWNS Latitude", "coordinate", "Latitude reported in CWNS"),
    "reported_lon": ("CWNS Longitude", "coordinate", "Longitude reported in CWNS"),
    "out_lat": ("Suggested Latitude", "coordinate", "Our best location: the CWNS coordinates for low_confidence plants, otherwise the new location"),
    "out_lon": ("Suggested Longitude", "coordinate", "Our best location: the CWNS coordinates for low_confidence plants, otherwise the new location"),
    "moved_m": ("Moved (m)", "measurement", "Distance from the CWNS coordinates to the suggested location, in metres, for moved and corrected plants"),
    "built": ("Built", "dateAndTime", "Date the model output behind this table was built"),
    "survey_reason": ("Survey Reason", "typeOrCategory", "Why the plant is listed: low_confidence (the model could not confirm the CWNS coordinates or place the plant); new_location_model (moved by the model at high confidence since the moved list was sent); new_location_reviewer (corrected by a reviewer, not on the moved list); moved_list_superseded (on the moved list, but today's location is more than 250 m from the one sent)"),
    "sent_flag_20261005": ("Flag Sent 2026-10-05", "typeOrCategory", "The flag the plant carried in the table sent to the survey contractor on 2026-10-05: moved, uncertain or not sent"),
    "dist_from_sent_m": ("Distance from Sent Location (m)", "measurement", "Distance from the location sent on 2026-10-05 to the suggested location, in metres. Blank = not sent"),
}


# ---------------------------------------------------------------------------
# Items
# ---------------------------------------------------------------------------
def _section(head: str, body: str) -> str:
    return f"<p><b>{escape(head)}</b><br>{body}</p>"


def _common_tail(refresh: str, source_desc: str, when: datetime) -> str:
    d = f"{when:%Y-%m-%d}"
    return (_section("Refresh", f"{refresh} Data as of: {escape(source_desc)}. Last refreshed {d}.")
            + _section("Review", f"Metadata are reviewed each time the item is refreshed. Last reviewed {d}.")
            + _section("Point of contact", f"{CONTACT_NAME}, U.S. EPA, "
                       f"<a href='mailto:{CONTACT_EMAIL}'>{CONTACT_EMAIL}</a>")
            + _section("Do not edit here", "This item is a read-only copy. Changes made in ArcGIS Online are "
                       "not carried back to the source and are overwritten at the next refresh. Send corrections "
                       "to the point of contact."))


ITEMS = {
    "master": {
        "name": "tpqa_cwns_master",
        "kind": "layer",
        "title": "National 2022 CWNS Facility Locations with Verified Corrections, U.S. EPA (Internal)",
        "snippet": ("Points for all 2022 Clean Watersheds Needs Survey (CWNS) facilities in the United States, with "
                    "location corrections that EPA reviewers have verified for wastewater treatment plants. Each "
                    "point is the verified location where one exists, otherwise the CWNS coordinates."),
        "overview": ("Every facility in the 2022 Clean Watersheds Needs Survey (treatment plants, collection systems, "
                     "stormwater and nonpoint source projects), with its CWNS attributes. For treatment plants, EPA "
                     "reviewers check the reported coordinates against aerial imagery and parcel data. Where the "
                     "coordinates are wrong, the verified location is recorded (Corrected_X/Y) and the point is "
                     "drawn there; Verified, Original_Correct and Corrected record the verdict, and Location_Sources "
                     "records which source locations (CWNS, ICIS-NPDES) agree with it."),
        "use": ("Use for the best human-verified facility locations. Most facilities are not yet verified "
                "(Verified = No): their point is the CWNS coordinates as reported. Non-point facilities may be "
                "placed at a city, county or watershed (LOCATION_TYPE)."),
        "refresh": "Refreshed when a review round is published.",
        "tags": ["CWNS", "Clean Watersheds Needs Survey", "wastewater", "treatment plants", "facility locations",
                 "location quality assurance"],
        "categories": ["/Categories/Water", "/Categories/Facilities/Permitted and Regulated"],
        "credits": ("cwns", "icis", "parcels", "naip"),
        "fields": MASTER_FIELDS,
    },
    "corrected": {
        "name": "tpqa_cwns_corrected",
        "kind": "layer",
        "title": "National 2022 CWNS Wastewater Treatment Plant Locations, Model-Corrected, U.S. EPA (Internal)",
        "snippet": ("Best available location for every wastewater treatment plant in the 2022 Clean Watersheds "
                    "Needs Survey (CWNS): verified by EPA reviewers where checked, otherwise decided by a machine "
                    "learning model from aerial imagery, parcels and CWNS and ICIS-NPDES locations. Each plant "
                    "carries a status, a confidence tier and the sources that support its location."),
        "overview": ("One point per CWNS treatment plant. A model checks each plant's reported location: a first "
                     "stage scores the sites where CWNS and ICIS-NPDES locate the plant (CWNS coordinates, geocoded "
                     "addresses, the ICIS facility coordinate and permit features), and a second stage ranks nearby "
                     "parcels using structures detected in NAIP aerial imagery. Plants are moved only when the top "
                     "candidate's score reaches the move cutoff. Reviewer verdicts always take precedence."),
        "use": ("Filter by confidence_tier: verified locations were checked by a person; model locations for "
                "plants serving over 1,000 people are the most reliable model decisions; model_small_plant "
                "locations are not yet measured. flagged_not_moved plants keep their CWNS coordinates but are "
                "doubtful. not_assessed plants are outside the model's scope."),
        "refresh": "Refreshed when the location model is rerun.",
        "tags": ["CWNS", "Clean Watersheds Needs Survey", "wastewater", "treatment plants", "facility locations",
                 "location quality assurance", "machine learning"],
        "categories": ["/Categories/Water", "/Categories/Facilities/Permitted and Regulated"],
        "credits": ("cwns", "icis", "parcels", "naip"),
        "fields": CORRECTED_FIELDS,
    },
    "icis_scores": {
        "name": "tpqa_icis_location_scores",
        "kind": "table",
        "title": "National ICIS-NPDES Treatment Plant Permit Location Scores, U.S. EPA (Internal)",
        "snippet": ("Table of NPDES permits linked to wastewater treatment plants, one row per permit, scoring the "
                    "facility coordinate ICIS-NPDES stores and giving a confirmed plant location where one exists. "
                    "For quality assurance of ICIS-NPDES and ECHO facility locations."),
        "overview": ("For each NPDES permit linked to a 2022 CWNS treatment plant: the facility coordinate ICIS-NPDES "
                     "stores (FRS), a model score (0-1) for whether the plant is on the parcel that point falls in, "
                     "and, where the plant's location is confirmed (by a reviewer, or by the model at high "
                     "confidence), the confirmed coordinates, the distance and whether a correction was made (more "
                     "than 250 m away). The permit's influent-structure and internal-outfall points are counted, with "
                     "how many lie more than 250 m from the confirmed location. Where a permit covers more than one "
                     "treatment plant, the row uses the plant whose confirmed location is nearest the ICIS point."),
        "use": ("Points with low scores or Correction Made = Y are the ones to check first. Scores judge the "
                "parcel, not the exact point: a low-scored point can still be within 250 m of the plant on a "
                "neighbouring parcel."),
        "refresh": "Refreshed when the ICIS location export is rerun.",
        "tags": ["ICIS-NPDES", "NPDES permits", "ECHO", "wastewater", "treatment plants", "facility locations",
                 "location quality assurance"],
        "categories": ["/Categories/Enforcement and Compliance Assurance/Water",
                       "/Categories/Facilities/Permitted and Regulated"],
        "credits": ("icis", "cwns", "parcels", "naip"),
        "fields": ICIS_FIELDS,
    },
    "survey_uncertain": {
        "name": "tpqa_cwns_survey_uncertain",
        "kind": "table",
        "title": "National 2022 CWNS Wastewater Treatment Plant Locations to Check in the CWNS Survey, U.S. EPA (Internal)",
        "snippet": ("Table of 2022 Clean Watersheds Needs Survey (CWNS) wastewater treatment plants whose location "
                    "state data coordinators are asked to check in the next CWNS survey, one row per plant. Each "
                    "row gives the reason and our suggested location."),
        "overview": ("The uncertain-locations table for the CWNS survey, rebuilt from the current model output. It "
                     "replaces the uncertain flag in the table sent to the survey contractor on 2026-10-05; that "
                     "table's moved list is closed. Plants are listed when the model could not confirm the CWNS "
                     "coordinates or place the plant (low_confidence), when the model or a reviewer found a new "
                     "location since the moved list was sent (new_location_model, new_location_reviewer), or when a "
                     "moved-list location no longer stands (moved_list_superseded). Plants whose CWNS coordinates "
                     "are now confirmed are left out."),
        "use": ("Join to the CWNS facility tables on CWNS_ID. Suggested Latitude / Longitude is the CWNS "
                "coordinates for low_confidence plants and the new location for the others. Survey Reason says "
                "what the coordinator is asked to check."),
        "refresh": "Refreshed when the survey table is rebuilt from a new model output.",
        "tags": ["CWNS", "Clean Watersheds Needs Survey", "wastewater", "treatment plants", "facility locations",
                 "location quality assurance", "CWNS survey"],
        "categories": ["/Categories/Water", "/Categories/Facilities/Permitted and Regulated"],
        "credits": ("cwns", "icis", "parcels", "naip"),
        "fields": SURVEY_FIELDS,
    },
}


def description_html(key: str, source_desc: str, when: datetime | None = None) -> str:
    it = ITEMS[key]
    when = when or datetime.now()
    kind = "hosted table" if it["kind"] == "table" else "hosted feature layer"
    return (_section("Overview", escape(it["overview"]))
            + _section("Format", f"ArcGIS Online {kind}, published from a file geodatabase. Field descriptions "
                       f"are on the Data tab (Fields).")
            + _section("How to use", escape(it["use"]))
            + _common_tail(it["refresh"], source_desc, when))


def item_properties(key: str, source_desc: str, when: datetime | None = None) -> dict:
    it = ITEMS[key]
    return {"title": it["title"], "snippet": it["snippet"], "description": description_html(key, source_desc, when),
            "tags": ",".join(it["tags"]), "licenseInfo": LICENSE_HTML, "accessInformation": credits(*it["credits"])}


def field_definitions(key: str, present: list[str]) -> tuple[list[dict], list[str]]:
    """updateDefinition 'fields' payload for the fields present in the layer; plus present fields that have no
    metadata (ArcGIS's own OBJECTID / Shape fields are skipped)."""
    import json
    meta = ITEMS[key]["fields"]
    skip = {"objectid", "fid", "shape", "shape__area", "shape__length", "globalid"}
    out, missing = [], []
    for f in present:
        if f.lower() in skip:
            continue
        m = meta.get(f)
        if m is None:
            missing.append(f)
            continue
        alias, vtype, desc = m
        out.append({"name": f, "alias": alias,
                    "description": json.dumps({"value": desc, "fieldValueType": vtype})})
    return out, missing


def iso_metadata_xml(key: str, source_desc: str, when: datetime | None = None) -> str:
    """ArcGIS-format metadata record (Edit metadata): the item elements plus the metadata contact and topic
    category the guidance asks for."""
    it = ITEMS[key]
    when = when or datetime.now()
    x = xml_escape
    contact = (f"<rpIndName>{x(CONTACT_NAME)}</rpIndName><rpOrgName>U.S. Environmental Protection Agency"
               f"</rpOrgName><rpCntInfo><cntAddress addressType=\"both\"><eMailAdd>{x(CONTACT_EMAIL)}</eMailAdd>"
               f"</cntAddress></rpCntInfo><role><RoleCd value=\"007\"/></role>")
    keys = "".join(f"<keyword>{x(t)}</keyword>" for t in it["tags"])
    return (
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?><metadata xml:lang=\"en\">"
        f"<Esri><ArcGISFormat>1.0</ArcGISFormat></Esri>"
        "<dataIdInfo>"
        f"<idCitation><resTitle>{x(it['title'])}</resTitle>"
        f"<date><reviseDate>{when:%Y-%m-%dT%H:%M:%S}</reviseDate></date></idCitation>"
        f"<idAbs>{x(description_html(key, source_desc, when))}</idAbs>"
        f"<idPurp>{x(it['snippet'])}</idPurp>"
        f"<idCredit>{x(credits(*it['credits']))}</idCredit>"
        f"<idPoC>{contact}</idPoC>"
        f"<searchKeys>{keys}</searchKeys>"
        f"<resConst><Consts><useLimit>{x(LICENSE_HTML)}</useLimit></Consts></resConst>"
        f"<tpCat><TopicCatCd value=\"{TOPIC_UTILITIES}\"/></tpCat>"
        "<dataLang><languageCode value=\"eng\"/><countryCode value=\"USA\"/></dataLang>"
        "</dataIdInfo>"
        f"<mdContact>{contact}</mdContact>"
        f"<mdDateSt>{when:%Y-%m-%d}</mdDateSt>"
        "<mdLang><languageCode value=\"eng\"/><countryCode value=\"USA\"/></mdLang>"
        "</metadata>")
