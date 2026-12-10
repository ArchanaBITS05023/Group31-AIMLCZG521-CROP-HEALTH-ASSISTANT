import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.schemas import ExtensionReviewSummary

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "crop_symptom_catalog.json"
ACRES_PER_HECTARE = 2.47105


def load_symptom_catalog(path: Path = DATA_PATH) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def match_crop_issue(
    crop: str, symptoms: List[str], path: Path = DATA_PATH
) -> Optional[Dict[str, Any]]:
    target_crop = crop.strip().lower()
    lowered_symptoms = [s.strip().lower() for s in symptoms]

    best_match: Optional[Dict[str, Any]] = None
    best_score = 0

    for entry in load_symptom_catalog(path):
        if entry["crop"].lower() != target_crop:
            continue
        keywords = [kw.lower() for kw in entry.get("symptom_keywords", [])]
        score = sum(
            1
            for kw in keywords
            if any(kw in sym or sym in kw for sym in lowered_symptoms)
        )
        if score > best_score:
            best_score = score
            best_match = entry

    return best_match


def determine_triage_priority(
    affected_area_acres: float, catalog_severity: Optional[str]
) -> str:
    if catalog_severity == "high" or affected_area_acres >= 5.0:
        return "high"
    if catalog_severity == "medium" or affected_area_acres >= 1.5:
        return "medium"
    return "routine"


def generate_extension_summary(
    crop: str,
    symptoms: List[str],
    affected_area_acres: float,
    field_location: Optional[str] = None,
    onset_days: Optional[int] = None,
    catalog_path: Path = DATA_PATH,
) -> ExtensionReviewSummary:
    if not crop or not crop.strip():
        raise ValueError("Crop name is required.")
    if not symptoms:
        raise ValueError("At least one observed symptom is required.")
    if affected_area_acres <= 0:
        raise ValueError("Affected area must be greater than zero.")

    clean_crop = crop.strip().lower()
    clean_symptoms = list(dict.fromkeys(s.strip().lower() for s in symptoms if s.strip()))
    area_acres = round(float(affected_area_acres), 2)
    area_hectares = round(area_acres / ACRES_PER_HECTARE, 2)
    location_label = field_location.strip() if field_location and field_location.strip() else "Not specified"

    matched = match_crop_issue(clean_crop, clean_symptoms, path=catalog_path)
    suspected_condition = (
        matched["suspected_condition"]
        if matched
        else "Unclassified Field Observation (Requires Agronomist Inspection)"
    )
    priority = determine_triage_priority(
        area_acres, matched.get("severity_indicator") if matched else None
    )
    extension_action = (
        matched["extension_action"]
        if matched
        else "Conduct physical field inspection, photograph leaf/stem symptoms, and collect soil/tissue samples if spreading."
    )

    digest_source = f"{clean_crop}|{'-'.join(clean_symptoms)}|{area_acres}"
    short_hash = hashlib.sha1(digest_source.encode("utf-8")).hexdigest()[:6].upper()
    report_id = f"EXT-{clean_crop[:3].upper()}-{short_hash}"

    onset_note = f" Onset reported {onset_days} day(s) ago." if onset_days is not None else ""
    officer_brief = (
        f"[{report_id}] Priority: {priority.upper()} | Crop: {clean_crop.title()} | "
        f"Area: {area_acres} acres ({area_hectares} ha) | Location: {location_label}. "
        f"Observed symptoms: {', '.join(clean_symptoms)}.{onset_note} "
        f"Preliminary reference match: {suspected_condition}. "
        f"Recommended next step: {extension_action}"
    )

    return ExtensionReviewSummary(
        report_id=report_id,
        crop=clean_crop,
        symptoms=clean_symptoms,
        affected_area_acres=area_acres,
        affected_area_hectares=area_hectares,
        field_location=location_label,
        suspected_condition=suspected_condition,
        triage_priority=priority,  # type: ignore[arg-type]
        recommended_extension_action=extension_action,
        officer_brief=officer_brief,
    )