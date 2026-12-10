import re
from typing import Any, Dict, List, Literal, Optional, Tuple

from src.schemas import CropReportSlots, ExtractionResult


KNOWN_CROPS = (
    "rice",
    "paddy",
    "wheat",
    "tomato",
    "cotton",
    "groundnut",
    "maize",
    "corn",
    "sugarcane",
    "potato",
    "onion",
    "chili",
    "chilli",
    "banana",
    "soybean",
)

SYMPTOM_PATTERNS = (
    "brown spots",
    "black patches",
    "yellow leaves",
    "yellowing",
    "yellow spots",
    "yellow stripes",
    "yellow halo",
    "brown lesions",
    "dark spots",
    "leaf spots",
    "spots",
    "leaf curl",
    "curling",
    "wilting",
    "blight",
    "stunted growth",
    "stunted",
    "mosaic",
    "holes",
    "chewed leaves",
    "caterpillar",
    "bolls shedding",
    "shedding",
    "orange pustules",
    "rust",
    "powdery",
    "leaf drop",
    "defoliation",
    "root rot",
    "drying",
)

NEGATION_PREFIX_RE = re.compile(
    r"\b(?:no|not|without|never|neither|nor)\s+(?:\w+\s+){0,2}$",
    flags=re.IGNORECASE,
)


def _is_negated(text: str, match_start: int) -> bool:
    prefix = text[:match_start]
    return NEGATION_PREFIX_RE.search(prefix) is not None


def detect_intent(
    text: str, has_existing_slots: bool = False
) -> Literal[
    "report_observation",
    "update_observation",
    "lookup_guidance",
    "reset",
    "out_of_scope",
    "unknown",
]:
    lowered = text.lower().strip()
    if any(k in lowered for k in ("reset", "start over", "new report", "clear")):
        return "reset"
    if any(k in lowered for k in ("weather", "loan", "emi", "movie", "cricket", "recipe")):
        return "out_of_scope"
    if any(k in lowered for k in ("guidance", "catalog", "known issues", "what symptoms")):
        return "lookup_guidance"
    if has_existing_slots and any(
        k in lowered for k in ("update", "change", "actually", "instead", "replace", "also")
    ):
        return "update_observation"
    slots, _ = extract_slot_dict_with_warnings(text)
    if slots:
        return "report_observation"
    if any(k in lowered for k in ("crop", "field", "plant", "leaf", "leaves", "symptom", "acre", "hectare")):
        return "report_observation"
    return "unknown"


def extract_slot_dict_with_warnings(text: str) -> Tuple[Dict[str, Any], Optional[str]]:
    extracted: Dict[str, Any] = {}
    lowered = text.lower()
    input_warning: Optional[str] = None

    # 1. Crop extraction (skip explicitly negated crops like "not cotton")
    for crop in KNOWN_CROPS:
        for m in re.finditer(rf"\b{re.escape(crop)}\b", lowered):
            if not _is_negated(lowered, m.start()):
                extracted["crop"] = "rice" if crop == "paddy" else crop
                break
        if "crop" in extracted:
            break

    # 2. Observed symptoms extraction (longest phrases first, ignoring negated matches)
    matched_symptoms: List[str] = []
    for phrase in sorted(SYMPTOM_PATTERNS, key=len, reverse=True):
        for m in re.finditer(rf"\b{re.escape(phrase)}\b", lowered):
            if _is_negated(lowered, m.start()):
                continue
            if not any(phrase in existing for existing in matched_symptoms):
                matched_symptoms.append(phrase)
            break
    if matched_symptoms:
        extracted["symptoms"] = matched_symptoms

    # 3. Affected area normalized to acres (reject non-positive or out-of-range values with a warning)
    acre_match = re.search(r"(?<![\w.\-+])([+-]?\d+(?:\.\d+)?)\s*(?:acres?|ac)\b", lowered)
    hectare_match = re.search(r"(?<![\w.\-+])([+-]?\d+(?:\.\d+)?)\s*(?:hectares?|ha)\b", lowered)
    sqm_match = re.search(
        r"(?<![\w.\-+])([+-]?\d+(?:\.\d+)?)\s*(?:sq\.?\s*m|square\s*met(?:er|re)s?|sqm|m2)\b",
        lowered,
    )

    raw_acres: Optional[float] = None
    if acre_match:
        raw_acres = float(acre_match.group(1))
    elif hectare_match:
        raw_acres = round(float(hectare_match.group(1)) * 2.47105, 2)
    elif sqm_match:
        raw_acres = round(float(sqm_match.group(1)) / 4046.86, 4)

    if raw_acres is not None:
        if 0 < raw_acres <= 100000:
            extracted["affected_area_acres"] = raw_acres
        else:
            input_warning = (
                f"Ignored invalid affected area ({raw_acres:g} acres); "
                "please enter a positive area up to 100,000 acres."
            )

    # 4. Optional onset duration in days
    days_match = re.search(r"\b(\d+)\s*(?:days?)\b", lowered)
    weeks_match = re.search(r"\b(\d+)\s*(?:weeks?)\b", lowered)
    if days_match:
        extracted["onset_days"] = int(days_match.group(1))
    elif weeks_match:
        extracted["onset_days"] = int(weeks_match.group(1)) * 7

    # 5. Optional field/village location
    loc_match = re.search(r"\b(?:village|block|plot|district)\s+([a-z0-9\-]+)", lowered)
    if loc_match:
        extracted["field_location"] = loc_match.group(0).title()

    return extracted, input_warning


def extract_slot_dict(text: str) -> Dict[str, Any]:
    slots, _ = extract_slot_dict_with_warnings(text)
    return slots


def parse_user_message(text: str, has_existing_slots: bool = False) -> ExtractionResult:
    lowered = text.lower()
    intent = detect_intent(text, has_existing_slots=has_existing_slots)
    raw_slots, input_warning = extract_slot_dict_with_warnings(text)
    replace_mode = any(k in lowered for k in ("replace symptoms", "only symptom", "instead of"))
    slots = CropReportSlots(**raw_slots)
    return ExtractionResult(
        intent=intent,
        slots=slots,
        append_symptoms=not replace_mode,
        input_warning=input_warning,
    )