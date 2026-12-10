from typing import Any, Dict, List, Optional

from src.config import settings
from src.crop_tools import generate_extension_summary, load_symptom_catalog
from src.nlu_extractor import parse_user_message
from src.state_manager import ConversationState


SLOT_PROMPTS = {
    "crop": "the affected crop name (for example, rice, tomato, or cotton)",
    "symptoms": "the observed symptoms (for example, yellowing, leaf spots, or leaf curl)",
    "affected_area_acres": "the affected area (for example, 2.5 acres or 1 hectare)",
}


def _build_missing_slots_reply(missing: List[str], captured_preview: str) -> str:
    prompts = [SLOT_PROMPTS.get(slot, slot) for slot in missing]
    if len(prompts) == 1:
        needed = prompts[0]
    elif len(prompts) == 2:
        needed = f"{prompts[0]} and {prompts[1]}"
    else:
        needed = ", ".join(prompts[:-1]) + f", and {prompts[-1]}"

    prefix = f"Noted ({captured_preview}). " if captured_preview else ""
    return f"{prefix}To prepare the extension-office review summary, please share {needed}."


class CropHealthOrchestrator:
    """Coordinates NLU extraction, multi-turn slot collection, triage tools, and review output."""

    def __init__(self, state: Optional[ConversationState] = None, parser=None) -> None:
        self.state = state or ConversationState()
        self.parser = parser or parse_user_message

    def _captured_preview(self) -> str:
        parts: List[str] = []
        if self.state.slots.crop:
            parts.append(f"crop: {self.state.slots.crop}")
        if self.state.slots.symptoms:
            parts.append(f"symptoms: {', '.join(self.state.slots.symptoms)}")
        if self.state.slots.affected_area_acres is not None:
            parts.append(f"area: {self.state.slots.affected_area_acres} acres")
        return "; ".join(parts)

    def handle_turn(self, user_message: str) -> Dict[str, Any]:
        cleaned = user_message.strip()
        if not cleaned:
            return {
                "reply": "Please describe the affected crop, observed symptoms, and affected area.",
                "state": self.state.snapshot(),
                "summary": None,
            }

        self.state.record_turn("user", cleaned)
        has_existing = bool(
            self.state.slots.crop
            or self.state.slots.symptoms
            or self.state.slots.affected_area_acres is not None
        )
        try:
            parsed = self.parser(cleaned, has_existing_slots=has_existing)
        except ValueError:
            reply = "Invalid observation. Please provide a positive area within the supported range."
            self.state.record_turn("assistant", reply)
            return {"reply": reply, "state": self.state.snapshot(), "summary": None}
        self.state.last_intent = parsed.intent

        if parsed.intent == "reset":
            self.state.reset()
            reply = "Cleared previous field observations. Share the crop, symptoms, and affected area for a new report."
            self.state.record_turn("assistant", reply)
            return {"reply": reply, "state": self.state.snapshot(), "summary": None}

        if parsed.intent == "out_of_scope":
            reply = (
                "I assist with logging crop health observations and summarizing them for extension-office review. "
                "Please share the crop name, observed symptoms, and affected area."
            )
            self.state.record_turn("assistant", reply)
            return {"reply": reply, "state": self.state.snapshot(), "summary": None}

        if parsed.intent == "lookup_guidance":
            catalog = load_symptom_catalog(settings.catalog_path)
            if self.state.slots.crop:
                catalog = [c for c in catalog if c["crop"].lower() == self.state.slots.crop.lower()]
            if not catalog:
                reply = "No reference symptom profiles matched. You can still log any crop, symptoms, and affected area."
            else:
                lines = ["Reference crop symptom profiles:"]
                for item in catalog:
                    lines.append(
                        f"- {item['crop'].title()}: {', '.join(item['symptom_keywords'])} -> {item['suspected_condition']}"
                    )
                reply = "\n".join(lines)
            self.state.record_turn("assistant", reply)
            return {"reply": reply, "state": self.state.snapshot(), "summary": None}

        extracted_non_null = {
            k: v
            for k, v in parsed.slots.model_dump().items()
            if v is not None and not (isinstance(v, list) and len(v) == 0)
        }
        try:
            self.state.update_slots(
                extracted_non_null, append_symptoms=parsed.append_symptoms
            )
        except ValueError as exc:
            reply = f"One of the observation values is invalid: {exc}. Please enter valid details."
            self.state.record_turn("assistant", reply)
            return {"reply": reply, "state": self.state.snapshot(), "summary": None}

        missing = self.state.missing_required_slots()
        if missing:
            base_reply = parsed.clarification_needed or _build_missing_slots_reply(
                missing, self._captured_preview()
            )
            reply = f"{parsed.input_warning} {base_reply}" if parsed.input_warning else base_reply
            self.state.record_turn("assistant", reply)
            return {"reply": reply, "state": self.state.snapshot(), "summary": None}

        if parsed.input_warning:
            self.state.last_summary = None
            reply = parsed.input_warning + " Please confirm the valid affected area before generating a new summary."
            self.state.record_turn("assistant", reply)
            return {"reply": reply, "state": self.state.snapshot(), "summary": None}

        summary = generate_extension_summary(
            crop=self.state.slots.crop,  # type: ignore[arg-type]
            symptoms=self.state.slots.symptoms,
            affected_area_acres=self.state.slots.affected_area_acres,  # type: ignore[arg-type]
            field_location=self.state.slots.field_location,
            onset_days=self.state.slots.onset_days,
            catalog_path=settings.catalog_path,
        )
        self.state.last_summary = summary

        reply = "\n".join(
            [
                f"Extension-Office Review Summary ({summary.report_id}):",
                f"- Crop: {summary.crop.title()}",
                f"- Observed Symptoms: {', '.join(summary.symptoms)}",
                f"- Affected Area: {summary.affected_area_acres} acres ({summary.affected_area_hectares} ha)",
                f"- Triage Priority: {summary.triage_priority.upper()}",
                f"- Suspected Condition (Preliminary): {summary.suspected_condition}",
                f"- Recommended Extension Action: {summary.recommended_extension_action}",
            ]
        )
        self.state.record_turn("assistant", reply)
        return {
            "reply": reply,
            "state": self.state.snapshot(),
            "summary": summary.model_dump(),
        }