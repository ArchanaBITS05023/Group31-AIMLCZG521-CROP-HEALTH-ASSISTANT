from copy import deepcopy
from typing import Any, Dict, List, Optional

from src.schemas import CropReportSlots, ExtensionReviewSummary


REQUIRED_SLOTS = ("crop", "symptoms", "affected_area_acres")


class ConversationState:
    """Tracks multi-turn crop health slots, summary output, and turn history."""

    def __init__(self, initial_slots: Optional[CropReportSlots] = None) -> None:
        self.slots: CropReportSlots = initial_slots or CropReportSlots()
        self.last_summary: Optional[ExtensionReviewSummary] = None
        self.last_intent: Optional[str] = None
        self.history: List[Dict[str, str]] = []

    def update_slots(
        self, extracted: Dict[str, Any], append_symptoms: bool = True
    ) -> CropReportSlots:
        """Merge extracted fields into current state without losing previously captured info."""
        current_data = self.slots.model_dump()

        for key, value in extracted.items():
            if key not in current_data or value is None:
                continue
            if key == "symptoms":
                if not value:
                    continue
                if append_symptoms and current_data["symptoms"]:
                    merged = list(
                        dict.fromkeys([*current_data["symptoms"], *value])
                    )
                    current_data["symptoms"] = merged
                else:
                    current_data["symptoms"] = list(dict.fromkeys(value))
            else:
                current_data[key] = value

        self.slots = CropReportSlots(**current_data)
        return self.slots

    def missing_required_slots(self) -> List[str]:
        """Return required slot names that are still empty/unset."""
        data = self.slots.model_dump()
        missing: List[str] = []
        for field in REQUIRED_SLOTS:
            val = data.get(field)
            if val is None or (isinstance(val, list) and len(val) == 0):
                missing.append(field)
        return missing

    def is_ready_for_summary(self) -> bool:
        return len(self.missing_required_slots()) == 0

    def record_turn(self, role: str, content: str) -> None:
        self.history.append({"role": role, "content": content})

    def reset(self) -> None:
        self.slots = CropReportSlots()
        self.last_summary = None
        self.last_intent = None
        self.history.clear()

    def snapshot(self) -> Dict[str, Any]:
        return {
            "slots": deepcopy(self.slots.model_dump()),
            "missing_slots": self.missing_required_slots(),
            "last_intent": self.last_intent,
            "turn_count": len(self.history),
        }