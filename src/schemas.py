from typing import List, Literal, Optional
from pydantic import BaseModel, Field


class CropReportSlots(BaseModel):
    crop: Optional[str] = Field(default=None, min_length=2, description="Affected crop name")
    symptoms: List[str] = Field(default_factory=list, description="List of observed symptoms")
    affected_area_acres: Optional[float] = Field(
        default=None, gt=0, le=100000, description="Affected field area normalized to acres (> 0)"
    )
    field_location: Optional[str] = Field(default=None, description="Optional village/plot identifier")
    onset_days: Optional[int] = Field(default=None, ge=0, description="Days since symptoms were first noticed")


class QwenSlotOutput(BaseModel):
    """Pydantic schema used to validate structured JSON returned by Qwen."""

    crop: Optional[str] = Field(default=None)
    symptoms: List[str] = Field(default_factory=list)


class ExtractionResult(BaseModel):
    intent: Literal[
        "report_observation",
        "update_observation",
        "lookup_guidance",
        "reset",
        "out_of_scope",
        "unknown",
    ]
    slots: CropReportSlots = Field(default_factory=CropReportSlots)
    append_symptoms: bool = False
    clarification_needed: Optional[str] = None
    input_warning: Optional[str] = None
    source: Literal["rules", "hybrid_qwen"] = "rules"
    llm_added_fields: List[str] = Field(default_factory=list)


class ExtensionReviewSummary(BaseModel):
    report_id: str
    crop: str
    symptoms: List[str]
    affected_area_acres: float
    affected_area_hectares: float
    field_location: str
    suspected_condition: str
    triage_priority: Literal["routine", "medium", "high"]
    recommended_extension_action: str
    officer_brief: str