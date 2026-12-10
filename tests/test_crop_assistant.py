import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.crop_tools import generate_extension_summary
from src.nlu_extractor import extract_slot_dict
from src.orchestrator import CropHealthOrchestrator
from src.schemas import CropReportSlots
from src.state_manager import ConversationState


ROOT_DIR = Path(__file__).resolve().parent.parent
SCENARIOS_PATH = ROOT_DIR / "data" / "sample_scenarios.json"
CATALOG_PATH = ROOT_DIR / "data" / "crop_symptom_catalog.json"


def test_schema_validation_rejects_non_positive_and_excessive_area():
    with pytest.raises(ValidationError):
        CropReportSlots(crop="tomato", symptoms=["leaf curl"], affected_area_acres=0.0)

    with pytest.raises(ValidationError):
        CropReportSlots(crop="tomato", symptoms=["leaf curl"], affected_area_acres=-2.5)

    with pytest.raises(ValidationError):
        CropReportSlots(crop="tomato", symptoms=["leaf curl"], affected_area_acres=200000.0)


def test_negative_empty_and_out_of_scope_inputs():
    bot = CropHealthOrchestrator()

    empty_out = bot.handle_turn("   ")
    assert empty_out["summary"] is None
    assert empty_out["state"]["missing_slots"] == ["crop", "symptoms", "affected_area_acres"]

    oos_out = bot.handle_turn("Can you check my loan EMI and weather forecast?")
    assert oos_out["summary"] is None
    assert oos_out["state"]["last_intent"] == "out_of_scope"
    assert oos_out["state"]["missing_slots"] == ["crop", "symptoms", "affected_area_acres"]


def test_negative_unclassified_crop_fallback():
    summary = generate_extension_summary(
        crop="soybean",
        symptoms=["rust"],
        affected_area_acres=1.0,
        catalog_path=CATALOG_PATH,
    )
    assert summary.crop == "soybean"
    assert summary.triage_priority == "routine"
    assert "Unclassified Field Observation" in summary.suspected_condition


def test_unit_conversion_hectares_and_sqm_to_acres():
    ha_slots = extract_slot_dict("Tomato with leaf curl across 2 hectares")
    assert ha_slots["crop"] == "tomato"
    assert ha_slots["affected_area_acres"] == 4.94

    sqm_slots = extract_slot_dict("Rice with spots on 4046.86 sq m")
    assert sqm_slots["crop"] == "rice"
    assert sqm_slots["affected_area_acres"] == 1.0


def test_state_manager_accumulates_and_deduplicates_symptoms():
    state = ConversationState()
    state.update_slots({"crop": "tomato", "symptoms": ["leaf curl", "wilting"]}, append_symptoms=True)
    state.update_slots({"symptoms": ["wilting", "yellowing"]}, append_symptoms=True)
    assert state.slots.symptoms == ["leaf curl", "wilting", "yellowing"]

    state.update_slots({"symptoms": ["spots"]}, append_symptoms=False)
    assert state.slots.symptoms == ["spots"]


def test_mid_conversation_area_correction_escalates_priority():
    bot = CropHealthOrchestrator()
    initial = bot.handle_turn("Cotton with holes across 1 acre.")
    assert initial["summary"] is not None
    assert initial["summary"]["affected_area_acres"] == 1.0
    assert initial["summary"]["triage_priority"] == "medium"

    updated = bot.handle_turn("Update the area to 6 acres.")
    assert updated["summary"] is not None
    assert updated["summary"]["affected_area_acres"] == 6.0
    assert updated["summary"]["triage_priority"] == "high"


def test_reset_intent_clears_conversation_state():
    bot = CropHealthOrchestrator()
    bot.handle_turn("I noticed leaf curl on tomato.")
    assert bot.state.slots.crop == "tomato"

    reset_out = bot.handle_turn("start over")
    assert reset_out["summary"] is None
    assert reset_out["state"]["slots"]["crop"] is None
    assert reset_out["state"]["slots"]["symptoms"] == []
    assert reset_out["state"]["slots"]["affected_area_acres"] is None
    assert bot.state.last_summary is None
    assert reset_out["state"]["turn_count"] == 1


def test_sample_scenarios_end_to_end():
    scenarios = json.loads(SCENARIOS_PATH.read_text(encoding="utf-8"))
    assert len(scenarios) >= 5

    for idx, scenario in enumerate(scenarios, start=1):
        scenario_id = scenario.get("id") or scenario.get("name") or f"scenario_{idx}"
        print(f"\n================ {scenario_id} ================")

        # SC-07 explicitly requires hybrid extraction; use a deterministic model stub.
        from src.hybrid_nlu import HybridParser
        parser = HybridParser(lambda _: '{"crop":"tomato","symptoms":["brown patches"]}') if scenario_id == "SC-07" else None
        bot = CropHealthOrchestrator(parser=parser)
        last_out = None
        for turn_num, turn in enumerate(scenario["turns"], start=1):
            last_out = bot.handle_turn(turn)
            print(f"[Turn {turn_num}] User: {turn}")
            if isinstance(last_out, dict):
                if "reply" in last_out:
                    print(f"[Turn {turn_num}] Assistant: {last_out['reply']}")
                print(f"[Turn {turn_num}] Slots: {last_out.get('state', {}).get('slots')}")

        assert last_out is not None
        assert last_out["state"]["slots"] == scenario["expected_final_slots"]

        if scenario["expect_summary"]:
            assert last_out["summary"] is not None
            assert last_out["summary"]["triage_priority"] == scenario["expected_priority"]
            print(f"--- Officer Brief ({scenario_id}) ---")
            print(json.dumps(last_out["summary"], indent=2, default=str))
        else:
            assert last_out["summary"] is None
            print(f"--- Officer Brief ({scenario_id}): None (expected) ---")