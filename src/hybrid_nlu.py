"""Hybrid NLU: deterministic rules + Pydantic validation + optional local Qwen fallback/enrichment."""

import json
import re
from typing import List, Optional

from src.config import settings
from src.nlu_extractor import parse_user_message, _is_negated
from src.schemas import CropReportSlots, ExtractionResult, QwenSlotOutput

SYSTEM_PROMPT = """You are a strict slot extractor for agricultural crop reports.
Extract ONLY verbatim crop name and symptom phrases present in the user's message.
Return ONLY a valid JSON object matching: {"crop": string | null, "symptoms": string[]}.
Ignore negated observations and generic words such as field or plant as crop names. Never invent diseases, never add facts not in the message, and use null or [] when absent."""


def _extract_json_object(raw_text: str) -> dict:
    """Parse JSON object from LLM output, stripping optional ```json fences."""
    cleaned = raw_text.strip()
    fenced = re.search(
        r"```(?:json)?\s*(\{.*?\})\s*```",
        cleaned,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if fenced:
        cleaned = fenced.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]

    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("Expected a JSON object from Qwen.")
    return parsed


class QwenExtractor:
    """Loads a local Hugging Face causal LM (defaulting to settings.llm_model or Qwen2.5-3B-Instruct)."""

    def __init__(self, model_name: Optional[str] = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        chosen_model = model_name or (
            settings.llm_model
            if "qwen" in settings.llm_model.lower()
            else "Qwen/Qwen2.5-3B-Instruct"
        )
        self.model_name = chosen_model
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(chosen_model)

        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            chosen_model,
            dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        if not torch.cuda.is_available():
            self.model = self.model.to("cpu")
        self.model.eval()

    def __call__(self, text: str) -> str:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "My tomato has brown patches."},
            {
                "role": "assistant",
                "content": '{"crop": "tomato", "symptoms": ["brown patches"]}',
            },
            {"role": "user", "content": "Actually 3 acres."},
            {"role": "assistant", "content": '{"crop": null, "symptoms": []}'},
            {"role": "user", "content": text},
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        with self.torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=120,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        gen_tokens = outputs[0, inputs["input_ids"].shape[1] :]
        return self.tokenizer.decode(gen_tokens, skip_special_tokens=True)


class HybridParser:
    """Runs rule-based Pydantic extraction first, then invokes Qwen when text slots are missing/incomplete."""

    def __init__(self, extractor=None):
        self.extractor = extractor
        self.last_error: Optional[str] = None
        self.used_llm: bool = False
        self.last_llm_fields: List[str] = []

    def reset_telemetry(self) -> None:
        self.last_error = None
        self.used_llm = False
        self.last_llm_fields = []

    @staticmethod
    def _is_grounded(value: str, source_text: str) -> bool:
        val = value.strip()
        if not val:
            return False
        pattern = rf"(?<!\w){re.escape(val)}(?!\w)"
        return any(not _is_negated(source_text, m.start()) for m in re.finditer(pattern, source_text, flags=re.IGNORECASE))

    def __call__(
        self, text: str, has_existing_slots: bool = False
    ) -> ExtractionResult:
        self.reset_telemetry()
        result = parse_user_message(text, has_existing_slots=has_existing_slots)

        if self.extractor is None or result.intent in {
            "reset",
            "out_of_scope",
            "lookup_guidance",
        }:
            result.source = "rules"
            return result

        # Skip Qwen for pure numeric area updates/corrections
        numeric_only = re.fullmatch(
            r"(?:actually[, ]+|update(?: the)? area to |the affected area is )*\s*\d+(?:\.\d+)?\s*(?:acres?|hectares?|ha|ac|sqm|m2|sq\.?\s*m)\s*[.!]?",
            text.lower().strip(),
        )
        if numeric_only:
            result.source = "rules"
            return result

        slots_dict = result.slots.model_dump()
        # Call Qwen whenever crop OR symptoms is missing from rule extraction
        if slots_dict["crop"] and slots_dict["symptoms"]:
            result.source = "rules"
            return result

        self.used_llm = True
        added_fields: List[str] = []

        try:
            raw_str = self.extractor(text)
            raw_obj = _extract_json_object(raw_str)
            validated = QwenSlotOutput.model_validate(raw_obj)

            if (
                not slots_dict["crop"]
                and validated.crop
                and self._is_grounded(validated.crop, text)
            ):
                candidate_crop = validated.crop.strip().lower()
                if len(candidate_crop) >= 2 and candidate_crop not in {"field", "crop", "plant", "plants", "leaf", "leaves", "farm", "unknown"}:
                    slots_dict["crop"] = candidate_crop
                    added_fields.append("crop")

            if not slots_dict["symptoms"] and validated.symptoms:
                grounded_syms = [
                    s.strip().lower()
                    for s in validated.symptoms
                    if isinstance(s, str)
                    and self._is_grounded(s, text)
                    and len(s.strip()) >= 2
                ]
                deduped_syms = list(dict.fromkeys(grounded_syms))
                if deduped_syms:
                    slots_dict["symptoms"] = deduped_syms
                    added_fields.append("symptoms")

            # Validate merged slots with Pydantic and record which fields Qwen added
            result.slots = CropReportSlots(**slots_dict)
            self.last_llm_fields = added_fields
            result.llm_added_fields = list(added_fields)
            result.source = "hybrid_qwen" if added_fields else "rules"

            if result.intent == "unknown" and (
                result.slots.crop or result.slots.symptoms
            ):
                result.intent = "report_observation"

        except Exception as exc:
            # Keep exact exception class name for tests and telemetry
            self.last_error = type(exc).__name__
            result.source = "rules"

        return result