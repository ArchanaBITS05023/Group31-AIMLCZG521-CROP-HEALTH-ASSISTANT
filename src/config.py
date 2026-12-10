import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


@dataclass(frozen=True)
class Settings:
    app_name: str = "Crop Health Reporting Assistant"
    default_area_unit: str = os.getenv("AREA_UNIT_DEFAULT", "acres")
    catalog_path: Path = Path(
        os.getenv("CROP_CATALOG_PATH", str(DATA_DIR / "crop_symptom_catalog.json"))
    )
    scenarios_path: Path = Path(
        os.getenv("SAMPLE_SCENARIOS_PATH", str(DATA_DIR / "sample_scenarios.json"))
    )
    llm_api_key: str | None = os.getenv("GEMINI_API_KEY") or os.getenv("OPENAI_API_KEY")
    llm_model: str = os.getenv("LLM_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
    use_llm: bool = os.getenv("USE_LLM", "false").lower() == "true"


settings = Settings()