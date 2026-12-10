# Crop Health Reporting Assistant — Group 31, Phase I
BITS Pilani AIMLCZG521. Target Git tag: assignment-1.

Run from the project root in Prayogshala. Open `crop_assistant_note.ipynb` and execute sequentially, or use:

```bash
python -m pip install -r requirements-benchmark.txt
python -m pytest -q
python benchmark_models.py --modes rules qwen-0.5b --repeats 3 --require-cuda
python -m src.confirmed_app --mode hybrid
```

Rules-only CLI: `python -m src.app`. Hybrid confirmation CLI saves locally, not to an actual extension office. Watch for model-load warnings; the CLI can fall back to rules. Use synthetic data. Type exit to quit.

## Evidence
Copy your actual Prayogshala `evidence/benchmark/` and `evidence/current_validation/` folders into this project before running the notebook. The notebook reuses complete benchmark evidence by default; otherwise it runs a new GPU experiment in a timestamped directory. The supplied baseline and historical JSON files are not the latest live experiment. The offline replay uses a stub for SC-07. Preserve the original executed notebook separately. Technical report and recording guide are excluded because their earlier versions describe a different scope and need revision.

## Architecture and limitations
CLI -> rules-first NLU -> selective Qwen text-slot fallback -> validation -> dialogue state/orchestrator -> synthetic catalog summary -> optional confirmation and local SQLite. Simple negation and literal grounding are imperfect. Session-local duplicate prevention only. No diagnosis or actual office submission. Verify individual ownership and commits; acknowledge AI assistance.
