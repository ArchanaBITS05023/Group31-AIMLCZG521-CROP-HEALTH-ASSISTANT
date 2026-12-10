# Comparative NLU evaluation — Group 31

Run from project root in BITS Prayogshala terminal. Stop other model processes first.

```bash
python -m pip install -r requirements-benchmark.txt
python -m pytest -q
python benchmark_models.py --modes rules qwen-0.5b --repeats 3 --require-cuda
```
Each configuration runs in a fresh subprocess. First downloads require network and disk. Stop other model processes first. Save evidence before terminating the lab. Use identical scenarios and record the actual hardware. The larger model is outside the Phase I evaluation scope.

## Metrics and protocol
Same ten existing scenarios, fresh conversation per scenario, three repeats by default (not 30 independent examples). One fixed warm-up utterance per configuration excluded from timing. Same prompt, greedy decoding, 120 generated tokens, batch one; no quantization explicitly requested. End-to-end turn time includes parser, state and summary logic; CUDA synchronized around timing. Model load time may include downloads. GPU peak is PyTorch allocated memory, not total device usage; RSS is sampled process memory after warm-up, not true peak. CPU-only GPU metrics are blank. Exact final crop, symptom set and area scores include expected missing values; not per-turn entity F1. Scenario success additionally requires correct optional slots, summary presence and priority. Raw generated output and accepted fields are saved for manual hallucination review; no automatic hallucination-rate claim because literal grounding cannot establish semantic correctness. Review raw outputs against utterances and context before labeling errors. Failed scenarios are legitimate benchmark results; failed worker processes are recorded separately and return nonzero.

## Evidence
`evidence/benchmark/summary.csv`, `scenario_results.csv`, `rules.json`, `qwen-0.5b.json`, `run_status.json`. Each JSON includes metadata and per-turn transcript, raw model outputs, state, timings and telemetry. The bundled `evidence/benchmark_baseline/` is a real rules-only run on the packaging environment, 27/30 passes; SC-07 fails as expected without LLM. No fresh Qwen results supplied. Historical JSON evidence is retained; earlier report drafts are excluded. The earlier offline stub replay is not a real model benchmark. Review and update report after actual execution. Acknowledge AI assistance and only claim verified personal contributions.
