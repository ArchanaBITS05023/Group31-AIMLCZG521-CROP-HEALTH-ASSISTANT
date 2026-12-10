"""Repeatable end-to-end comparison. Each configuration runs in a fresh process."""
import argparse, csv, json, platform, statistics, subprocess, sys, time
from pathlib import Path
from importlib.metadata import version, PackageNotFoundError
from src.hybrid_nlu import HybridParser, QwenExtractor
from src.orchestrator import CropHealthOrchestrator

ROOT = Path(__file__).resolve().parent
MODELS = {'rules': None, 'qwen-0.5b': 'Qwen/Qwen2.5-0.5B-Instruct', 'qwen-3b': 'Qwen/Qwen2.5-3B-Instruct'}

def package(name):
    try: return version(name)
    except PackageNotFoundError: return None

def memory():
    try:
        import psutil
        return round(psutil.Process().memory_info().rss / 2**20, 2)
    except ImportError: return None

def score(out, scenario):
    actual = out['state']['slots']; expected = scenario['expected_final_slots']
    crop = actual['crop'] == expected['crop']
    symptoms = set(actual['symptoms']) == set(expected['symptoms'])
    area = actual['affected_area_acres'] == expected['affected_area_acres']
    summary = bool(out['summary']) == scenario['expect_summary']
    priority = (out['summary']['triage_priority'] if out['summary'] else None) == scenario['expected_priority']
    return dict(crop_exact=crop, symptoms_exact=symptoms, area_exact=area, summary_correct=summary, priority_correct=priority, passed=crop and symptoms and area and summary and priority and actual['field_location']==expected['field_location'] and actual['onset_days']==expected['onset_days'])

def run(mode, repeats, output, require_cuda=False):
    model_id = MODELS[mode]; model = None; torch = None; load_s = None
    if model_id:
        import torch
        if require_cuda and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable; check lab GPU allocation.')
        start = time.perf_counter(); model = QwenExtractor(model_id)
        if torch.cuda.is_available(): torch.cuda.synchronize()
        load_s = time.perf_counter()-start
    cuda = bool(torch is not None and torch.cuda.is_available())
    def sync():
        if cuda: torch.cuda.synchronize()
    gpu_loaded = torch.cuda.memory_allocated()/2**20 if cuda else None
    # Same warm-up utterance, excluded from measured workload.
    warm = HybridParser(model); warm('My tomato has silvery streaks.')
    sync()
    if cuda: torch.cuda.reset_peak_memory_stats()
    scenarios = json.loads((ROOT/'data/sample_scenarios.json').read_text())
    rows=[]; turns=[]; rss=[memory()]
    for rep in range(1,repeats+1):
        for scenario in scenarios:
            raw=[]
            def extract(text):
                result=model(text); raw.append(result); return result
            parser=HybridParser(extract if model else None); bot=CropHealthOrchestrator(parser=parser)
            times=[]; calls=0; errors=0
            for idx, utterance in enumerate(scenario['turns'],1):
                raw.clear(); parser.reset_telemetry(); sync(); start=time.perf_counter()
                out=bot.handle_turn(utterance); sync(); elapsed=(time.perf_counter()-start)*1000
                times.append(elapsed); calls+=int(parser.used_llm); errors+=int(parser.last_error is not None); rss.append(memory())
                turns.append(dict(mode=mode,repeat=rep,scenario=scenario['id'],turn=idx,user=utterance,latency_ms=elapsed,llm_invoked=parser.used_llm,llm_added=parser.last_llm_fields.copy(),llm_error=parser.last_error,raw_model_output=raw.copy(),**out))
            metrics=score(out,scenario)
            rows.append(dict(mode=mode,repeat=rep,scenario=scenario['id'],**metrics,turns=len(times),llm_calls=calls,llm_errors=errors,mean_turn_ms=statistics.mean(times)))
            print(mode,rep,scenario['id'],'PASS' if metrics['passed'] else 'FAIL',flush=True)
    meta=dict(mode=mode,model=model_id,device=str(model.model.device) if model else 'CPU (rules)',dtype=str(model.model.dtype) if model else None,python=sys.version,platform=platform.platform(),packages={p:package(p) for p in ['torch','transformers','accelerate','pydantic','psutil']},gpu=torch.cuda.get_device_name(0) if cuda else None,load_seconds=load_s,gpu_allocated_after_load_mib=gpu_loaded,gpu_peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20 if cuda else None,peak_sampled_process_rss_mib=max((x for x in rss if x is not None),default=None),warmup_error=warm.last_error,repeats=repeats,decoding='greedy, max_new_tokens=120, batch=1' if model else None)
    (output/f'{mode}.json').write_text(json.dumps(dict(metadata=meta,scenarios=rows,turns=turns),indent=2,default=str),encoding='utf-8')

def summarize(data):
    rows=data['scenarios']; turns=data['turns']; meta=data['metadata']; n=len(rows)
    result={'mode':meta['mode'],'scenarios':n,'passed':sum(r['passed'] for r in rows)}
    for key in ('passed','crop_exact','symptoms_exact','area_exact','summary_correct','priority_correct'):
        result[key+'_pct']=round(100*sum(r[key] for r in rows)/n,2)
    result.update(turns=len(turns),llm_calls=sum(t['llm_invoked'] for t in turns),llm_invocation_pct=round(100*sum(t['llm_invoked'] for t in turns)/len(turns),2),llm_errors=sum(t['llm_error'] is not None for t in turns),mean_turn_ms=round(statistics.mean(t['latency_ms'] for t in turns),3),median_turn_ms=round(statistics.median(t['latency_ms'] for t in turns),3))
    result.update({k:meta[k] for k in ('load_seconds','gpu_allocated_after_load_mib','gpu_peak_allocated_mib','peak_sampled_process_rss_mib','device','dtype')})
    return result

def write_csv(path,rows):
    if rows:
        with path.open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--modes',nargs='+',choices=MODELS,default=['rules','qwen-0.5b']); p.add_argument('--repeats',type=int,default=3); p.add_argument('--output',default='evidence/benchmark'); p.add_argument('--require-cuda',action='store_true'); p.add_argument('--worker',choices=MODELS,help=argparse.SUPPRESS); a=p.parse_args()
    if a.repeats<1: p.error('repeats must be positive')
    output=Path(a.output).resolve(); output.mkdir(parents=True,exist_ok=True)
    if a.worker: run(a.worker,a.repeats,output,a.require_cuda); return 0
    results=[]; failures={}; details=[]
    for mode in dict.fromkeys(a.modes):
        path=output/f'{mode}.json'; path.unlink(missing_ok=True)
        cmd=[sys.executable,str(Path(__file__).resolve()),'--worker',mode,'--repeats',str(a.repeats),'--output',str(output)]
        if a.require_cuda: cmd.append('--require-cuda')
        status=subprocess.run(cmd,cwd=ROOT).returncode
        if status or not path.exists(): failures[mode]=f'worker exit {status}'; continue
        data=json.loads(path.read_text()); results.append(summarize(data)); details.extend(data['scenarios'])
    for name in ('summary.csv','scenario_results.csv'): (output/name).unlink(missing_ok=True)
    write_csv(output/'summary.csv',results); write_csv(output/'scenario_results.csv',details)
    (output/'run_status.json').write_text(json.dumps({'requested':a.modes,'completed':[r['mode'] for r in results],'failures':failures},indent=2))
    print(json.dumps(results,indent=2)); print('Evidence:',output)
    return int(bool(failures))
if __name__=='__main__': raise SystemExit(main())
