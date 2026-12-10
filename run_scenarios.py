"""Replay scenarios; offline stub by default, real Qwen with --live."""
import argparse,json
from pathlib import Path
from src.hybrid_nlu import HybridParser,QwenExtractor
from src.orchestrator import CropHealthOrchestrator

def main():
    p=argparse.ArgumentParser();p.add_argument('--live',action='store_true');p.add_argument('--model',default='Qwen/Qwen2.5-0.5B-Instruct');a=p.parse_args()
    model=QwenExtractor(a.model) if a.live else None
    rows=[]
    for s in json.loads(Path('data/sample_scenarios.json').read_text()):
        parser=HybridParser(model if a.live else (lambda _: '{"crop":"tomato","symptoms":["brown patches"]}') if s['id']=='SC-07' else None)
        bot=CropHealthOrchestrator(parser=parser); turns=[]
        for t in s['turns']:
            out=bot.handle_turn(t);turns.append({'user':t,**out,'used_llm':parser.used_llm,'llm_added':parser.last_llm_fields,'last_error':parser.last_error})
        ok=out['state']['slots']==s['expected_final_slots'] and bool(out['summary'])==s['expect_summary'] and (not out['summary'] or out['summary']['triage_priority']==s['expected_priority'])
        rows.append({'id':s['id'],'mode':a.model if a.live else 'offline stub SC-07 only','status':'PASS' if ok else 'FAIL','expected':s,'turns':turns});print(s['id'],rows[-1]['status'])
    path=Path('evidence/live_scenarios.json' if a.live else 'evidence/merged_scenarios.json');path.write_text(json.dumps(rows,indent=2,default=str));print(path)
    return 0 if all(r['status']=='PASS' for r in rows) else 1
if __name__=='__main__':raise SystemExit(main())
