"""Resumable original k8 S/D/B validation. Gold is joined only for metrics."""
import sys,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd
from src.utils import ROOT,read_json,write_json,fingerprint
from src.meta_features import prepare,inputs,STRATEGIES
from src.retrieval import SemanticRetriever
from src.selection import select_demonstrations
from src.prompting import build_prompt
from src.experiment_cache import PredictionCache,read_records,append_record
from filelock import FileLock

def run(limit=None):
 from src.llm_inference import QwenInference
 prepare();cfg,p1,frames,vectors,names,manifest,index=inputs();cfg['model']['device']='mps'
 engine=QwenInference(cfg,p1['paths']['hub_cache']);assert engine.device=='mps','MPS required; no full CPU fallback'
 out=ROOT/'results/phase2/full_validation';out.mkdir(parents=True,exist_ok=True)
 snap={'inference':engine.identity,'manifest':manifest['fingerprint'],'k':8,'pool_size':7000}
 if (out/'experiment_config.json').exists():assert read_json(out/'experiment_config.json')==snap
 else:write_json(out/'experiment_config.json',snap)
 features=pd.read_csv(ROOT/'results/phase3/meta_features_validation.csv')
 write_json(out/'analysis_plan.json',{'entropy_cutpoints_bits':np.quantile(features.entropy_bits,[.25,.5,.75]).tolist(),'uses_official_test':False})
 retriever=SemanticRetriever(frames['demonstration_pool'],vectors['demonstration_pool'],True)
 cache=PredictionCache(out/'prediction_cache');journal=out/'predictions_gold_free.jsonl'
 with FileLock(str(out/'.writer.lock'),timeout=0):
  records=read_records(journal);done={(r['query_id'],r['strategy']):r for r in records}
  for i,row in frames['validation'][['example_id','text']].iterrows():
   if limit is not None and i>=limit:break
   candidates=retriever.retrieve(vectors['validation'][i],32,query_id=row.example_id,query_text=row.text)
   for s in STRATEGIES:
    demos=select_demonstrations(vectors['validation'][i],candidates,s,8,42,mmr_lambda=.5)['demonstrations']
    prompt=build_prompt(row.text,demos,names,k=8)
    identity={'query_id':row.example_id,'strategy':s,'prompt_hash':prompt.prompt_hash,'model':engine.identity,'manifest':manifest['fingerprint'],'k':8}
    pair=(row.example_id,s);r=cache.get(identity)
    if pair in done:assert r==done[pair];continue
    if r is None:
     r=engine.predict_prepared(prompt,names)
     r.update(query_id=row.example_id,strategy=s,cache_key=fingerprint(identity),actual_device=engine.device,k=8,pool_size=7000,
              candidate_ids=[x.example_id for x in candidates],demonstration_ids=prompt.demonstration_ids)
     cache.put(identity,r)
    append_record(journal,r);done[pair]=r
   if (i+1)%20==0:print(f'Validation {i+1}/1003',flush=True)
  if limit is not None:return
  assert len(done)==3009 and len(read_records(journal))==3009
  write_json(out/'sealed_predictions.json',{'count':3009,'sha256':__import__('hashlib').sha256(journal.read_bytes()).hexdigest()})
  gold=frames['validation'].set_index('example_id').label_name.to_dict();path=out/'all_predictions.jsonl'
  path.write_text(''.join(__import__('json').dumps({**r,'gold_label':gold[r['query_id']]})+'\n' for r in read_records(journal)))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--limit',type=int);a=p.parse_args();run(a.limit)
