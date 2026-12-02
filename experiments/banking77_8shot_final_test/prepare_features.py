"""Portable artifact preparation; original feature/retrieval/selection functions."""
from common import *

def prepare():
 import shutil,yaml
 required=['logistic_regression.joblib','tabpfn_v2.tabpfn_fit','tabpfn_v2_fit_context.npz']
 missing=[n for n in required if not (PHASE3/'models'/n).exists()]
 if missing:raise FileNotFoundError('Missing fitted original models: '+str(missing)+'. Restore supplied artifacts or run documented original training; no automatic replacement.')
 if not (OUT/'dependency_hashes.json').exists():write_json(OUT/'dependency_hashes.json',protected())
 for name in required:
  dest=MODELS/name
  if not dest.exists():shutil.copy2(PHASE3/'models'/name,dest)
  assert sha(dest)==sha(PHASE3/'models'/name)
 context=np.load(MODELS/'tabpfn_v2_fit_context.npz',allow_pickle=False);target=pd.read_csv(PHASE3/'meta_training_dataset.csv')
 assert context['X'].shape==(2000,4) and context['y'].shape==(2000,) and len(target)==2000
 np.testing.assert_allclose(context['X'],target[FEATURES].to_numpy(),atol=1e-12,rtol=0)
 np.testing.assert_array_equal(context['y'],target.target_class.to_numpy(int))
 for method in ('logistic_regression','tabpfn_v2'):
  m=read_json(PHASE3/'models'/f'{method}_metadata.json');assert m['n_training']==2000 and m['features']==FEATURES
 cfg=yaml.safe_load((ROOT/'configs/phase2.yaml').read_text());assert cfg['k']==8
 cfg['model']['device']='mps';write_json(HERE/'qwen_config.json',cfg)
 cp=read_json(ROOT/'configs/tabpfn_checkpoint.json');assert sha(ROOT/cp['path'])==cp['sha256'];write_json(HERE/'tabpfn_checkpoint.json',cp)
 source=SIMILAR_SOURCE/'results/historical_predictions.jsonl'
 protocol={'configuration':CONFIG,'core_hashes':core_hashes(),'model_hashes':{n:sha(MODELS/n) for n in required},
  'test_file_sha256':sha(ROOT/'data/splits/test.csv'),'qwen_config_sha256':sha(HERE/'qwen_config.json'),
  'qwen_reference':read_json(ROOT/'results/phase2/full_validation/experiment_config.json')['inference'],
  'tabpfn_checkpoint':cp,'similar_source':str(source.relative_to(ROOT)),
  'similar_source_sha256':sha(source) if source.exists() else None,'frozen_before_new_inference':True}
 path=HERE/'frozen_protocol.json'
 if path.exists():assert read_json(path)==json.loads(json.dumps(protocol)),'Frozen protocol changed; restore configuration, do not tune on Test'
 else:write_json(path,protocol)
 frozen();print('Original 7000/2000/k8 model/configuration frozen; optional Similar source:',bool(protocol['similar_source_sha256']),flush=True)

def features_and_reuse():
 import shutil
 protocol=frozen();q,v,pool,pv,names,retriever=inputs();source=SIMILAR_SOURCE/'results/historical_predictions.jsonl'
 old=records(source) if protocol['similar_source_sha256'] else [];previous={r['query_id']:r for r in old}
 if old:assert len(old)==len(previous)==3080 and set(previous)==set(q.example_id)
 newcache=CACHE/'reused_similar';newcache.mkdir(exist_ok=True);plans=[];rows=[];pool_hash=fingerprint(pool.example_id.tolist())
 for i,row in q.iterrows():
  neighbors=retriever.retrieve(v[i],32,query_id=row.example_id,query_text=row.text)
  rows.append({'query_id':row.example_id,**feature_vector(neighbors)})
  demos={s:select_demonstrations(v[i],neighbors,s,8,42,mmr_lambda=.5)['demonstrations'] for s in STRATEGIES}
  prompts={s:build_prompt(row.text,demos[s],names,k=8) for s in STRATEGIES}
  if old:
   r=previous[row.example_id];raw=SIMILAR_SOURCE/'cache/historical_predictions'/f"{r['cache_key']}.json";payload=read_json(raw)
   assert payload['prediction']==r and fingerprint(payload['prediction'])==payload['prediction_sha256']
   assert fingerprint(payload['identity'])==payload['key']==r['cache_key']
   assert payload['identity']['model']==protocol['qwen_reference'] and payload['identity']['pool_hash']==pool_hash
   assert r['strategy']=='similar' and r['k']==8 and r['pool_size']==7000 and r['actual_device']=='mps'
   assert r['candidate_ids']==[d.example_id for d in neighbors] and r['demonstration_ids']==prompts['similar'].demonstration_ids
   assert r['prompt_hash']==prompts['similar'].prompt_hash
   parsed=parse_intent(r['raw_output'],names);assert (parsed['valid'],parsed['predicted_label'])==(r['valid'],r['predicted_label'])
   shutil.copy2(raw,newcache/raw.name)
  plans.append({'query_id':row.example_id,'candidate_ids':[d.example_id for d in neighbors],'pool_hash':pool_hash,
    'demonstrations':demos,'prompt_hashes':{s:p.prompt_hash for s,p in prompts.items()}})
 if old:
  shutil.copy2(source,OUT/'similar_reused.jsonl');assert sha(OUT/'similar_reused.jsonl')==protocol['similar_source_sha256']
 data=pd.DataFrame(rows);assert list(data)==['query_id']+FEATURES and len(data)==3080
 data.to_csv(OUT/'test_features.csv',index=False);write_json(CACHE/'plans.json',plans)
 write_json(OUT/'feature_manifest.json',{'query_ids':q.example_id.tolist(),'features':FEATURES,'dimensions':4,
  'features_sha256':sha(OUT/'test_features.csv'),'plans_sha256':sha(CACHE/'plans.json'),'pool_size':7000,'k':8,
  'test_gold_used':False,'similar_predictions_reused':len(old)})
 print('3080 four-dimensional features/plans saved; reused Similar:',len(old),flush=True)
