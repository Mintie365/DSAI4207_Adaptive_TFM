"""Same frozen greedy predictions; optional original Similar reuse, local resumable cache."""
from common import *
from src.experiment_cache import PredictionCache,read_records,append_record
from filelock import FileLock

def identity(plan,strategy,model):
 if strategy not in STRATEGIES:raise ValueError('Only original S/D/B strategies are supported')
 return {'query_id':plan['query_id'],'strategy':strategy,'prompt_hash':plan['prompt_hashes'][strategy],
  'pool_size':7000,'k':8,'pool_hash':plan['pool_hash'],'model':model,'protocol':fingerprint(read_json(HERE/'frozen_protocol.json')),
  'operation':'original-eight-shot-frozen-greedy'}

def infer(limit=None,smoke=False):
 from src.llm_inference import QwenInference
 protocol=frozen();engine=QwenInference(read_json(HERE/'qwen_config.json'),str(ROOT/'data/hub_cache'))
 assert engine.device=='mps' and engine.identity==protocol['qwen_reference'];write_json(OUT/'qwen_identity.json',engine.identity)
 q=queries();names=labels();plans={p['query_id']:p for p in read_json(CACHE/'plans.json')}
 assert sha(CACHE/'plans.json')==read_json(OUT/'feature_manifest.json')['plans_sha256']
 strategies=NEW_STRATEGIES if protocol['similar_source_sha256'] else STRATEGIES
 cache=PredictionCache(CACHE/'new_predictions');journal=OUT/'generated_predictions.jsonl';new_count=0;started=time.perf_counter()
 with FileLock(str(HERE/'.inference.lock'),timeout=0):
  done={r['cache_key'] for r in read_records(journal)}
  for i,row in q.iterrows():
   if limit is not None and i>=limit:break
   plan=plans[row.example_id]
   for strategy in strategies:
    prompt=build_prompt(row.text,plan['demonstrations'][strategy],names,k=8);ident=identity(plan,strategy,engine.identity);key=fingerprint(ident)
    assert prompt.prompt_hash==plan['prompt_hashes'][strategy]
    if key in done:assert cache.get(ident) is not None;continue
    result=cache.get(ident)
    if result is None:
     engine._synchronize();t=time.perf_counter();result=engine.predict_prepared(prompt,names);engine._synchronize()
     result.update(runtime_seconds=time.perf_counter()-t,query_id=row.example_id,strategy=strategy,cache_key=key,
      actual_device='mps',k=8,pool_size=7000,candidate_ids=plan['candidate_ids'],demonstration_ids=prompt.demonstration_ids)
     assert cache.put(ident,result)==key;new_count+=1
    append_record(journal,result);done.add(key)
   if (i+1)%20==0:print(f'8-shot {strategies}: {i+1}/3080 queries; MPS',flush=True)
  if smoke:
   first=q.iloc[0];plan=plans[first.example_id]
   repeat=engine.predict_prepared(build_prompt(first.text,plan['demonstrations']['diverse'],names,k=8),names)
   initial=next(r for r in read_records(journal) if r['query_id']==first.example_id and r['strategy']=='diverse')
   assert repeat['raw_output']==initial['raw_output']
   write_json(OUT/'smoke.json',{'passed':True,'n_queries':limit,'device':'mps','repeat_diverse_raw_matches':True})
 write_json(OUT/f'{"smoke" if smoke else "full"}_inference_session.json',{'new_predictions':new_count,'actual_device':'mps',
  'wall_seconds_excluding_model_load':time.perf_counter()-started,'memory':memory(True),'similar_reused':bool(protocol['similar_source_sha256'])})

def seal():
 protocol=frozen();q=queries();text=q.set_index('example_id').text.to_dict();ids=set(q.example_id);names=labels()
 plans={p['query_id']:p for p in read_json(CACHE/'plans.json')};meta=read_json(OUT/'feature_manifest.json')
 assert sha(CACHE/'plans.json')==meta['plans_sha256'];generated=read_records(OUT/'generated_predictions.jsonl')
 if protocol['similar_source_sha256']:
  old=records(OUT/'similar_reused.jsonl');assert len(generated)==6160 and sha(OUT/'similar_reused.jsonl')==protocol['similar_source_sha256']
 else:old=[];assert len(generated)==9240
 cache=PredictionCache(CACHE/'new_predictions');seen=set()
 for r in old+generated:
  pair=(r['query_id'],r['strategy']);assert pair not in seen;seen.add(pair);plan=plans[r['query_id']]
  prompt=build_prompt(text[r['query_id']],plan['demonstrations'][r['strategy']],names,k=8)
  assert r['k']==8 and r['pool_size']==7000 and r['actual_device']=='mps'
  assert r['prompt_hash']==prompt.prompt_hash and r['demonstration_ids']==prompt.demonstration_ids and r['candidate_ids']==plan['candidate_ids']
  assert len(set(r['demonstration_ids']))==8 and len(set(r['candidate_ids']))==32
  parsed=parse_intent(r['raw_output'],names);assert (parsed['valid'],parsed['predicted_label'])==(r['valid'],r['predicted_label'])
  assert not {'gold','gold_label','label_name','target_label'}&set(r)
  if r['strategy']!='similar' or not old:assert r==cache.get(identity(plan,r['strategy'],protocol['qwen_reference']))
  else:
   payload=read_json(CACHE/'reused_similar'/f"{r['cache_key']}.json");assert payload['prediction']==r and fingerprint(r)==payload['prediction_sha256']
 assert seen=={(q,s) for q in ids for s in STRATEGIES}
 # Preserve original report input schema for both freshly generated and restored Similar.
 if not old:(OUT/'similar_reused.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in generated if r['strategy']=='similar'))
 (OUT/'new_predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in generated if r['strategy']!='similar'))
 hashes={name:sha(OUT/name) for name in ('new_predictions.jsonl','similar_reused.jsonl')}
 checks=read_json(OUT/'selector_identity_checks.json')
 for method in ('logistic_regression','tabpfn_v2'):
  p=OUT/f'{method}_test.csv';table=pd.read_csv(p)
  assert len(table)==3080 and table.query_id.is_unique and set(table.query_id)==ids
  assert sha(p)==checks[method]['test_predictions_sha256'] and not checks[method]['retrained'] and checks[method]['source_training_rows']==2000
  assert table.strategy.eq(table.strategy_class.map(dict(enumerate(STRATEGIES)))).all();hashes[p.name]=sha(p)
 write_json(OUT/'sealed_predictions.json',{'complete':True,'test_queries':3080,'new_diverse_balanced':6160,'similar_reused':len(old),
  'new_similar_generations':3080-len(old),'file_hashes':hashes,'protocol_hash':fingerprint(protocol),'sealed_before_new_evaluation':True})
 print('All 9240 k8 predictions/selector decisions sealed without Test gold',flush=True)
