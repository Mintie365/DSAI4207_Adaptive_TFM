"""One durable, content-addressed ledger for all fixed predictions in this run."""
from common import *
import sqlite3
import sys
from collections import Counter
import fcntl
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig
from reference import PromptEngine, choose_likelihood_target

def connect():
    db=sqlite3.connect(BASE/'predictions/ledger.sqlite')
    db.executescript("""
    CREATE TABLE IF NOT EXISTS identity(id TEXT PRIMARY KEY);
    CREATE TABLE IF NOT EXISTS greedy(hash TEXT PRIMARY KEY, raw TEXT, tokens TEXT, parsed TEXT, invalid INTEGER, length INTEGER);
    CREATE TABLE IF NOT EXISTS scores(hash TEXT, gold TEXT, score REAL, n INTEGER, PRIMARY KEY(hash,gold));
    CREATE TABLE IF NOT EXISTS queries(split TEXT, id TEXT, strategy TEXT, hash TEXT, demos TEXT, PRIMARY KEY(split,id,strategy));
    """)
    files=[p for p in (BASE/'config').glob('*.json')]+[BASE/'code'/f for f in ['generate.py','reference.py','common.py']]+[BASE/'data'/f'{s}_plans.jsonl' for s in SPLITS]
    key=digest(json.dumps({str(p.relative_to(BASE)):sha(p) for p in files},sort_keys=True))
    if db.execute('SELECT count(*) FROM identity').fetchone()[0]:
        assert db.execute('SELECT id FROM identity').fetchone()[0]==key
    else:
        db.execute('INSERT INTO identity VALUES (?)',(key,))
        db.commit()
    return db

def run(mode):
    assert mode in ['smoke','full']
    assert torch.backends.mps.is_available() and os.getenv('PYTORCH_ENABLE_MPS_FALLBACK','0')=='0'
    torch.manual_seed(42)
    torch.set_num_threads(6)
    manifest=read('config/dataset_split_manifest.json')
    if mode=='full':
        assert read('diagnostics/smoke.json')['passed']
    db=connect()
    e=PromptEngine()
    e.labels=manifest['labels']
    e.cfg={'max_input_tokens':4096}
    e.device='mps'
    e.tokenizer=AutoTokenizer.from_pretrained(snapshot('qwen'),local_files_only=True)
    e.model=AutoModelForCausalLM.from_pretrained(snapshot('qwen'),local_files_only=True,dtype=torch.float16,attn_implementation='sdpa').to('mps').eval().requires_grad_(False)
    assert all(p.dtype==torch.float16 and p.device.type=='mps' and not p.requires_grad for p in e.model.parameters())
    config=GenerationConfig(**GEN)
    assert e.tokenizer.eos_token_id==GEN['eos_token_id'] and e.tokenizer.pad_token_id==GEN['pad_token_id']
    pool=pd.read_csv(BASE/'data/demo_pool.csv',keep_default_na=False).set_index('example_id').to_dict('index')
    for split in SPLITS if mode=='full' else SPLITS[:1]:
        frame=pd.read_csv(BASE/f'data/{split}.csv',keep_default_na=False).set_index('example_id')
        plans=[json.loads(x) for x in (BASE/f'data/{split}_plans.jsonl').read_text().splitlines()]
        if mode=='smoke':
            plans=plans[:20]
        output=[]
        ll=[]
        for i,p in enumerate(plans):
            q=p['query_id']
            gold=frame.at[q,'label_name']
            scores={}
            for s in S:
                selected=p['demos'][s]
                sim=dict(zip(p['candidate_ids'],p['similarities'],strict=True))
                ds=[dict(example_id=d,label=pool[d]['label_name'],text=pool[d]['text'],similarity=sim[d]) for d in selected]
                rendered=e.tokenizer.apply_chat_template(e.build_messages(p['text'],ds),tokenize=False,add_generation_prompt=True)
                h=digest(rendered)
                cached=db.execute('SELECT raw,tokens,parsed,invalid,length FROM greedy WHERE hash=?',(h,)).fetchone()
                if cached is None:
                    inputs=e.tokenizer(rendered,return_tensors='pt',add_special_tokens=False,truncation=False,padding=False).to('mps')
                    n=inputs.input_ids.shape[1]
                    if n>4096:
                        raise ValueError(f'Input overflow {q} {s}: {n}')
                    with torch.inference_mode():
                        ids=e.model.generate(**inputs,generation_config=config)[0,n:].tolist()
                    raw=e.tokenizer.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)
                    pred,ok=e.parse_label(raw)
                    cached=(raw,json.dumps(ids),pred,int(not ok),n)
                    db.execute('INSERT INTO greedy VALUES (?,?,?,?,?,?)',(h,*cached))
                raw,tokens,pred,invalid,n=cached
                if split=='meta_training':
                    item=db.execute('SELECT score,n FROM scores WHERE hash=? AND gold=?',(h,gold)).fetchone()
                    if item is None:
                        info=e.score_label(p['text'],ds,gold)
                        assert info['prompt_hash']==h and info['prompt_tokens']==n and not info['includes_eos']
                        item=(info['mean_log_likelihood'],info['label_token_count'])
                        db.execute('INSERT INTO scores VALUES (?,?,?,?)',(h,gold,*item))
                    scores[s]=item[0]
                db.execute('INSERT OR IGNORE INTO queries VALUES (?,?,?,?,?)',(split,q,s,h,json.dumps(selected)))
                assert db.execute('SELECT hash,demos FROM queries WHERE split=? AND id=? AND strategy=?',(split,q,s)).fetchone()==(h,json.dumps(selected))
                db.commit()
                output.append(dict(query_id=q,strategy=s,demo_ids=json.dumps(selected),prompt_hash=h,prompt_tokens=n,raw_output=raw,output_token_ids=tokens,parsed_intent=pred,gold_intent=gold,correct=int(not invalid and pred==gold),invalid=invalid))
            if scores:
                target,margin,ties=choose_likelihood_target([scores[s] for s in S])
                ll.append(dict(query_id=q,**{f'll_{s}':v for s,v in scores.items()},ll_target=target,top_two_margin=margin,tie_count=ties))
            if (i+1)%100==0:
                log(f'{split} {i+1}/{len(plans)} complete')
        fixed=pd.DataFrame(output)
        assert len(fixed)==3*len(plans) and not fixed.duplicated(['query_id','strategy']).any()
        if mode=='smoke':
            assert len(ll)==20 and len(fixed)==60 and fixed.prompt_tokens.max()<=4096
            assert fixed.prompt_hash.str.len().eq(64).all() and fixed.apply(lambda r:e.parse_label(r.raw_output)==(r.parsed_intent,not r.invalid),axis=1).all()
            gt=fixed.pivot(index='query_id',columns='strategy',values='correct')[list(S)].add_prefix('correct_')
            summary=pd.DataFrame(ll).set_index('query_id').join(gt)
            summary['pattern']=gt.astype(str).agg(''.join,axis=1)
            assert set(gt.to_numpy().ravel())<={0,1} and np.isfinite(summary[[f'll_{s}' for s in S]]).all().all()
            fixed.to_csv(BASE/'diagnostics/smoke_predictions.csv',index=False)
            summary.to_csv(BASE/'diagnostics/smoke_targets.csv')
            save('diagnostics/smoke.json',dict(passed=True,n=20,records=60,device='mps',invalid=int(fixed.invalid.sum()),min_tokens=int(fixed.prompt_tokens.min()),max_tokens=int(fixed.prompt_tokens.max()),patterns=summary.pattern.value_counts().to_dict(),ledger_identity=db.execute('SELECT id FROM identity').fetchone()[0]))
            log(f'Smoke passed: {summary.head(3).to_string()}')
        else:
            fixed.to_csv(BASE/f'predictions/{split}_fixed_predictions.csv',index=False)
            if ll:
                pd.DataFrame(ll).to_csv(BASE/'data/meta_training_ll_labels.csv',index=False)
    db.close()

if __name__=='__main__':
    with (BASE/'logs/generation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(sys.argv[1])
