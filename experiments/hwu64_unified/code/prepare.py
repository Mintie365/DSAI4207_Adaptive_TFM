from common import *
import inspect
from collections import Counter
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer
from threadpoolctl import threadpool_limits
import reference as ref

RAW = dict(train='011d7ee77d4d96be97539f4ca5a47599fc70d00ffd0ac399a073f6faf217c656',test='8b5d51d26d4af1a29399438b6f6a4cae844656fa914de066d6432a2bdf364afd',intents='fda0715fbd19bf013a2460ec4eb0befe67d05165e9b29442ecdc89927a3f3614')
ID_HASH = dict(demonstration_pool='b721efd38d0dae9a04f61faf41438ccec931f62b9fb4fec5d1876c4f229fa0e1',meta_training='241766c7201d5053194df68280c04fb3b4cfc80734afa182293d573c317472b6',validation='c5e7c8650dc5a969453b82c5a1e689057902f17d391894e3c74c53ec3d4ecb2f',test='a6bfeb59564a529a52db5894f9c9d53efdf179a7828b5d78646ef5bd6c32eb7f')

def prepare():
    for directory in ('config', 'logs', 'data', 'diagnostics', 'predictions', 'selectors'):
        (BASE / directory).mkdir(parents=True, exist_ok=True)
    assert not (BASE/'predictions/ledger.sqlite').exists(), "Generation already started"
    assert sha(CKPT)==CKHASH
    manifest={}
    for key,(repo,rev) in MODELS.items():
        files={str(p.relative_to(snapshot(key))):sha(p) for p in sorted(snapshot(key).rglob('*')) if p.is_file()}
        manifest[key]=dict(repository=repo,revision=rev,files=files)
        weight = CKPT if key=='tabpfn' else snapshot(key)/'model.safetensors'
        assert files[weight.name]==weight.resolve().name
    save('config/model_manifest.json',manifest)
    frames={}
    for name,h in RAW.items():
        path=BASE/f'data/raw/{name}.parquet'
        assert sha(path)==h
        frames[name]=pd.read_parquet(path)
    intents=frames['intents'].sort_values('id')
    assert intents.id.tolist()==list(range(64)) and intents.name.nunique()==64
    labels=intents.name.tolist()
    for name in ('train','test'):
        df=frames[name].rename(columns={'utterance':'text'})[['text','label']].copy()
        assert df.text.map(lambda s:isinstance(s,str) and bool(s.strip())).all()
        df['example_id']=[f'{name}_{i:06d}' for i in df.index]
        df['source_split']=name
        df['label_name']=df.label.map(dict(enumerate(labels)))
        assert not df.isna().any().any()
        frames[name]=df
    splits=ref.make_splits(frames['train'],frames['test'],42)
    assert [len(x) for x in splits.values()]==[6268,1791,895,1076]
    assert pd.concat(splits.values()).example_id.is_unique
    partitions={}
    for name,df in splits.items():
        ids=df.example_id.tolist()
        assert digest('\n'.join(ids))==ID_HASH[name]
        partitions[name]=dict(ids=ids,counts=df.label_name.value_counts().to_dict(),sha256=ID_HASH[name],n=len(ids))
        filename='demo_pool' if name=='demonstration_pool' else name
        df.to_csv(BASE/f'data/{filename}.csv',index=False)
    save('config/dataset_split_manifest.json',dict(dataset='DeepPavlov/hwu64',revision=DS,labels=labels,raw_sha256=RAW,dataset_sha256=digest(json.dumps(RAW,sort_keys=True)),partitions=partitions,split_fingerprint=digest(json.dumps(ID_HASH,sort_keys=True))))
    log('All four partition fingerprints and three official file hashes verified.')
    save('config/unified_config.json',dict(seed=42,model_manifest='model_manifest.json',dataset_split_manifest='dataset_split_manifest.json',encoder=dict(device='cpu',dtype='float32',normalized=True,max_seq_length=256,batch_size=64,dimension=384),qwen=dict(device='mps',precision='float16',attention='sdpa',generation=GEN,batch_size=1),prompt_version='hwu64-icl-v1',max_input_tokens=4096,k=8,top_n=32,mmr_lambda=.5,features=F,strategies=S,tie_priority=[S[0],S[2],S[1]],ll_tolerance=1e-6,gt_tolerance=0,lr_ll=dict(C=[.01,.1,1,10],class_weight=[None,'balanced'],outer=5,inner=4,final_cv=5,scoring='f1_macro'),lr_gt=dict(C=1,class_weight=None),lr_max_iter=2000,tabpfn_estimators=4,gt_oof_folds=5,bootstrap=dict(seed=42,replicates=5000,percentiles=[2.5,97.5]),baseline='validation accuracy',historical_test_exposure=True))
    engine=ref.PromptEngine()
    engine.labels=labels
    tokenizer=AutoTokenizer.from_pretrained(snapshot('qwen'),local_files_only=True)
    prompt=dict(version='hwu64-icl-v1',builder=inspect.getsource(engine.build_messages),inventory=labels,chat_template=tokenizer.chat_template,tokenizer_revision=MODELS['qwen'][1])
    prompt['sha256']=digest(json.dumps(prompt,sort_keys=True))
    save('config/prompt_manifest.json',prompt)
    torch.set_num_threads(6)
    encoder=SentenceTransformer(str(snapshot('encoder')),device='cpu',local_files_only=True)
    encoder.max_seq_length=256
    enc={}
    for name,df in splits.items():
        enc[name]=encoder.encode(df.text.tolist(),normalize_embeddings=True,batch_size=64,show_progress_bar=False)
        assert enc[name].shape==(len(df),384) and enc[name].dtype==np.float32
        assert np.allclose(np.linalg.norm(enc[name],axis=1),1,atol=1e-5)
        np.save(BASE/f'data/{name}_embeddings.npy',enc[name])
    log('Fresh normalized CPU embeddings verified for all 10,030 utterances.')
    pool=splits['demonstration_pool']
    ids=pool.example_id.to_numpy(str)
    norm=pool.text.map(ref.norm_text).to_numpy()
    records=pool.to_dict('records')
    pool_vec=enc['demonstration_pool']
    for name in SPLITS:
        features=[]
        with (BASE/f'data/{name}_plans.jsonl').open('w') as out, threadpool_limits(limits=1):
            for row,vec in zip(splits[name].itertuples(),enc[name],strict=True):
                sim=pool_vec@vec
                valid=np.flatnonzero((ids!=row.example_id)&(norm!=ref.norm_text(row.text)))
                top=valid[np.lexsort((ids[valid],-sim[valid]))[:32]]
                candidates=[dict(example_id=ids[i],text=records[i]['text'],label=records[i]['label_name'],label_id=records[i]['label'],similarity=float(sim[i]),pool_index=int(i)) for i in top]
                fs=ref.query_features(candidates)
                counts=np.array(list(Counter(x['label'] for x in candidates).values()))/32
                assert np.allclose(list(fs.values()),[sim[top[0]],sim[top].mean(),-(counts*np.log2(counts)).sum(),max(counts)])
                features.append(dict(query_id=row.example_id,**fs))
                choices={}
                for s in S:
                    ds=ref.choose_demos(s,candidates,pool_vec,8,.5)
                    choices[s]=[x['example_id'] for x in ds]
                    assert len(set(choices[s]))==8 and ds==sorted(ds,key=lambda x:(-x['similarity'],x['example_id']))
                print(json.dumps(dict(query_id=row.example_id,text=row.text,candidate_ids=ids[top].tolist(),similarities=sim[top].tolist(),demos=choices)),file=out)
        pd.DataFrame(features).to_csv(BASE/f'data/{name}_features.csv',index=False)
        log(f'{name}: verified {len(features)} four-feature rows and shared candidate pools.')
if __name__=='__main__':
    prepare()
