"""Original Phase 1–3 inputs only. Prior final folder supplies Similar predictions only."""
import os,sys,json,hashlib,time,tempfile,resource,platform
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
PHASE3=ROOT/'results/phase3'
SIMILAR_SOURCE=ROOT/'resources/similar_test'
OUT=HERE/'results';CACHE=HERE/'cache';MODELS=HERE/'models'
sys.dont_write_bytecode=True;sys.path.insert(0,str(ROOT))
for p in (OUT,CACHE,MODELS,HERE/'logs',CACHE/'tmp'):p.mkdir(exist_ok=True,parents=True)
os.environ['MPLCONFIGDIR']=str(CACHE/'matplotlib');os.environ['TABPFN_MODEL_CACHE_DIR']=str(CACHE/'tabpfn')
os.environ['TMPDIR']=str(CACHE/'tmp');tempfile.tempdir=str(CACHE/'tmp')
import numpy as np,pandas as pd
from src.utils import fingerprint,read_json,write_json
from src.embeddings import load_cache
from src.meta_features import FEATURES,STRATEGIES,feature_vector
from src.retrieval import SemanticRetriever
from src.selection import select_demonstrations
from src.prompting import build_prompt
from src.label_parsing import parse_intent
QUERY_COLUMNS=['example_id','text','source_split','partition']
NEW_STRATEGIES=('diverse','balanced')
METHODS=('always_similar','always_diverse','always_balanced','logistic_regression','tabpfn_v2','oracle_retrospective')
PAIRS=[('tabpfn_v2','always_similar'),('logistic_regression','always_similar'),('tabpfn_v2','logistic_regression'),
       ('always_diverse','always_similar'),('always_balanced','always_similar'),('always_diverse','always_balanced'),('oracle_retrospective','always_similar')]
CONFIG={'seed':42,'demo_pool':7000,'meta_training':2000,'validation':1003,'test':3080,'k':8,'top_n':32,'mmr_lambda':.5,
    'features':FEATURES,'meta_target':'original likelihood argmax; class 0/1/2 = S/D/B; original tie rules',
    'model_source':'results/phase3/models','retrain':False,'tune':False,'calibrate':False,'four_shot_inputs_used':False,
    'new_qwen_strategies':STRATEGIES,'similar_generation_allowed':True,'similar_predictions_reused':'optional verified resource',
    'bootstrap_replicates':5000,'confidence':.95,'paired_comparisons':PAIRS,'primary_pair':['tabpfn_v2','always_similar'],
    'test_previously_evaluated':True,'test_gold':'evaluation only after predictions/strategies sealed',
    'oracle':'8-shot S/D/B retrospective upper bound; not deployable',
    'oracle_witness':'correct S, then correct B, then correct D; otherwise S; evaluation only'}

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def records(path):return [json.loads(s) for s in Path(path).read_text().splitlines() if s]

def protected():
    files=[]
    for folder in ('src','tests','configs','scripts','data','results','resources','reference'):
        files.extend(p for p in (ROOT/folder).rglob('*') if p.is_file() and HERE not in p.parents)
    files.extend(p for p in ROOT.iterdir() if p.is_file())
    return {str(p.relative_to(ROOT)):sha(p) for p in sorted(set(files))}

def verify_originals():
    before=read_json(OUT/'dependency_hashes.json');after=protected()
    changed=[p for p,h in before.items() if after.get(p)!=h];added=sorted(set(after)-set(before))
    assert not changed and not added,{'changed':changed,'added':added}
    return len(before)

def labels():
    m=read_json(ROOT/'data/splits/label_mapping.json');return [m['id_to_label'][str(i)] for i in range(77)]

def queries():
    q=pd.read_csv(ROOT/'data/splits/test.csv',usecols=QUERY_COLUMNS,keep_default_na=False)
    assert len(q)==3080 and q.example_id.tolist()==[f'test_{i:06d}' for i in range(3080)]
    assert set(q)==set(QUERY_COLUMNS) and q.source_split.eq('test').all() and q.partition.eq('test').all()
    return q

def inputs():
    q=queries();index=read_json(ROOT/'data/embeddings/index.json');manifest=read_json(ROOT/'data/splits/split_manifest.json')
    assert index['dataset_manifest']==manifest['fingerprint'] and fingerprint({k:v for k,v in manifest.items() if k!='fingerprint'})==manifest['fingerprint']
    assert manifest['splits']['demonstration_pool']['count']==7000 and manifest['splits']['meta_training']['count']==2000
    phase3=read_json(PHASE3/'experiment_config.json')
    assert phase3['manifest']==manifest['fingerprint'] and phase3['phase2']['k']==8 and phase3['phase3']['features']==FEATURES
    assert index['resolved_revision']=='1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
    pool=pd.read_csv(ROOT/'data/splits/demonstration_pool.csv',keep_default_na=False)
    from src.prepare_data import frame_fingerprint
    assert len(pool)==7000 and pool.partition.eq('demonstration_pool').all() and pool.source_split.eq('train').all()
    assert frame_fingerprint(pool)==manifest['splits']['demonstration_pool']['fingerprint']
    arrays={}
    for split,frame in (('test',q),('demonstration_pool',pool)):
        key=index['keys'][split];m=read_json(ROOT/'data/embeddings'/f'{split}-{key}.json')
        assert m['identity']['encoder']==index['encoder'] and m['identity']['dataset_manifest']==manifest['fingerprint']
        assert m['identity']['resolved_model_revision']==index['resolved_revision'] and m['identity']['data_fingerprint']==manifest['splits'][split]['fingerprint']
        arrays[split]=load_cache(ROOT/'data/embeddings',key,m['identity'],frame)
    names=labels();assert len(set(names))==77 and pool.label_name.eq(pool.label.map(dict(enumerate(names)))).all()
    for split in ('demonstration_pool','meta_training','validation'):
        ids=pd.read_csv(ROOT/'data/splits'/f'{split}.csv',usecols=['example_id']).example_id
        assert not set(q.example_id)&set(ids)
    return q,arrays['test'],pool,arrays['demonstration_pool'],names,SemanticRetriever(pool,arrays['demonstration_pool'],True)

def core_hashes():
    return {**{n:sha(HERE/n) for n in ('common.py','prepare_features.py','predict_selectors.py','qwen_predictions.py')},
        **{'src/'+n:sha(ROOT/'src'/n) for n in ('meta_features.py','retrieval.py','selection.py','prompting.py','label_parsing.py','llm_inference.py')}}

def frozen():
    p=read_json(HERE/'frozen_protocol.json');assert fingerprint(p['configuration'])==fingerprint(CONFIG) and p['core_hashes']==core_hashes()
    assert sha(ROOT/'data/splits/test.csv')==p['test_file_sha256']
    for name,h in p['model_hashes'].items():assert sha(MODELS/name)==h and sha(PHASE3/'models'/name)==h
    assert sha(HERE/'qwen_config.json')==p['qwen_config_sha256']
    return p

def memory(mps=False):
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result={'process_peak_rss_bytes':int(peak if platform.system()=='Darwin' else peak*1024)}
    if mps:
        import torch
        result['mps_current_allocated_bytes']=torch.mps.current_allocated_memory()
    return result
