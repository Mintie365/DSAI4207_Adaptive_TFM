"""Offline portable-package integration; never download weights or run real Qwen."""
import ast,sys,json,hashlib,zipfile,importlib.util
from pathlib import Path
import numpy as np,pandas as pd,pytest,yaml
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'experiments/banking77_8shot_final_test'))
from evaluation_metrics import numeric_metrics,confusion_counts,oracle_choices,paired_bootstrap

def test_configuration_and_portable_fit_state():
 p1=yaml.safe_load((ROOT/'configs/phase1.yaml').read_text());p2=yaml.safe_load((ROOT/'configs/phase2.yaml').read_text());p3=yaml.safe_load((ROOT/'configs/phase3.yaml').read_text())
 assert p1['dataset']['sizes']=={'demonstration_pool':7000,'meta_training':2000,'validation':1003}
 assert p1['selection']['k']==p2['k']==8 and p1['retrieval']['candidate_pool_size']==32
 assert p1['seed']==p2['seed']==p3['seed']==42 and len(p3['features'])==4
 assert all(not Path(p).is_absolute() for p in p1['paths'].values())
 if not (ROOT/'results/phase3/models/tabpfn_v2.tabpfn_fit').exists():
  pytest.skip('Run Banking77 LL training to validate its saved fit state.')
 with zipfile.ZipFile(ROOT/'results/phase3/models/tabpfn_v2.tabpfn_fit') as z:
  params=json.loads(z.read('init_params.json'));assert not Path(params['model_path']).is_absolute()
  assert params['n_estimators']==4 and params['random_state']==42
 a=np.load(ROOT/'results/phase3/models/tabpfn_v2_fit_context.npz',allow_pickle=False)
 assert a['X'].shape==(2000,4) and a['y'].shape==(2000,)

def test_export_is_self_contained_and_no_test_fitting():
 for p in (ROOT/'experiments/banking77_8shot_final_test').glob('*.py'):
  tree=ast.parse(p.read_text());calls=[n.func.attr for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)]
  assert not {'fit','fit_transform','partial_fit'}&set(calls)
  assert ('/'+'Users'+'/') not in p.read_text()
 from common import CONFIG,QUERY_COLUMNS
 assert CONFIG['k']==8 and CONFIG['meta_training']==2000 and len(CONFIG['features'])==4
 assert not {'label','label_name'}&set(QUERY_COLUMNS)

def test_final_metrics_invalid_oracle_and_paired_sampling():
 from sklearn.metrics import f1_score
 y=np.array([0,1,1,2]);p=np.array([0,1,77,0]);m=numeric_metrics(y,p)
 assert m['accuracy']==.5 and m['invalid_count']==1
 assert m['macro_f1']==pytest.approx(f1_score(y,p,labels=np.arange(77),average='macro',zero_division=0))
 a,invalid,extended=confusion_counts(y,p);assert a.sum()+invalid.sum()==extended.sum()==4
 np.testing.assert_array_equal(oracle_choices([[1,1,1],[0,1,1],[0,1,0],[0,0,0]]),[0,2,1,0])
 x,z=paired_bootstrap(y,np.column_stack([p,p]),replicates=17,seed=42)
 np.testing.assert_array_equal(x[:,0],x[:,1]);np.testing.assert_array_equal(z[:,0],z[:,1])

def load_script(name):
 spec=importlib.util.spec_from_file_location(name,ROOT/'scripts'/f'{name}.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

@pytest.mark.parametrize('reuse_similar,expected_calls',[(True,2),(False,3)])
def test_final_inference_cache_resume_and_optional_similar(tmp_path,monkeypatch,reuse_similar,expected_calls):
 import qwen_predictions as m
 import src.llm_inference as llm
 from src.utils import write_json,read_json
 from src.prompting import build_prompt
 from tests.test_phase2_prompting import OFFICIAL_LABELS,demo_fixture
 home=tmp_path/'final_test';out=home/'results';cache=home/'cache'
 out.mkdir(parents=True);cache.mkdir()
 demos=demo_fixture();prompts={s:build_prompt('query',demos,OFFICIAL_LABELS,k=8) for s in m.STRATEGIES}
 plan={'query_id':'test_000000','candidate_ids':[str(i) for i in range(32)],'pool_hash':'pool',
       'demonstrations':{s:demos for s in m.STRATEGIES},'prompt_hashes':{s:p.prompt_hash for s,p in prompts.items()}}
 write_json(cache/'plans.json',[plan]);write_json(out/'feature_manifest.json',{'plans_sha256':m.sha(cache/'plans.json')})
 write_json(home/'qwen_config.json',{});write_json(home/'frozen_protocol.json',{'frozen':True})
 class Fake:
  device='mps';identity={'mock':'fixed'};calls=0
  def __init__(self,*a):pass
  def _synchronize(self):pass
  def predict_prepared(self,prompt,names):
   Fake.calls+=1
   return {'raw_output':names[0],'valid':True,'predicted_label':names[0],'prompt_hash':prompt.prompt_hash}
 monkeypatch.setattr(llm,'QwenInference',Fake)
 for name,value in [('HERE',home),('ROOT',tmp_path),('OUT',out),('CACHE',cache)]:monkeypatch.setattr(m,name,value)
 monkeypatch.setattr(m,'frozen',lambda:{'qwen_reference':Fake.identity,'similar_source_sha256':'hash' if reuse_similar else None})
 monkeypatch.setattr(m,'queries',lambda:pd.DataFrame([{'example_id':'test_000000','text':'query'}]))
 monkeypatch.setattr(m,'labels',lambda:OFFICIAL_LABELS);monkeypatch.setattr(m,'memory',lambda *a:{})
 m.infer(limit=1);before=(out/'generated_predictions.jsonl').read_bytes();m.infer(limit=1)
 assert Fake.calls==expected_calls and (out/'generated_predictions.jsonl').read_bytes()==before
 rows=[json.loads(x) for x in before.decode().splitlines()]
 assert all(not {'gold','gold_label','label_name','target_label'}&set(r) for r in rows)
 assert {r['strategy'] for r in rows}==({'diverse','balanced'} if reuse_similar else set(m.STRATEGIES))

def test_portable_validation_resumes_without_model_calls(tmp_path,monkeypatch):
 m=load_script('validation');import src.llm_inference as llm
 from src.utils import read_json
 from tests.conftest import make_frame
 from tests.test_phase2_prompting import OFFICIAL_LABELS
 out=tmp_path/'results/phase3';out.mkdir(parents=True)
 pd.DataFrame({'entropy_bits':[.5]}).to_csv(out/'meta_features_validation.csv',index=False)
 rng=np.random.default_rng(42);pool=make_frame(48,3,partition='demonstration_pool');q=make_frame(1,3,partition='validation')
 for frame in [pool,q]:frame['label_name']=frame.label.map(dict(enumerate(OFFICIAL_LABELS)))
 vectors={'demonstration_pool':rng.normal(size=(48,4)),'validation':rng.normal(size=(1,4))}
 class Fake:
  device='mps';identity={'mock':True};calls=0
  def __init__(self,*a):pass
  def predict_prepared(self,prompt,names):
   Fake.calls+=1;return {'prompt_hash':prompt.prompt_hash,'raw_output':names[0],'predicted_label':names[0],'valid':True}
 monkeypatch.setattr(llm,'QwenInference',Fake);monkeypatch.setattr(m,'prepare',lambda:None);monkeypatch.setattr(m,'ROOT',tmp_path)
 monkeypatch.setattr(m,'inputs',lambda:({'model':{}},{'paths':{'hub_cache':'unused'}},{'demonstration_pool':pool,'validation':q},vectors,OFFICIAL_LABELS,{'fingerprint':'mock'},{}))
 m.run(limit=1);journal=tmp_path/'results/phase2/full_validation/predictions_gold_free.jsonl';before=journal.read_bytes();m.run(limit=1)
 assert Fake.calls==3 and journal.read_bytes()==before
 assert 'gold_label' not in before.decode()
