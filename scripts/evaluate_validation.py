"""Original adaptive join, paired bootstrap and McNemar; no parameter selection."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd,joblib
from src.utils import ROOT,read_json,write_json
from src.meta_features import FEATURES,STRATEGIES,config
from src.adaptive_evaluation import evaluate_strategy_choices
from src.strategy_analysis import bootstrap_means,exact_mcnemar
from src.experiment_cache import read_records

def main():
 import torch
 from tabpfn import TabPFNClassifier
 assert torch.backends.mps.is_available(),'MPS required; no full CPU fallback'
 root=ROOT/'results/phase3';source=ROOT/'results/phase2/full_validation';out=root/'analysis';out.mkdir(exist_ok=True)
 records=read_records(source/'all_predictions.jsonl');assert len(records)==3009
 mapping=read_json(ROOT/'data/splits/label_mapping.json');labels=[mapping['id_to_label'][str(i)] for i in range(77)]
 data=pd.read_csv(root/'meta_features_validation.csv').sort_values('query_id');ids=data.query_id.tolist();X=data[FEATURES].to_numpy()
 choices={f'always_{s}':np.full(1003,i,int) for i,s in enumerate(STRATEGIES)}
 for method in ('logistic_regression','tabpfn_v2'):
  if method=='logistic_regression':model=joblib.load(root/'models/logistic_regression.joblib').model
  else:
   torch.manual_seed(42);model=TabPFNClassifier.load_from_fit_state(root/'models/tabpfn_v2.tabpfn_fit',device='mps')
  proba=model.predict_proba(X);c=model.classes_[proba.argmax(1)].astype(int)
  previous=pd.read_csv(root/'predictions'/f'{method}_validation.csv').set_index('query_id').loc[ids]
  np.testing.assert_array_equal(c,previous.strategy_class.to_numpy(int))
  np.testing.assert_allclose(proba,previous[[f'probability_class_{i}' for i in model.classes_]].to_numpy(),rtol=1e-5,atol=1e-6)
  choices[method]=c;del model;torch.mps.empty_cache()
 rows=[];correct={}
 for method,action in choices.items():
  measured,hit,sim,oracle=evaluate_strategy_choices(ids,action,records,labels)
  rows.append({'method':method,**{k:v for k,v in measured.items() if k!='selection_distribution'}});correct[method]=hit
 pd.DataFrame(rows).to_csv(out/'comparison_metrics.csv',index=False)
 write_json(source/'oracle_analysis.json',{'oracle_accuracy':float(oracle.mean()),'retrospective_upper_bound_not_deployable':True})
 correct['oracle']=oracle;names=list(correct);samples=bootstrap_means(np.column_stack(list(correct.values())),5000,42);stats=[]
 for a,b in [('logistic_regression','always_similar'),('tabpfn_v2','always_similar'),('tabpfn_v2','logistic_regression'),('oracle','logistic_regression'),('oracle','tabpfn_v2')]:
  low,high=np.quantile(samples[:,names.index(a)]-samples[:,names.index(b)],[.025,.975])
  stats.append({'left':a,'right':b,'accuracy_difference':float(correct[a].mean()-correct[b].mean()),'ci_low':low,'ci_high':high,**exact_mcnemar(correct[a],correct[b])})
 pd.DataFrame(stats).to_csv(out/'statistical_comparisons.csv',index=False)
 lines=['# 原始8-shot Validation复现','',pd.DataFrame(rows)[['method','accuracy','macro_f1','correct_count']].to_csv(index=False),f'Oracle（事后上界，不可部署）Accuracy={oracle.mean():.6%}；正确数={int(oracle.sum())}/1003。','配对统计见statistical_comparisons.csv。策略预测重放核验通过；无Validation拟合或调参。']
 (out/'summary.md').write_text('\n'.join(lines))
 print(pd.DataFrame(rows)[['method','accuracy','macro_f1','correct_count']].to_string(index=False))
if __name__=='__main__':main()
