"""OOF fitting and feature-only final routing. Reads only the Meta fixed cache."""
from common import *
import gc
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold, KFold, GridSearchCV
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from tabpfn import TabPFNClassifier
from tabpfn.constants import ModelVersion
from reference import choose_likelihood_target

def table(file):
    return pd.read_csv(BASE/file,keep_default_na=False,float_precision='round_trip')

def folds(n):
    return StratifiedKFold(n,shuffle=True,random_state=42)

def fixed_table(split):
    d=table(f'predictions/{split}_fixed_predictions.csv')
    g=table(f'data/{split}.csv').set_index('example_id').label_name
    assert set(d.query_id)==set(g.index) and set(d.strategy)==set(S)
    assert len(d)==len(g)*3 and not d.duplicated(['query_id','strategy']).any()
    assert (d.gold_intent==d.query_id.map(g)).all()
    assert np.array_equal(d.correct,(d.gold_intent==d.parsed_intent)&(d.invalid==0))
    return d

def routes(probs, supervision):
    assert np.isfinite(probs).all() and ((probs>=0)&(probs<=1)).all()
    priority=np.array([0,2,1] if supervision=='gt' else [0,1,2])
    return np.array(S)[priority[np.argmax(probs[:,priority],axis=1)]]

def predict_head(X,y,V,kind,tune,cv_count,out=None):
    params={}
    if len(np.unique(y))==1:
        model=DummyClassifier(strategy='most_frequent')
        params['constant_class_fallback']=int(y[0])
    elif kind=='lr':
        model=Pipeline([('scale',StandardScaler()),('classifier',LogisticRegression(C=1.0,max_iter=2000,random_state=42))])
        if tune:
            model=GridSearchCV(model,{'classifier__C':[.01,.1,1.,10.],'classifier__class_weight':[None,'balanced']},cv=folds(cv_count),scoring='f1_macro',n_jobs=1)
    else:
        model=TabPFNClassifier.create_default_for_version(ModelVersion.V2,device='mps',random_state=42,model_path=str(CKPT),n_estimators=4)
    model.fit(X,y)
    if isinstance(model,GridSearchCV):
        params=model.best_params_
        model=model.best_estimator_
    if isinstance(model,TabPFNClassifier):
        assert all(x.type=='mps' for x in model.devices_)
    # Same 1,000-row inference batching as CLINC150 correctness supervision.
    proba=np.vstack([model.predict_proba(V[i:i+1000]) for i in range(0,len(V),1000)])
    if out:
        if isinstance(model,TabPFNClassifier):
            model.save_fit_state(out.with_suffix('.tabpfn_fit'))
        else:
            joblib.dump(model,out.with_suffix('.joblib'))
    classes=model.classes_.astype(int)
    del model
    gc.collect()
    torch.mps.empty_cache()
    return proba,classes,params

def run():
    assert sha(CKPT)==CKHASH and torch.backends.mps.is_available()
    torch.manual_seed(42)
    feat={}
    for split in SPLITS:
        f=table(f'data/{split}_features.csv')
        assert list(f.columns)==['query_id',*F] and f.query_id.is_unique
        feat[split]=f.set_index('query_id')
    meta=feat['meta_training']
    fixed=fixed_table('meta_training')
    gt=fixed.pivot(index='query_id',columns='strategy',values='correct').loc[meta.index,list(S)]
    gt.columns=['correct_'+s for s in S]
    gt_table=meta.join(gt)
    assert gt_table.shape==(1791,7)
    gt_table.to_csv(BASE/'data/meta_training_gt_labels.csv')
    ll=table('data/meta_training_ll_labels.csv').set_index('query_id').loc[meta.index]
    for row in ll.itertuples():
        label,margin,ties=choose_likelihood_target([getattr(row,'ll_'+s) for s in S])
        assert (label,margin,ties)==(row.ll_target,row.top_two_margin,row.tie_count)
    gt_table.join(ll).to_csv(BASE/'data/meta_training_combined.csv')
    y_ll=ll.ll_target.map({s:i for i,s in enumerate(S)}).to_numpy()
    y_gt=gt.to_numpy()
    pattern=gt.astype(str).agg(''.join,axis=1)
    X=meta.to_numpy()
    eval_x=np.vstack([feat[s].to_numpy() for s in SPLITS[1:]])
    for supervision,kind,sensitivity in [('ll','lr',False),('gt','lr',False),('gt','lr',True),('ll','tabpfn',False),('gt','tabpfn',False)]:
        name=f'{supervision}_{kind}'+('_sensitivity' if sensitivity else '')
        directory=BASE/'selectors'/name
        directory.mkdir(exist_ok=True)
        strata=y_ll if supervision=='ll' else pattern
        sk=folds(5)
        rare=supervision=='gt' and pattern.value_counts().min()<5
        if rare:
            sk=KFold(5,shuffle=True,random_state=42)
        oof=np.full((len(meta),3),np.nan)
        fold_ids=np.full(len(meta),-1)
        diagnostics={'outer_splitter':type(sk).__name__,'rare_pattern_fallback':bool(rare),'fits':{}}
        for k,(tr,te) in enumerate([*sk.split(X,strata),(np.arange(len(meta)),None)]):
            final=te is None
            if not final:
                assert not set(tr)&set(te)
                assert np.all(fold_ids[te]==-1)
                fold_ids[te]=k+1
            V=eval_x if final else X[te]
            pred=np.zeros((len(V),3))
            heads=['ll_target'] if supervision=='ll' else list(S)
            params={}
            for j,h in enumerate(heads):
                y=y_ll if supervision=='ll' else y_gt[:,j]
                proba,classes,params[h]=predict_head(X[tr],y[tr],V,kind,supervision=='ll' or sensitivity,5 if final else 4,directory/h if final else None)
                if supervision=='ll':
                    pred[:,classes]=proba
                else:
                    pred[:,j]=proba[:,list(classes).index(1)] if 1 in classes else 0
            diagnostics['fits']['final' if final else str(k+1)]=params
            if final:
                final_probs=pred
            else:
                oof[te]=pred
            log(f'{name}: '+('final model fitted' if final else f'OOF fold {k+1}/5'))
        assert np.all(fold_ids>0)
        def write(index,p,filename,extra=None):
            out=pd.DataFrame(p,index=index,columns=['p_'+s for s in S])
            out['selected_strategy']=routes(p,supervision)
            if extra is not None:
                out['fold']=extra
            out.to_csv(directory/filename,index_label='query_id')
        write(meta.index,oof,'oof.csv',fold_ids)
        offset=0
        for split in SPLITS[1:]:
            n=len(feat[split])
            write(feat[split].index,final_probs[offset:offset+n],split+'.csv')
            offset+=n
        save(directory/'fit.json',diagnostics)
if __name__=='__main__':
    run()
