from common import *
import joblib

def predict():
    import torch,importlib.metadata,gc
    from tabpfn import TabPFNClassifier
    protocol=frozen();assert torch.backends.mps.is_available(),'Native MPS unavailable; no CPU fallback'
    assert importlib.metadata.version('tabpfn')==read_json(PHASE3/'models/tabpfn_v2_metadata.json')['package_version']
    meta=read_json(OUT/'feature_manifest.json');test=pd.read_csv(OUT/'test_features.csv');assert sha(OUT/'test_features.csv')==meta['features_sha256']
    assert list(test)==['query_id']+FEATURES and test.query_id.tolist()==meta['query_ids']
    validation=pd.read_csv(PHASE3/'meta_features_validation.csv');V=validation[FEATURES].to_numpy();X=test[FEATURES].to_numpy();checks={}
    for method in ('logistic_regression','tabpfn_v2'):
        start=time.perf_counter()
        if method=='logistic_regression':
            model=joblib.load(MODELS/'logistic_regression.joblib').model
            assert int(model.named_steps['scale'].n_samples_seen_)==2000
        else:
            torch.manual_seed(42)
            model=TabPFNClassifier.load_from_fit_state(MODELS/'tabpfn_v2.tabpfn_fit',device='mps')
            assert all(str(d).startswith('mps') for d in model.devices_) and int(model.n_estimators_)==4
            assert sha(model.model_path)==protocol['tabpfn_checkpoint']['sha256']
        assert int(model.n_features_in_)==4 and np.array_equal(model.classes_,[0,1,2])
        old=pd.read_csv(PHASE3/'predictions'/f'{method}_validation.csv').set_index('query_id').loc[validation.query_id]
        vp=model.predict_proba(V);expected=old[[f'probability_class_{c}' for c in model.classes_]].to_numpy()
        np.testing.assert_allclose(vp,expected,rtol=1e-5,atol=1e-6)
        np.testing.assert_array_equal(model.classes_[vp.argmax(1)],old.strategy_class.to_numpy(int))
        t=time.perf_counter();p=model.predict_proba(X);elapsed=time.perf_counter()-t
        assert p.shape==(3080,3) and np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1,atol=1e-5)
        c=model.classes_[p.argmax(1)].astype(int)
        output=pd.DataFrame({'query_id':test.query_id,'strategy_class':c,'strategy':np.array(STRATEGIES)[c],
                            **{f'probability_class_{label}':p[:,i] for i,label in enumerate(model.classes_)}})
        output.to_csv(OUT/f'{method}_test.csv',index=False)
        checks[method]={'model_source':str(PHASE3/'models'),'source_training_rows':2000,'n_features':4,'k':8,'retrained':False,
            'validation_replay_rows':1003,'validation_choices_match':True,'validation_probability_max_difference':float(abs(vp-expected).max()),
            'test_gold_used':False,'actual_devices':['cpu'] if method=='logistic_regression' else list(map(str,model.devices_)),
            'load_replay_predict_seconds':time.perf_counter()-start,'test_prediction_seconds':elapsed,'memory':memory(method=='tabpfn_v2'),
            'test_predictions_sha256':sha(OUT/f'{method}_test.csv'),'selection_counts':output.strategy.value_counts().to_dict()}
        del model;gc.collect();torch.mps.empty_cache()
    write_json(OUT/'selector_identity_checks.json',checks);frozen()
    print('Original 2000-row LR/TabPFN restored; old Validation decisions reproduced; Test decisions saved without gold',flush=True)
