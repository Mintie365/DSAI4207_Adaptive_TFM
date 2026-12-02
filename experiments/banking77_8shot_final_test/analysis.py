"""Evaluation only; no feature, model or threshold choices are made here."""
from common import *
from evaluation_metrics import numeric_metrics,confusion_counts,oracle_choices,switching_counts,paired_bootstrap
from src.strategy_analysis import exact_mcnemar,holm_adjust,complementarity
from src.evaluation import classification_metrics

def checkpoint_audit():
    p=frozen();revision=p['qwen_reference']['model_revision']
    source=ROOT/'data/hub_cache/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots'/revision
    target=source
    frozen_hashes=read_json(OUT/'dependency_hashes.json');checks={}
    for file in sorted(source.rglob('*')):
        if not file.is_file():continue
        name=file.relative_to(source);digest=sha(target/name)
        assert digest==frozen_hashes[str(file.relative_to(ROOT))]
        checks[str(name)]={'sha256':digest,'bytes':(target/name).stat().st_size}
    assert any(n.endswith('.safetensors') for n in checks)
    write_json(OUT/'qwen_checkpoint_audit.json',{'passed':True,'revision':revision,'files':checks})

def report():
    protocol=frozen();sealed=read_json(OUT/'sealed_predictions.json')
    assert sealed['complete'] and sealed['similar_reused']+sealed['new_similar_generations']==3080 and sealed['new_diverse_balanced']==6160
    assert sealed['protocol_hash']==fingerprint(protocol)
    for name,h in sealed['file_hashes'].items():assert sha(OUT/name)==h
    checkpoint_audit()
    if not (OUT/'evaluation_manifest.json').exists():
        write_json(OUT/'evaluation_manifest.json',{'evaluation_unix_seconds':time.time(),'sealed_predictions_sha256':sha(OUT/'sealed_predictions.json'),
            'test_previously_used_in_prior_evaluation':True,'test_gold_used_only_for_metrics':True,'no_retraining_or_tuning':True})
    gold=pd.read_csv(ROOT/'data/splits/test.csv',keep_default_na=False)
    from src.prepare_data import frame_fingerprint
    assert frame_fingerprint(gold)==read_json(ROOT/'data/splits/split_manifest.json')['splits']['test']['fingerprint']
    q=queries();assert gold.example_id.tolist()==q.example_id.tolist() and gold.text.tolist()==q.text.tolist()
    names=labels();assert gold.label_name.eq(gold.label.map(dict(enumerate(names)))).all() and gold.label.value_counts().eq(40).all()
    ids=q.example_id.tolist();y=gold.label.to_numpy(int);n=len(y);label_index={name:i for i,name in enumerate(names)}
    raw=records(OUT/'similar_reused.jsonl')+records(OUT/'new_predictions.jsonl');ix={(r['query_id'],r['strategy']):r for r in raw}
    assert len(raw)==len(ix)==9240 and set(ix)=={(i,s) for i in ids for s in STRATEGIES}
    fixed=np.array([[label_index[ix[i,s]['predicted_label']] if ix[i,s]['valid'] else 77 for s in STRATEGIES] for i in ids],int)
    c=fixed==y[:,None];sim=c[:,0];oracle=c.any(1);recoverable=int((~sim&oracle).sum());headroom=recoverable/n
    choices={f'always_{s}':np.full(n,i,int) for i,s in enumerate(STRATEGIES)}
    for method in ('logistic_regression','tabpfn_v2'):
        table=pd.read_csv(OUT/f'{method}_test.csv').set_index('query_id');assert table.index.is_unique and set(table.index)==set(ids)
        choices[method]=table.loc[ids].strategy_class.to_numpy(int)
    choices['oracle_retrospective']=oracle_choices(c)
    methods=list(METHODS);pred=np.column_stack([fixed[np.arange(n),choices[m]] for m in methods]);correct=pred==y[:,None]
    assert np.array_equal(correct[:,-1],oracle) and np.all(correct<=oracle[:,None])
    accboot,fboot=paired_bootstrap(y,pred,5000,42);np.savez(CACHE/'bootstrap_samples.npz',methods=np.array(methods),accuracy=accboot,macro_f1=fboot)
    (OUT/'confusion_matrices').mkdir(exist_ok=True)
    rows=[];long=[];confusions={};outcomes=pd.DataFrame({'query_id':ids,'gold_intent':gold.label_name})
    for j,method in enumerate(methods):
        action=choices[method];selected=pred[:,j];hit=correct[:,j];changed=action!=0
        metrics=numeric_metrics(y,selected);sw=switching_counts(sim,hit,changed)
        alo,ahi=np.quantile(accboot[:,j],[.025,.975]);flo,fhi=np.quantile(fboot[:,j],[.025,.975])
        glo,ghi=np.quantile(accboot[:,j]-accboot[:,0],[.025,.975])
        rows.append({'method':method,'n':n,**metrics,**sw,'accuracy_ci_low':float(alo),'accuracy_ci_high':float(ahi),
            'macro_f1_ci_low':float(flo),'macro_f1_ci_high':float(fhi),'gain_ci_low':float(glo),'gain_ci_high':float(ghi),
            **{'selected_'+s:int((action==i).sum()) for i,s in enumerate(STRATEGIES)},
            'oracle_accuracy':float(oracle.mean()),'recoverable_similar_errors':recoverable,'oracle_gap':float(oracle.mean()-hit.mean()),
            'rescue_rate':sw['beneficial']/recoverable if recoverable else 0.,'oracle_gain_realized_net':sw['gain_vs_similar']/headroom if headroom else 0.,
            'retrospective_not_deployable':method=='oracle_retrospective'})
        selected_raw=[{**ix[i,STRATEGIES[a]],'gold_label':label} for i,a,label in zip(ids,action,gold.label_name)]
        original=classification_metrics(selected_raw,names)
        for k in ('accuracy','macro_f1','invalid_rate'):assert np.isclose(metrics[k],original[k],atol=1e-12,rtol=0)
        valid,invalid,extended=confusion_counts(y,selected);assert extended.sum()==3080 and (extended.sum(1)==40).all()
        assert np.trace(valid)==metrics['correct_count'];confusions[method]=extended
        pd.DataFrame(valid,index=names,columns=names).rename_axis('gold_intent').to_csv(OUT/'confusion_matrices'/f'{method}_77x77.csv')
        pd.DataFrame(extended,index=names,columns=names+['__INVALID__']).rename_axis('gold_intent').to_csv(OUT/'confusion_matrices'/f'{method}_77x78.csv')
        pd.DataFrame({'gold_intent':names,'invalid_count':invalid}).to_csv(OUT/'confusion_matrices'/f'{method}_invalid.csv',index=False)
        outcomes[method+'_correct']=hit.astype(int);outcomes[method+'_strategy']=np.array(STRATEGIES)[action]
        for i,id_ in enumerate(ids):
            outcome='beneficial' if changed[i] and hit[i] and not sim[i] else 'harmful' if changed[i] and sim[i] and not hit[i] else 'neutral' if changed[i] else 'unchanged'
            long.append({'method':method,'query_id':id_,'gold_intent':names[y[i]],'predicted_intent':names[selected[i]] if selected[i]<77 else None,
                'valid':bool(selected[i]<77),'correct':bool(hit[i]),'chosen_strategy':STRATEGIES[action[i]],'outcome':outcome,
                'retrospective_not_deployable':method=='oracle_retrospective'})
    table=pd.DataFrame(rows);table.to_csv(OUT/'test_metrics.csv',index=False);write_json(OUT/'test_metrics.json',rows)
    outcomes.to_csv(OUT/'paired_query_outcomes.csv',index=False);pd.DataFrame(long).to_csv(OUT/'evaluated_predictions.csv',index=False)
    stats=[]
    for left,right in PAIRS:
        a=methods.index(left);b=methods.index(right);lo,hi=np.quantile(accboot[:,a]-accboot[:,b],[.025,.975]);fl,fh=np.quantile(fboot[:,a]-fboot[:,b],[.025,.975])
        stats.append({'left':left,'right':right,'accuracy_difference':float(correct[:,a].mean()-correct[:,b].mean()),'ci_low':float(lo),'ci_high':float(hi),
            'macro_f1_difference':float(table.iloc[a].macro_f1-table.iloc[b].macro_f1),'macro_f1_ci_low':float(fl),'macro_f1_ci_high':float(fh),
            **exact_mcnemar(correct[:,a],correct[:,b])})
    for r,p in zip(stats,holm_adjust([r['mcnemar_exact_p'] for r in stats])):r['mcnemar_holm_adjusted_p']=float(p)
    pd.DataFrame(stats).to_csv(OUT/'paired_comparisons.csv',index=False)
    comp=complementarity({s:np.array([ix[id_,s]['predicted_label'] if ix[id_,s]['valid'] else '__INVALID__:'+ix[id_,s]['raw_output'].strip() for id_ in ids],object) for s in STRATEGIES},
                         {s:c[:,i] for i,s in enumerate(STRATEGIES)})
    write_json(OUT/'oracle_analysis.json',{'accuracy':float(oracle.mean()),'correct_count':int(oracle.sum()),'gain_vs_similar':headroom,
        'recoverable_similar_errors':recoverable,'retrospective_upper_bound_not_deployable':True,'witness_rule':CONFIG['oracle_witness'],'complementarity':comp})
    val=pd.read_csv(PHASE3/'analysis/comparison_metrics.csv').set_index('method');gaps=[]
    for r in table.itertuples():
        if r.method=='oracle_retrospective':va=float(val.loc['always_similar','accuracy']+val.loc['always_similar','oracle_gap']);vf=np.nan
        else:va=float(val.loc[r.method,'accuracy']);vf=float(val.loc[r.method,'macro_f1'])
        gaps.append({'method':r.method,'validation_n':1003,'test_n':3080,'validation_accuracy':va,'test_accuracy':r.accuracy,
            'accuracy_test_minus_validation_pp':(r.accuracy-va)*100,'validation_macro_f1':vf,'test_macro_f1':r.macro_f1})
    gaps=pd.DataFrame(gaps);gaps.to_csv(OUT/'validation_vs_test.csv',index=False)
    resources(raw);summary(table,stats,gaps,recoverable);figures(table,stats,gaps,confusions,names)
    untouched=verify_originals();frozen()
    import xml.etree.ElementTree as ET
    suites=ET.parse(OUT/'tests.xml').findall('.//testsuite');tests={k:sum(int(s.attrib.get(k,0)) for s in suites) for k in ('tests','failures','errors','skipped')}
    assert tests['tests']>0 and tests['failures']==tests['errors']==0 and read_json(OUT/'smoke.json')['passed']
    write_json(OUT/'verification.json',{'complete':True,'pool_size':7000,'meta_training':2000,'k':8,'features':FEATURES,
        'similar_reused':sealed['similar_reused'],'new_similar_generations':sealed['new_similar_generations'],'new_diverse_balanced_predictions':6160,'test_queries':3080,
        'original_phase3_models_loaded':True,'retrained':False,'tuned':False,'four_shot_inputs_used':False,
        'test_gold_used_only_for_evaluation':True,'prior_test_exposure_acknowledged':True,'previous_files_unchanged':untouched,
        'unit_tests':tests,'source_sha256':{p.name:sha(p) for p in HERE.glob('*.py')},'protocol_sha256':sha(HERE/'frozen_protocol.json')})
    print('\nFINAL ORIGINAL 8-SHOT TEST METRICS:',flush=True)
    print(table[['method','accuracy','correct_count','macro_f1','beneficial','harmful','neutral_switches','gain_vs_similar']].to_string(index=False),flush=True)

def resources(raw):
    import importlib.metadata
    from src.utils import versions
    result={'software':{**versions(),'tabpfn':importlib.metadata.version('tabpfn')},'selectors':read_json(OUT/'selector_identity_checks.json'),
        'new_similar_generations':read_json(OUT/'sealed_predictions.json')['new_similar_generations'],'qwen':{},'note':'Similar is reused only when sealed_predictions.similar_reused=3080; otherwise its runtime is new compute. Qwen time includes prepared-input + synchronized generation, excludes load/retrieval/cache I/O; MPS allocation is sampled, not GPU peak.'}
    for s in STRATEGIES:
        rr=[r for r in raw if r['strategy']==s];assert len(rr)==3080 and {r['actual_device'] for r in rr}=={'mps'}
        result['qwen'][s]={'n':3080,'reused':s=='similar' and read_json(OUT/'sealed_predictions.json')['similar_reused']==3080,'device':'mps','summed_inference_seconds':sum(r['runtime_seconds'] for r in rr),
            'process_peak_rss_bytes':max(r['memory']['process_peak_rss_bytes'] for r in rr),
            'maximum_sampled_mps_allocated_bytes':max(r['memory']['mps_current_allocated_bytes'] for r in rr)}
    write_json(OUT/'execution_resources.json',result)

def summary(table,stats,gaps,recoverable):
    t=table.set_index('method');s=t.loc['always_similar'];tab=t.loc['tabpfn_v2'];primary=stats[0]
    delta=primary['accuracy_difference'];p=primary['mcnemar_exact_p']
    if delta>0 and p<.05:conclusion='原始TabPFN在8-shot Test上有正Accuracy增益；预先指定的exact McNemar检验支持差异，仍需结合区间和多重比较限制。'
    elif delta>0:conclusion='原始TabPFN在8-shot Test上仅有数值增益，未证实可靠改善。'
    elif delta==0:conclusion='原始TabPFN与固定Similar的8-shot Test Accuracy相同，没有准确率提升。'
    else:conclusion='原始TabPFN在8-shot Test上的Accuracy低于固定Similar，未取得准确率提升。'
    lines=['# 原始 7,000 Demo / 2,000 Meta / 8-shot 官方Test补充评估','',conclusion,
        f"TabPFN−Similar={delta*100:+.3f}pp（{int(tab.correct_count-s.correct_count):+d}条），95% paired bootstrap CI=[{primary['ci_low']*100:.3f}, {primary['ci_high']*100:.3f}]pp；exact McNemar p={p:.6g}。",'',
        '## 配置与复用','',
        '完整沿用原始Phase 1–3：Demo7000、Meta2000、Top32 cosine、k8、S/D/B及MMR λ=.5；all-MiniLM-L6-v2冻结嵌入；原四特征与likelihood元标签。只加载results/phase3/models原LR与TabPFN-v2，不重训、不调参、不校准，不使用4-shot划分/模型/特征。两模型原1003条Validation策略与概率重放核验通过。',
        'Similar可从resources/similar_test恢复，经ID、候选、8个示例、prompt hash、checkpoint和parser核验后复用；缺少该资源时按相同冻结配置生成Similar。实际复用及新增数量见sealed_predictions.json；Diverse/Balanced共6160条greedy预测。Qwen revision与tokenizer均为989aa7980e4cf806f80c7fef2b1adb7bc71aa306，FP16/MPS、原模板、原greedy和strict parser。',
        'Test gold只在全部预测及原模型策略决策封存后连接计算指标。该官方Test此前已在项目中评估过，本次是冻结原8-shot方案的补全，不是新获取的未使用测试集；不依据此次结果改模型或筛选参数。','',
        '## 官方Test结果（3080条）','',
        '| Method | 正确数 | Accuracy | Macro-F1（77类） | Invalid | S/D/B | 有益/有害/中性切换 | ΔSimilar(pp) |',
        '|---|---:|---:|---:|---:|---|---|---:|']
    for r in table.itertuples():
        method='Oracle†（事后上界，不可部署）' if r.method=='oracle_retrospective' else r.method
        lines.append(f"| {method} | {r.correct_count} | {r.accuracy:.3%} | {r.macro_f1:.5f} | {r.invalid_rate:.3%} | {r.selected_similar}/{r.selected_diverse}/{r.selected_balanced} | {r.beneficial}/{r.harmful}/{r.neutral_switches} | {r.gain_vs_similar*100:+.3f} |")
    lines += ['', '† Oracle仅为8-shot三策略的事后正确性上界，不可部署。附加F1/invalid/混淆统计对应预声明gold-assisted见证：正确S优先，其次B、D，全失败则S；这些不是Oracle固有指标。invalid视为错误/FN，Macro-F1覆盖全部77类；混淆另存77×77、invalid向量和77×78扩展版，不漏计无效输出。','',
        '## 切换与Oracle','',
        f"Similar错误={3080-int(s.correct_count)}；其中{recoverable}条可挽救。Oracle={int(t.loc['oracle_retrospective','correct_count'])}/3080（{t.loc['oracle_retrospective','accuracy']:.3%}），相对Similar余量={t.loc['oracle_retrospective','gain_vs_similar']*100:.3f}pp。"]
    for method in ('logistic_regression','tabpfn_v2'):
        r=t.loc[method];lines.append(f"- {method}：S/D/B={r.selected_similar}/{r.selected_diverse}/{r.selected_balanced}；有益/有害/中性={r.beneficial}/{r.harmful}/{r.neutral_switches}；净正确数={int(r.beneficial-r.harmful):+d}；Oracle净余量兑现={r.oracle_gain_realized_net:.3%}；Oracle gap={r.oracle_gap*100:.3f}pp。")
    lines += ['', '## 配对统计','', '| Comparison | ΔAccuracy(pp) | 95% paired CI(pp) | exact McNemar p | Holm p |','|---|---:|---:|---:|---:|']
    for r in stats:lines.append(f"| {r['left']} − {r['right']} | {r['accuracy_difference']*100:+.3f} | [{r['ci_low']*100:.3f}, {r['ci_high']*100:.3f}] | {r['mcnemar_exact_p']:.6g} | {r['mcnemar_holm_adjusted_p']:.6g} |")
    lines += ['', '5000次查询级paired bootstrap、seed42；同时保存Accuracy/Macro-F1及其配对差值CI。exact McNemar为双侧，主要比较TabPFN−Similar；另给预声明家族的Holm校正。Oracle检验只描述上界。Test已有历史使用，统计结果不作为反复调参后独立确认的替代。','',
        '## 原始Validation对照','', '| Method | Validation Accuracy | Test Accuracy | Test−Validation(pp) | Validation Macro-F1 | Test Macro-F1 |','|---|---:|---:|---:|---:|---:|']
    for r in gaps.itertuples():
        vf='—' if pd.isna(r.validation_macro_f1) else f'{r.validation_macro_f1:.5f}'
        lines.append(f"| {r.method} | {r.validation_accuracy:.3%} | {r.test_accuracy:.3%} | {r.accuracy_test_minus_validation_pp:+.3f} | {vf} | {r.test_macro_f1:.5f} |")
    lines += ['', '两划分互不重叠：Validation1003条、官方Test3080条且每类40条。跨划分差值为点估计，不进行配对推断；样本组成与既有Validation探索均可能影响差距。', '',
        '## 结论与文件','',conclusion,
        '结果仅适用于原始冻结Banking77/Qwen/8-shot配置；收益受策略互补余量和有害切换限制。四维几何/标签结构统计未必足以识别最佳上下文。不得依据此Test继续训练、选择阈值或替换模型。',
        '全部新文件在本目录。scripts/run_8shot.sh使用.venv与MPS执行；LR为CPU。test_metrics.csv、paired_comparisons.csv、validation_vs_test.csv保存完整数值；confusion_matrices/figures保存图表；execution_resources.json记录设备、耗时、内存（采样MPS分配非GPU峰值）。verification.json核对原文件未改、模型未训及Similar实际复用数量。']
    (HERE/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

def figures(table,stats,gaps,confusions,names):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    dest=OUT/'figures';dest.mkdir(exist_ok=True)
    labels_short={'always_similar':'Similar / 8-shot','always_diverse':'Diverse / 8-shot','always_balanced':'Balanced / 8-shot',
                  'logistic_regression':'Original LR adaptive','tabpfn_v2':'Original TabPFN-v2','oracle_retrospective':'Oracle (retrospective)'}
    fig,ax=plt.subplots(figsize=(9,4.5))
    for i,r in enumerate(table.itertuples()):
        ax.errorbar(r.accuracy*100,i,xerr=[[(r.accuracy-r.accuracy_ci_low)*100],[(r.accuracy_ci_high-r.accuracy)*100]],fmt='o',capsize=3,
                    color='gray' if r.method=='oracle_retrospective' else 'tab:blue')
    ax.set_yticks(np.arange(6),[labels_short[m] for m in table.method]);ax.invert_yaxis();ax.set_xlabel('Official Test accuracy (%) / 95% query bootstrap CI');ax.grid(axis='x',alpha=.2)
    fig.tight_layout();fig.savefig(dest/'test_accuracy_ci.png',dpi=220);plt.close(fig)
    a=table[table.method.isin(['logistic_regression','tabpfn_v2'])].set_index('method')
    ax=a[['beneficial','harmful','neutral_switches']].plot.bar(figsize=(7,4.5),rot=0);ax.set_ylabel('Test query count');ax.set_xlabel('')
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.02),ncol=3);ax.figure.tight_layout();ax.figure.savefig(dest/'adaptive_switches.png',dpi=220);plt.close(ax.figure)
    fig,ax=plt.subplots(figsize=(9,4.5));x=np.arange(6)
    ax.bar(x-.18,gaps.validation_accuracy*100,.36,label='Validation (1003)');ax.bar(x+.18,gaps.test_accuracy*100,.36,label='Official Test (3080)')
    ax.set_xticks(x,[labels_short[m] for m in gaps.method],rotation=25,ha='right');ax.set_ylim(0,100);ax.set_ylabel('Accuracy (%)')
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.02),ncol=2);fig.tight_layout();fig.savefig(dest/'validation_vs_test.png',dpi=220);plt.close(fig)
    for method,matrix in confusions.items():
        fig,ax=plt.subplots(figsize=(16,14));im=ax.imshow(matrix,cmap='Blues',vmin=0,vmax=40,interpolation='nearest')
        ax.set_xticks(np.arange(78),names+['__INVALID__'],rotation=90,fontsize=5);ax.set_yticks(np.arange(77),names,fontsize=5)
        ax.set_xlabel('Predicted intent / invalid');ax.set_ylabel('Gold intent');ax.set_title(labels_short[method]+' — 77 intents + invalid')
        fig.colorbar(im,ax=ax,shrink=.6);fig.tight_layout();fig.savefig(dest/f'{method}_confusion.png',dpi=200);plt.close(fig)
