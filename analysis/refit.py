"""Optional single-thread refits using the recorded split assignments."""
from .io_data import ROOT,load,save
import json
import numpy as np
import pandas as pd
from . import study_mlp,clinical_mlp,forest

def refit(which='study',drug='AMB',split=None):
    if which=='study':
        module=study_mlp
        profiles=load('study_profiles').query('drug==@drug').copy()
        test=load('partitions').query('method=="MLP" and dataset=="Test" and drug==@drug and outer_held==@split')
        train,_=module.training(profiles,[split])
        held=profiles[profiles.profile_id.isin(test.profile_id)].copy()
        seq=load('study_sequence').set_index('profile_id')
        extra=load('study_onset').set_index('profile_id')
    else:
        raise ValueError(which)
    assert len(held)==len(test)>0 and not set(train.strain)&set(held.strain)
    train=train.reset_index(drop=True)
    held=held.reset_index(drop=True)
    key,=test.candidate.unique()
    candidates=json.loads((ROOT/'analysis/weights.json').read_text())
    def features(rows):
        return seq.loc[rows.profile_id].to_numpy(float), extra.loc[rows.profile_id].to_numpy(float)
    x,e=features(train)
    names=extra.columns.tolist()
    settings={}
    if which=='study':
        settings={'pre':module.preprocess(x,module.base_weights(train))[0],
                  'extra':{'legacy':module.prep_extra(e.copy(order='F'),train)}}
    model,_=module.fit_model(x,e,train,candidates[key],'M2',names,**settings)
    pred=module.predict_model(model,*features(held),held)
    result=pred[['profile_id','pred_MIC','pred_relation']].merge(test[['profile_id','pred_MIC','pred_relation']],on='profile_id',suffixes=('_refit','_stored'),validate='one_to_one')
    result['same_read']=(result.pred_MIC_refit==result.pred_MIC_stored)&(result.pred_relation_refit==result.pred_relation_stored)
    return save(f'refit_{which}_{drug}_{split}',result)

def refit_rf(drug='AMB',held='18804',family='LD'):
    base=load('rf_inputs').query('drug==@drug')
    train,test=forest.isolate_split(base,held)
    assert not test.empty
    features=[v for c in forest.SETS[family] for v in (c,'delta__'+c)]
    model=forest.fit('RF',train,features)
    result=test[['field_id','strain']].copy()
    result['refit']=forest.score(model,'RF',test,features)
    stored=load('rf_scores').query('drug==@drug and strain==@held and feature_set==@family')
    result=result.merge(stored[['field_id','score','threshold']],on='field_id',validate='one_to_one')
    result['same_read']=(result.refit>result.threshold)==(result.score>result.threshold)
    assert len(result)==len(test)
    return save(f'refit_RF_{drug}_{held}_{family}',result)

def all_fits():
    """Compare the nonclinical study predictions using the archived training choices."""
    report=[]
    def record(kind,drug,split,frame):
        report.append(dict(method=kind,drug=drug,split=split,n=len(frame),matched=int(frame.same_read.sum())))
        save('refit_summary',pd.DataFrame(report))
    fits=load('partitions').query('dataset=="Test" and method=="MLP"')
    for drug,split in fits.groupby(['drug','outer_held']).groups:
        record('study',drug,split,refit('study',drug,split))
    for drug,split,subset in load('rf_scores').groupby(['drug','strain','feature_set']).groups:
        record('rf_'+subset,drug,split,refit_rf(drug,split,subset))
    return pd.DataFrame(report)
