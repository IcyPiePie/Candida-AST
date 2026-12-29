import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve
SEED = 20261103
SETS = {'morphology': ['R_cell_area', 'R_cell_aspect'], 'cell_fluo': ['R_cell_area', 'R_cell_aspect', 'R_cell_sum', 'G_cell_sum'], 'LD': ['R_cell_area', 'R_cell_aspect', 'R_cell_sum', 'G_cell_sum', 'G_ld_area', 'G_ld_sum', 'G_ld_over_nonld_mean', 'G_ld_boundary_depth']}
def weights(meta):
    w=np.zeros(len(meta));ns=meta.strain.nunique()
    for _,sg in meta.groupby('strain'):
        nb=sg.block.nunique()
        for _,bg in sg.groupby('block'):
            nd=bg.loc[bg.dose>0,'dose'].nunique()
            for dose,cg in bg.groupby('dose'):w[cg.index]=(.5 if dose==0 else .5/nd)/(len(cg)*nb*ns)
    return w/w.mean()

def estimator(name):
    steps=[('impute',SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True))]
    assert name == "RF"
    model=RandomForestClassifier(n_estimators=160,max_depth=5,min_samples_leaf=2,max_features='sqrt',random_state=SEED,n_jobs=1)
    return Pipeline(steps+[('model',model)])
def fit(name,df,cols):
    m=estimator(name);m.fit(df[cols],df.y,model__sample_weight=weights(df));return m
def score(m,name,df,cols):return m.decision_function(df[cols])if name=='SVM'else m.predict_proba(df[cols])[:,1]

def isolate_split(df,strain):
    te=df[df.strain.eq(strain)].reset_index(drop=True);purge=set(te.file_id)
    if 'purge_file_ids'in df:
        purge.update(x for ids in te.purge_file_ids for x in str(ids).split(';'))
        overlap=df.purge_file_ids.map(lambda ids:bool(purge.intersection(str(ids).split(';'))))
    else:overlap=df.file_id.isin(purge)
    tr=df[~df.strain.eq(strain)&~overlap].reset_index(drop=True)
    return tr,te
def threshold_grid(oof,name):
    default=0. if name=='SVM'else .5
    values=np.sort(oof.score.unique());candidates=np.unique(np.r_[np.nextafter(values[0],-np.inf),(values[:-1]+values[1:])/2,values[-1],default])
    w=weights(oof);ba=np.asarray([np.average((oof.score.to_numpy()>t)==oof.y.to_numpy(),weights=w)for t in candidates])
    best=float(ba.max());ix=np.flatnonzero(np.isclose(ba,best,rtol=0,atol=1e-12));chosen=min(ix,key=lambda i:(abs(candidates[i]-default),candidates[i]))
    return float(candidates[chosen]),best,pd.DataFrame(dict(threshold=candidates,inner_balanced_accuracy=ba,selected=np.arange(len(candidates))==chosen))

def measure(te,s,pred,tag):
    rows=[];curves=[]
    for (st,bk),g in te.groupby(['strain','block']):
        for dose in sorted(g.loc[g.dose>0,'dose'].unique()):
            q=g[(g.dose==0)|(g.dose==dose)];ix=q.index.to_numpy();y=q.y.to_numpy();sc=s[ix];pr=pred[ix]
            se=float(pr[y==1].mean());sp=float((pr[y==0]==0).mean());w=np.where(y==0,.5/(y==0).sum(),.5/(y==1).sum())
            row=dict(**tag,strain=st,block=bk,dose=float(dose),auc=float(roc_auc_score(y,sc)),AP=float(average_precision_score(y,sc,sample_weight=w)),balanced_accuracy=(se+sp)/2,accuracy=float((y==pr).mean()),sensitivity=se,specificity=sp,n_CTRL=int((y==0).sum()),n_treated=int((y==1).sum()))
            rows.append(row);xx=np.linspace(0,1,101);fpr,tpr,_=roc_curve(y,sc,sample_weight=w);pp,re,_=precision_recall_curve(y,sc,sample_weight=w)
            for kind,yy in [('ROC',np.interp(xx,fpr,tpr)),('PR',np.interp(xx,re[::-1],pp[::-1]))]:
                curves.extend(dict(**tag,strain=st,block=bk,dose=float(dose),kind=kind,x=float(x),y=float(v))for x,v in zip(xx,yy))
    return rows,curves

