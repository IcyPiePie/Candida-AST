"""Auditable interval-loss MLP; no categorical prediction/loss/selection."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler

def base_weights(p):return 1/p.groupby('strain').profile_id.transform('count').to_numpy(float)
def weights(p,c):
 base=base_weights(p);factor=np.ones(len(p));masses={}
 if c['group']:
  groups=p[c['group']].to_numpy()
  masses={str(g):float(base[groups==g].sum()) for g in np.unique(groups)}
  factor=np.array([min(c['cap'],(max(masses.values())/masses[g])**c['power']) for g in groups])
 w=base*factor;w*=base.sum()/w.sum()
 return w,{'group_masses':masses,'base_weights':base.tolist(),'multipliers':factor.tolist(),'weights':w.tolist(),'profile_ids':p.profile_id.tolist()}
def source_ids(p):return {s for value in p.source_files for s in str(value).split(';')}
def training(p,excluded):
 purge=source_ids(p[p.strain.isin(excluded)])
 tr=p[p.development & ~p.strain.isin(excluded)].copy()
 tr=tr[tr.source_files.map(lambda v:not bool(set(str(v).split(';'))&purge))].reset_index(drop=True)
 assert len(tr)>=3 and tr.strain.nunique()>=3
 assert not(set(tr.strain)&set(excluded)) and not(source_ids(tr)&purge)
 return tr,sorted(purge)
def preprocess(x,base):
 seq=x[:,:539].reshape(-1,11,49);mask=x[:,539:].astype(bool)
 med=np.array([np.median(v[np.isfinite(v)]) if np.isfinite(v).any() else 0. for v in seq[mask].T])
 rw=np.repeat((base/mask.sum(1))[:,None],11,axis=1)[mask]
 scaler=StandardScaler().fit(np.where(np.isfinite(seq[mask]),seq[mask],med),sample_weight=rw)
 out={'medians':med,'scaler':scaler}
 return out,transform(x,out)
def transform(x,pre):
 seq=x[:,:539].reshape(-1,11,49);mask=x[:,539:].astype(bool)
 values=np.where(np.isfinite(seq),seq,pre['medians'])
 values=pre['scaler'].transform(values.reshape(-1,49)).reshape(seq.shape)
 values[~mask]=0.
 return np.c_[values.reshape(len(x),-1),mask.astype(float)]
def bounds(p):
 # Training and evaluation reference: original BMD. Only predictions are range-limited.
 y=np.log2(p.original_MIC.to_numpy());lo=y.copy();hi=y.copy()
 lo[p.original_relation.isin(['<=','<'])]=-np.inf
 hi[p.original_relation.isin(['>','>='])]=np.inf
 return lo,hi
def residual(z,lo,hi):return z-np.clip(z,lo,hi)
def unpack(theta,n):
 a=n*8
 return theta[:a].reshape(n,8),theta[a:a+8].reshape(8,1),theta[a+8:a+16],theta[a+16:]
def initialize(n):
 rng=np.random.RandomState(20261110)
 bound=np.sqrt(6/(n+8));a=rng.uniform(-bound,bound,(n,8));b=rng.uniform(-bound,bound,8)
 bound=np.sqrt(6/9);v=rng.uniform(-bound,bound,(8,1));c=rng.uniform(-bound,bound,1)
 return np.r_[a.ravel(),v.ravel(),b,c]
def objective(theta,x,lo,hi,near,w):
 a,v,b,c=unpack(theta,x.shape[1]);h=np.tanh(x@a+b);z=(h@v+c).ravel()
 r=residual(z,lo,hi);excess=np.maximum(abs(r)-1,0);mult=1+3*near
 n=w.sum();wn=w/n
 loss=.5*np.sum(wn*(mult*r*r+2*excess*excess))+.5/n*(np.sum(a*a)+np.sum(v*v))
 dz=wn*(mult*r+2*np.sign(r)*excess)
 dv=h.T@dz[:,None]+v/n;back=(dz[:,None]@v.T)*(1-h*h)
 da=x.T@back+a/n
 return float(loss),np.r_[da.ravel(),dv.ravel(),back.sum(0),dz.sum()]
def fit(x,p,candidate,pre=None):
 base=base_weights(p)
 if pre is None:pre,xx=preprocess(x,base)
 else:xx=transform(x,pre)
 w,audit=weights(p,candidate);lo,hi=bounds(p);near=p.near_boundary.to_numpy(float)
 theta=initialize(x.shape[1]);args=(xx,lo,hi,near,w)
 initial=objective(theta,*args)[0]
 result=minimize(objective,theta,args=args,jac=True,method='L-BFGS-B',options={'maxiter':5000,'maxfun':100000,'ftol':1e-10,'gtol':1e-7,'maxls':50})
 if not result.success:
  # Deterministic continuation of the same objective, never driven by validation/test scores.
  result=minimize(objective,result.x,args=args,jac=True,method='L-BFGS-B',options={'maxiter':10000,'maxfun':200000,'ftol':1e-10,'gtol':1e-7,'maxls':80})
 assert result.success and np.isfinite(result.fun) and result.fun<=initial+1e-8,str(result.message)
 audit.update(initial_loss=initial,final_loss=float(result.fun),success=bool(result.success),message=str(result.message),iterations=int(result.nit),gradient_inf=float(abs(result.jac).max()),original_censored_profiles=p.loc[p.original_relation.ne('='),'profile_id'].tolist())
 return {'theta':result.x,'preprocess':pre,'candidate':candidate['id'],'train_profiles':p.profile_id.tolist()},audit
def predict_z(model,x):
 x=transform(x,model['preprocess']);a,v,b,c=unpack(model['theta'],x.shape[1])
 return (np.tanh(x@a+b)@v+c).ravel()
def predict(model,x,p):
 q=p.copy();z=predict_z(model,x);q['continuous_log2_MIC']=z
 raw=2.**np.floor(z+.5);mi=p.dose_min.to_numpy();ma=p.dose_max.to_numpy()
 q['raw_pred_MIC']=raw;q['pred_MIC']=np.clip(raw,mi,ma)
 q['pred_relation']=np.where(raw<mi,'<=',np.where(raw>ma,'>','='))
 lo,hi=bounds(p);pl=np.log2(q.pred_MIC.to_numpy());ph=pl.copy()
 pl[q.pred_relation.isin(['<','<='])]=-np.inf;ph[q.pred_relation.isin(['>','>='])]=np.inf
 q['interval_error']=np.maximum.reduce([np.zeros(len(p)),pl-hi,lo-ph])
 q['EA0']=q.interval_error<=1e-9;q['EA1']=q.interval_error<=1+1e-9
 q['exact_read_agreement']=q.original_relation.eq('=') & q.pred_relation.eq('=') & np.isclose(q.pred_MIC,q.original_MIC,rtol=1e-10,atol=0)
 r=residual(z,lo,hi)
 q['validation_loss']=.5*((1+3*q.near_boundary.to_numpy(float))*r*r+2*np.maximum(abs(r)-1,0)**2)
 q['candidate']=model['candidate']
 return q

def prep_extra(e,p):
 med=np.array([np.median(v[np.isfinite(v)])if np.isfinite(v).any()else 0 for v in e.T]);v=np.where(np.isfinite(e),e,med)
 return dict(medians=med,scaler=StandardScaler().fit(v,sample_weight=base_weights(p)))

def prep_extra_blocks(e,p):
 return dict(legacy=prep_extra(e[:,:40].copy(order='F'),p),trusted=prep_extra(e[:,40:].copy(order='F'),p))

def indices(names,family):
 if family=='M0':return np.array([],int),np.array([],int)
 active=np.array([i for i,n in enumerate(names)if n.startswith('L__'if family=='M2'else'T__')],int)
 short=[names[i][3:]for i in active]
 if family=='M2':em=np.array([i for i,n in enumerate(short)if n.startswith('onset')or(n.startswith('primary__')and any(s in n for s in ['first_','second_','early_slope']))],int)
 elif family=='N2':em=np.array([i for i,n in enumerate(short)if n.startswith(('primary__p20__','primary__p40__'))],int)
 else:em=np.array([],int)
 assert len(active)==40
 return active,em

def features(x,e,pre,extra,family,active,emphasis):
 xx=transform(x,pre)
 if family=='M0':return xx
 e=e[:,active]
 missing=~np.isfinite(e);values=np.where(missing,extra['medians'],e)
 ee=np.c_[extra['scaler'].transform(values),missing.astype(float)]
 if len(emphasis):ee[:,np.r_[emphasis,emphasis+len(active)]]*=2
 return np.c_[xx,ee]

def fit_model(x,e,p,c,family,names,pre,extra):
 active,em=indices(names,family);extra=extra['legacy'if family in ['M0','M2']else'trusted'];xx=features(x,e,pre,extra,family,active,em)
 w,audit=weights(p,c);lo,hi=bounds(p);near=p.near_boundary.to_numpy(float)
 theta=initialize(xx.shape[1]);args=(xx,lo,hi,near,w);initial=objective(theta,*args)[0]
 result=minimize(objective,theta,args=args,jac=True,method='L-BFGS-B',options={'maxiter':5000,'maxfun':100000,'ftol':1e-10,'gtol':1e-7,'maxls':50})
 if not result.success:result=minimize(objective,result.x,args=args,jac=True,method='L-BFGS-B',options={'maxiter':10000,'maxfun':200000,'ftol':1e-10,'gtol':1e-7,'maxls':80})
 assert result.success and np.isfinite(result.fun)and result.fun<=initial+1e-8,str(result.message)
 model=dict(theta=result.x,preprocess=pre,extra=extra,family=family,candidate=c['id'],train_profiles=p.profile_id.tolist(),active=active,emphasis=em,extra_names=names)
 audit.update(initial_loss=initial,final_loss=float(result.fun),success=True,iterations=int(result.nit),input_dimensions=xx.shape[1])
 return model,audit

def predict_model(model,x,e,p):
 xx=features(x,e,model['preprocess'],model['extra'],model['family'],model['active'],model['emphasis']);a,v,b,c=unpack(model['theta'],xx.shape[1]);z=(np.tanh(xx@a+b)@v+c).ravel()
 q=p.copy();q['continuous_log2_MIC']=z;raw=2.**np.floor(z+.5);q['raw_pred_MIC']=raw;q['pred_MIC']=np.clip(raw,p.dose_min,p.dose_max);q['pred_relation']=np.where(raw<p.dose_min,'<=',np.where(raw>p.dose_max,'>','='))
 lo,hi=bounds(p);pl=np.log2(q.pred_MIC.to_numpy());ph=pl.copy();pl[q.pred_relation.isin(['<','<='])]=-np.inf;ph[q.pred_relation.isin(['>','>='])]=np.inf
 q['interval_error']=np.maximum.reduce([np.zeros(len(p)),pl-hi,lo-ph]);q['EA0']=q.interval_error<=1e-9;q['EA1']=q.interval_error<=1+1e-9
 q['exact_read_agreement']=q.original_relation.eq('=')&q.pred_relation.eq('=')&np.isclose(q.pred_MIC,q.original_MIC,rtol=1e-10,atol=0)
 r=residual(z,lo,hi);q['validation_loss']=.5*((1+3*q.near_boundary.to_numpy(float))*r*r+2*np.maximum(abs(r)-1,0)**2)
 q['candidate']=model['candidate'];q['family']=model['family'];q['config']=model['family']+'__'+model['candidate']
 return q
