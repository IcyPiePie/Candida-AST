import pandas as pd
import numpy as np
def interval(v,r):
 z=float(np.log2(v))
 return (-np.inf,z) if r in ('<=','<') else ((z,np.inf) if r in ('>','>=') else (z,z))
def aggregate(q):
 rows=[]
 for (drug,strain),g in q.groupby(['drug','strain']):
  assert not g.profile_id.duplicated().any(), 'duplicate predictions are not independent batches'
  assert len(g[['original_MIC','original_relation']].drop_duplicates())==1,'conflicting BMD references require adjudication'
  bb=np.array([interval(v,r) for v,r in zip(g.pred_MIC,g.pred_relation)])
  lo=float(bb[:,0].mean());hi=float(bb[:,1].mean())
  ref=g.sort_values(['date','profile_id']).iloc[0];rl,rh=interval(ref.original_MIC,ref.original_relation)
  determined=bool(np.isfinite(lo) or np.isfinite(hi))
  if not determined:
   value=None;relation='indeterminate';error=None;ea0=None;ea1=None
  else:
   value=float(2**(hi if np.isneginf(lo) else lo));relation='<=' if np.isneginf(lo) else ('>' if np.isposinf(hi) else '=')
   error=float(max(0,lo-rh,rl-hi));ea0=error<=1e-9;ea1=error<=1+1e-9
  exact_evaluable=relation=='=' and ref.original_relation=='='
  rows.append({'drug':drug,'strain':strain,'profiles':len(g),'dates':';'.join(g.date.astype(str)),'profile_ids':';'.join(g.profile_id),'batch_predictions':';'.join(str(r)+str(v) for v,r in zip(g.pred_MIC,g.pred_relation)),'consensus_MIC':value,'consensus_relation':relation,'original_BMD_MIC':float(ref.original_MIC),'original_BMD_relation':ref.original_relation,'evaluable':determined,'EA0':ea0,'EA1':ea1,'interval_error':error,'exact_point_evaluable':exact_evaluable,'exact_point_EA1':ea1 if exact_evaluable else None,'legacy_batch_mean_EA1':float(g.EA1.mean())})
 return pd.DataFrame(rows)
def summarize(q):
 valid=q[q.evaluable];n=len(valid);passed=int(valid.EA1.sum()) if n else 0
 exact=q[q.exact_point_evaluable]
 return {'pairs':len(q),'profiles':int(q.profiles.sum()),'evaluable_pairs':n,'indeterminate_pairs':len(q)-n,'concordant_pairs':passed,'EA1':float(passed/n) if n else None,'EA0':float(valid.EA0.mean()) if n else None,'coverage':float(n/len(q)),'concordant_fraction_all_pairs':float(passed/len(q)),'interval_MAE':float(valid.interval_error.mean()) if n else None,'exact_point_pairs':len(exact),'exact_point_EA1':float(exact.exact_point_EA1.mean()) if len(exact) else None}
