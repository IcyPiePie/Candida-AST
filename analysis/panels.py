"""Rebuild quantitative results from measurements and stored fold predictions."""
from .io_data import load,save
from .consensus import aggregate
from .forest import measure
from scipy.stats import ttest_ind
from itertools import product
import pandas as pd
import numpy as np

def summarize(a,by,v):
    return a.groupby(by,dropna=False)[v].agg(['count','mean','std','median']).reset_index()

def compare(a,by,col,v,control):
    results=[]
    for key,g in a.groupby(by):
        x=g.loc[g[col]==control,v].dropna()
        y=g.loc[g[col]!=control,v].dropna()
        p=ttest_ind(x,y,equal_var=True,alternative='two-sided').pvalue
        results.append(dict(zip(by,key if isinstance(key,tuple) else (key,))) |
                       dict(n_control=len(x),n_exposed=len(y),control=x.mean(),exposed=y.mean(),p_unadjusted=p))
    return pd.DataFrame(results)

def triple_fields():
    # Include all eligible cells, including zeros. Compare fields, not individual LDs.
    d=load('triple')
    assert not d.duplicated(['field_id','cell_id']).any()
    assert d.shared_px.between(0,d.LD_px).all()
    d['area_um2']=d.shared_px*d.pixel_um**2
    d['positive_pct']=100.*d.shared_px.gt(0)
    np.testing.assert_allclose(d.area_um2,d.overlap_um2)
    np.testing.assert_array_equal(d.positive_pct>0,d.positive)
    f=d.groupby(['condition','field_id'])[['area_um2','positive_pct']].mean().reset_index()
    assert f.groupby('condition').size().to_dict()=={'AMB':5,'Untreated':5}
    return f

def spatial():
    save('Fig1b',compare(load('lipid_fields'),['drug_block'],'condition','plotted_fold','CTRL'))
    save('Fig1e',compare(load('cross_species'),['drug_group'],'condition','plotted_fold','CTRL'))
    d=load('droplets')
    assert np.allclose(d.ld_to_cell_center_um/d.R_um,d.r)
    c=load('central_counts')
    hit=d.query('central_large').groupby('field_id').cell_id.nunique()
    assert (c.field_id.map(hit).fillna(0)==c.central_large_cells).all()
    assert np.allclose(c.central_large_cells*100/c.eligible,c.pct)
    save('ED1b',compare(c.assign(metric='central_large_percent'),['metric'],'group','pct','CTRL'))
    f=load('organelles').melt(id_vars=['field_id','condition','NR_costain']).dropna()
    save('Fig1d',compare(f,['variable'],'condition','value','Untreated'))
    o=load('overlap').groupby(['marker','condition','field_id']).area.mean().reset_index()
    save('ED1d',compare(o,['marker'],'condition','area','Untreated'))
    a=triple_fields()
    save('ED1f',compare(a.melt(id_vars=['condition','field_id']),['variable'],'condition','value','Untreated'))
    s=load('additional_strains')
    assert s.strain.nunique()==8
    return save('ED2',compare(s,['strain','drug'],'source_drug','fold','CTRL'))

def dynamics():
    m=load('morphology')
    group=m.groupby(['drug','recording','group']).size().rename('count').reset_index()
    group['fraction']=group['count']/group.groupby('drug')['count'].transform('sum')
    assert group.groupby('drug')['count'].sum().to_dict()=={'CTRL':351,'VRC':198,'AMB':212,'CAS':270}
    known=load('composition').query('count>0')
    chk=group.merge(known,on=['drug','recording','group'],validate='one_to_one')
    assert len(chk)==len(group) and (chk.count_x==chk.count_y).all()
    save('Fig3b',group)
    e=load('events')
    t=load('tracks').query('drug!="CTRL"').merge(e[['recording','segment','baseline','event_min','first_positive_frame']],on=['recording','segment'],validate='many_to_one')
    t['signal']=np.where(t.drug=='CAS',t.cell_rg,t.ld_ratio)
    t['change_percent']=100*(t.signal/t.baseline.where(t.baseline>0)-1)
    t.loc[t.frame<t.first_positive_frame, 'change_percent']=np.nan
    save('Fig2cfi_events',summarize(e,['drug','status'],'event_min'))
    save('Fig2cfi_response',summarize(t,['drug','frame'],'change_percent'))
    rates=load('event_rates').groupby(['drug','relative_min']).value.agg(n='count',mean='mean',q25=lambda x:x.quantile(.25),q75=lambda x:x.quantile(.75))
    save('Fig2cfi_rates',rates.reset_index())
    ep=load('endpoints')
    assert len(ep)==2938
    recordings=load('movies')
    assert recordings.condition.value_counts().to_dict()=={'CTRL':4,'VRC':3,'AMB':3,'CAS':3}
    assert int(known['count'].sum())==3413
    assert np.array_equal(recordings.recording.map(ep.groupby('recording').size()),recordings.segments)
    sub=ep.query('recording in ["N13","N20","N18"]')
    assert len(sub)==828
    save('ED3d',summarize(sub,['recording','group'],'value'))
    means=summarize(ep,['condition','recording','group'],'value')
    comp=means.merge(load('movie_means'),on=['recording','group'])
    assert len(comp)==22 and np.allclose(comp['mean'],comp.mean_endpoint_fold)
    assert np.array_equal(comp['count'],comp.n_segments)
    assert len(load('movie_means').dropna(subset=['mean_endpoint_fold']))==len(comp)
    assert set(comp.recording)==set(recordings.query('condition != "CTRL"').recording)
    all_groups=load('composition').query('group!="U"')[['drug','recording','group']].rename(columns={'drug':'condition'})
    return save('Fig3d_ED3f',all_groups.merge(means,how='left',on=['condition','recording','group']))

def concentration():
    d=load('dose_fields')
    assert np.allclose(d.raw/d.CTRL_reference,d.fold)
    save('Fig4b',summarize(d,['drug','dose'],'fold'))
    c=load('dose_cells').sort_values(['drug','dose','value'])
    assert (c.value>=0).all() and np.allclose(c.groupby(['drug','dose']).weight.sum(),1)
    c['cdf']=c.groupby(['drug','dose']).weight.cumsum()
    save('Fig4cde_cdf',c)
    # Invert the equal-field empirical CDF, retaining exact zeros.
    rows=[]
    for (drug,dose),g in c.groupby(['drug','dose']):
        for q in [.25,.5,.75]:
            rows.append((drug,dose,q,g.loc[g.cdf>=q,'value'].iloc[0]))
    return save('Fig4cde_quantiles',pd.DataFrame(rows,columns=['drug','dose','quantile','value']))

def counts():
    a=load('cell_counts')
    assert a.field_id.nunique()==len(a)==108
    b=a[a.example_column.notna()]
    assert len(b)==20
    mins=b.loc[b.groupby('condition').accepted_cells.idxmin()].assign(row='Min')
    maxs=b.loc[b.groupby('condition').accepted_cells.idxmax()].assign(row='Max')
    save('ED4c',pd.concat([mins,maxs]))
    save('ED4d_fields',summarize(b,['condition'],'accepted_cells'))
    batch=summarize(a,['condition','batch'],'accepted_cells')
    batch['CV_pct']=100*batch['std']/batch['mean']
    assert len(batch)==24
    save('ED4d_batches',batch)
    save('ED4d_medians',batch.groupby('condition').CV_pct.median().reset_index())
    g=load('growth_control')
    save('ED4a',summarize(g.query('time_h<=24.1'),['strain','condition','time_h'],'OD_corrected'))
    fields=load('time_fields')
    save('Fig5b',compare(fields,['display_drug','author_round_end_min','nominal_minute','metric'],'condition','normalized_value','CTRL'))
    od=load('growth_90028').query('within_24h_display')
    save('Fig5c',summarize(od,['drug','dose','nominal_minutes'],'processed_OD'))
    times=load('response_times')
    curves=load('response_inputs')
    for row in times.itertuples():
        if row.feature=='OD':
            w=od[od.drug.eq(row.drug)].groupby(['minutes_from_first_read','dose']).processed_OD.mean().unstack()
            h=w.index[w[row.dose]<=w[0.0]*.5][0]/60
            assert np.isclose(h,row.response_time_h)
        else:
            g=curves[(curves.drug==row.drug)&(curves.feature==row.feature)]
            ratio=g.mean_CTRL_fold
            hit=(ratio<=.5) if row.response_direction=='decrease' else abs(ratio-1)>=.5
            first=g.loc[hit,'author_round_end_min'].min()
            if row.status=='not_reached':
                assert pd.isna(first) and pd.isna(row.response_group_end_min)
            else:
                assert first==row.response_group_end_min==60*row.plotted_hours
    save('Fig5d',times)
    pi=load('pi_fields').query('primary_field_eligible')
    save('Fig5_PI',summarize(pi,['drug','concentration_ug_ml','nominal_h'],'percent'))
    save('ED5a_test',compare(load('lysis').assign(metric='lysis_percent'),['metric'],'drug','percent','CTRL'))
    save('ED5a',summarize(load('lysis'),['drug','dose'],'percent'))
    return batch

def channels():
    a=load('channels')
    rows=[]
    for col in ['cell_total','within_cell_CV','brightest_5pct_fraction']:
        z=a.pivot(index=['field_id','cell_id'],columns='channel',values=col).dropna()
        assert len(z)==493
        # Match input cells for aggregation. The specified test ignores pairing between channel means.
        paired=z.groupby(level='field_id').mean()
        assert len(paired)==4
        rows.append([col,len(z),len(paired),z.R.median(),z.G.median(),ttest_ind(paired.R,paired.G,equal_var=True,alternative='two-sided').pvalue])
    r=pd.DataFrame(rows,columns=['metric','paired_cells','paired_fields','median_red','median_green','p']).sort_values('p')
    return save('ED6c',r)

def exposure():
    a=load('rf_scores')
    rows=[]
    for (drug,family,strain),g in a.groupby(['drug','feature_set','strain']):
        g=g.reset_index(drop=True).rename(columns={'label':'y'})
        result,_=measure(g,g.score.to_numpy(),g.prediction.to_numpy(),dict(drug=drug,feature_set=family))
        rows.extend(result)
    keys=['drug','feature_set','strain']
    r=pd.DataFrame(rows).groupby(keys+['block'])[['balanced_accuracy','auc']].mean().groupby(keys).mean().reset_index()
    save('Fig6d_by_strain',r)
    save('RF_oob',summarize(load('oob'),['drug','trees'],'balanced_error'))
    save('Fig6b',summarize(load('importance'),['drug','group'],'importance_percent'))
    save('RF_rank',summarize(load('rank_accuracy'),['drug','value'],'balanced_accuracy'))
    save('Fig6c',summarize(load('radar'),['drug','feature_class'],'fold'))
    save('Fig6e',load('embedding').groupby(['drug','group'],dropna=False).size().rename('fields').reset_index())
    return save('Fig6d',r.groupby(['drug','feature_set'])[['balanced_accuracy','auc']].mean().reset_index())

def benchmark():
    # Sufficient statistics per held-out fold allow all overlapping triplets to be recomputed.
    groups={}
    for (method,stage,drug,held),g in load('partitions').groupby(['method','dataset','drug','outer_held']):
        a=aggregate(g)
        e=a.loc[a.evaluable,'interval_error'].to_numpy(float)
        exact=a[a.exact_point_evaluable]
        x=np.log2(exact.original_BMD_MIC.to_numpy(float))
        y=np.log2(exact.consensus_MIC.to_numpy(float))
        block=groups.setdefault((method,stage),{}).setdefault(drug,[])
        block.append([len(e),(e<=1+1e-9).sum(),e.sum(),e@e,len(x),x.sum(),x@x,(x-y)@(x-y)])
    details=[]
    for (method,stage),g in groups.items():
        a=np.asarray(list(product(g['VRC'],g['AMB'],g['CAS']))).sum(axis=1)
        assert len(a)==1584
        n,hit,err,sse,k,sx,sxx,res=a.T
        total=sxx-sx**2/np.maximum(k,1)
        r2=1-np.divide(res,total,out=np.full_like(res,np.nan),where=(k>=2)&(total>1e-12))
        details.append(pd.DataFrame(dict(method=method,stage=stage,triplet=np.arange(1,len(n)+1),EA1=100*hit/n,MAE=err/n,RMSE=np.sqrt(sse/n),R2=r2)))
    full=save('Fig6f_ED8a_partitions',pd.concat(details))
    summary=full.groupby(['method','stage'])[['EA1','MAE','RMSE','R2']].mean().reset_index()
    return save('Fig6f_ED8a',summary)

def mic():
    pairs=load('mic_pairs')
    assert len(pairs)==36 and pairs.EA1.sum()==33
    assert np.array_equal(pairs.interval_error<=1+1e-9,pairs.EA1)
    save('ED8b',summarize(pairs,['drug'],'interval_error'))
    c=pairs.query('category_resolved')
    assert len(c)==32
    matrices=[]
    for name,b in [('All',c),*c.groupby('drug')]:
        table=pd.crosstab(b.BMD_category,b.MLP_category).reindex(index=list('SIR'),columns=list('SIR'),fill_value=0)
        for ref,row in table.iterrows():
            for pred,v in row.items():
                matrices.append((name,ref,pred,v,row.sum(),100*v/row.sum() if row.sum() else np.nan))
    save('ED8d',pd.DataFrame(matrices,columns=['drug','BMD','MLP','count','denominator','percent']))
    a=load('omissions')
    a['EA1']=a.EA1.astype(float)
    unit=a.groupby(['method','drug','strain','profile_id']).EA1.mean().groupby(['method','drug','strain']).mean().reset_index()
    agg=summarize(pd.concat([unit,unit.assign(drug='All')]),['method','drug'],'EA1')
    assert np.isclose(agg.query('drug=="All" and method=="MLP"')['mean'].item(),.9020408163265307)
    return save('ED8c',agg)

def temperature():
    a=load('temperature_fields')
    a=pd.concat([a.query('drug!="CTRL"')]+[a.query('drug=="CTRL"').assign(drug=k) for k in ['VRC','AMB','CAS']])
    keys=['temperature_C','drug','dose_ug_ml']
    a['signal']=np.where(a.drug=='CAS',a.cell_RG_fold,a.G_ld_over_nonld_mean_fold)
    save('ED9bd',a.groupby(keys)[['signal','accepted_cells']].agg(['count','mean','std']).reset_index().pipe(flat))
    od=load('temperature_od')
    od=pd.concat([od.query('drug!="CTRL"')]+[od.query('drug=="CTRL"').assign(drug=k) for k in ['VRC','AMB','CAS']])
    save('ED9e',summarize(od,keys,'corrected_OD600'))
    m=load('temperature_mic').pivot(index='drug',columns='temperature_C',values='category')
    assert (m[30]==m[35]).all()
    return save('ED9c',m.reset_index())

def flat(df):
    df.columns=['_'.join(str(x) for x in key if x) for key in df.columns]
    return df

def clinical():
    """Use stored cohort summaries and keep individual examples separate."""
    for name in ['Fig7b_species','Fig7c_ED10','ED10_splits','ED10b']:
        save(name,load('summary_'+name))
    examples=load('clinical_examples')
    assert examples.example.nunique()==len(examples)==12
    assert examples.groupby(['species','drug_class']).size().eq(1).all()
    return save('clinical_examples',examples)

TASKS=[spatial,dynamics,concentration,counts,channels,exposure,benchmark,mic,temperature,clinical]
