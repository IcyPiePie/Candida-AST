"""Optional UMAP refit on the complete positive-dose AMB and CAS field summaries."""
def project(drug):
    from .io_data import load,save
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    import numpy as np
    import umap
    assert drug in ['AMB','CAS']
    a=load('embedding_features').query('drug==@drug and dose>0').copy()
    x=np.array(a.filter(regex='^delta__'),dtype=float,order='F')
    assert x.shape[1]==8
    x=SimpleImputer(strategy='median',keep_empty_features=True,add_indicator=True).fit_transform(x)
    x=StandardScaler().fit_transform(x)
    settings=dict(n_neighbors=60,min_dist=.6,spread=1.,n_epochs=500,metric='euclidean',random_state=20261104,n_jobs=1,repulsion_strength=1.)
    a[['x','y']]=umap.UMAP(**settings).fit_transform(x)
    return save('UMAP_'+drug,a[['field_id','drug','dose','x','y']])
