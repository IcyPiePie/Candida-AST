"""Small shared plotting functions for the standalone figure notebooks."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from IPython.display import display, Image
import numpy as np
import pandas as pd
from scipy.stats import ttest_ind, gaussian_kde
from .io_data import load, check, OUT
from . import panels

plt.rcParams.update({'axes.spines.top':False, 'axes.spines.right':False,
    'font.size':9,'axes.titlesize':10,'axes.titleweight':'bold','axes.linewidth':.8,
    'legend.fontsize':8,'legend.frameon':False,'axes.labelcolor':'#253445',
    'xtick.major.size':3,'ytick.major.size':3,'lines.linewidth':1.4})
D=['VRC','AMB','CAS']
ALL=['CTRL']+D
H=['H','B','Y']
morph=['Hyphae','Buds','Yeast']
C=dict(zip(ALL+H,['#86919f','#367eb2','#d75952','#7752a4','#b74e68','#3d8baa','#868e98']))
def table(k):
    return pd.read_csv(OUT/(k+'.csv'),dtype={'strain':str,'isolate':str})
def grid(n=1,m=1,w=3.3,h=2.6,**kw):
    fig,ax=plt.subplots(n,m,figsize=(m*w,n*h),layout='constrained',squeeze=False,**kw)
    return fig,ax.ravel()
def emit(fig,name):
    folder=OUT/'panels'
    folder.mkdir(exist_ok=True,parents=True)
    file=folder/(name+'.png')
    fig.savefig(file,dpi=135,facecolor='white')
    plt.close(fig)
    display(Image(filename=str(file),width=min(1000,int(fig.get_figwidth()*110))))
def stars(p):
    return '*'*sum(p<t for t in [.05,.01,.001,.0001])
def fieldbox(ax,arrays,labels,colors,ylabel='',compare=False):
    data=[np.asarray(pd.Series(z).dropna(),float) for z in arrays]
    for i,(y,c) in enumerate(zip(data,colors)):
        if not len(y):continue
        lo,hi=np.percentile(y,[25,75])
        ax.bar(i,hi-lo,.57,bottom=lo,facecolor=to_rgba(c,.18),edgecolor=c,lw=1.1)
        ax.hlines(y.mean(),i-.28,i+.28,color=c,lw=1.7)
        if len(y)>1:ax.errorbar(i,y.mean(),y.std(ddof=1),capsize=3,color=c,lw=1)
        ax.scatter(i+np.random.default_rng(i).uniform(-.18,.18,len(y)),y,s=18,facecolors=c,
                   alpha=.8,edgecolors='white',linewidth=.35,zorder=3)
    ax.set(xticks=range(len(labels)),xticklabels=labels,ylabel=ylabel,xlim=(-.6,len(labels)-.4))
    if compare:
        p=ttest_ind(*data,equal_var=True,alternative='two-sided').pvalue
        if stars(p):
            lo,hi=ax.get_ylim()
            ax.set_ylim(lo,hi+.18*(hi-lo))
            ax.text(.5,.91,stars(p),transform=ax.transAxes,ha='center',weight='bold',size=11)
def pair(ax,data,key,control,col,drug,label):
    fieldbox(ax,[data.loc[data[key].eq(control),col],data.loc[~data[key].eq(control),col]],
             ['UT',drug],[C['CTRL'],C[drug]],label,True)
def violin(ax,y,i,c,points=True):
    y=np.asarray(pd.Series(y).dropna())
    if not len(y):return
    if len(y)>2 and np.ptp(y)>0:
        body=ax.violinplot([y],positions=[i],widths=.8,showextrema=False)['bodies'][0]
        body.set_facecolor(c);body.set_edgecolor(c);body.set_alpha(.34)
    if points:
        ax.scatter(i+np.random.default_rng(int(i*100)).uniform(-.22,.22,len(y)),y,s=5,
                   alpha=.52,color=c,edgecolor='none')
    ax.hlines(np.median(y),i-.29,i+.29,color='#243547',lw=1.2,zorder=5)
def series(ax,d,x,y,c,label,style='-',points=True,open_marker=False):
    a=d.groupby(x)[y].agg(['mean','std'])
    t=a.index.to_numpy()
    if points:ax.scatter(d[x],d[y],s=11,alpha=.42,c=c,edgecolors='none')
    ax.errorbar(t,a['mean'],a['std'],fmt=style+'o',color=c,mfc='white' if open_marker else c,
                markersize=3.5,capsize=2,label=label)
def signal(k):
    return 'Cell fluorescence' if k=='CAS' else 'LD fluorescence ratio'
def doses(ax,x):
    ax.set(xticks=range(len(x)),xticklabels=[f'{v:.4g}' for v in x],xlabel='Concentration (µg/mL)')
    ax.tick_params(axis='x',rotation=40)
