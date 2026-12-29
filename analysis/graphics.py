"""Small shared plotting functions for the standalone figure notebooks."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from IPython.display import display, Image
import numpy as np
import pandas as pd
from scipy.stats import ttest_ind, gaussian_kde
from .io_data import load, check, OUT, ROOT
from . import panels

import hashlib
from IPython.display import Markdown
from matplotlib.lines import Line2D
from matplotlib.ticker import ScalarFormatter
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Liberation Sans','DejaVu Sans'],
    'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'black','font.size':9,
    'axes.titlesize':10,'legend.fontsize':8,'legend.frameon':False,'axes.titleweight':'normal','mathtext.default':'regular',
    'xtick.major.size':3,'ytick.major.size':3,'axes.linewidth':.75,'lines.linewidth':1.1,'xtick.labelsize':8,'ytick.labelsize':8})
C=dict(CTRL='#92999e',VRC='#3b79a5',AMB='#c96b65',CAS='#8d77af',
         H='#cc7379',B='#559bc0',Y='#9aa4a6')
species_colors={'albicans':'#4c78a8','auris':'#e66a4b','tropicalis':'#e69f00','metapsilosis':'#009e73','parapsilosis':'#009e73'}
D=['VRC','AMB','CAS']
ALL=['CTRL']+D
H=['H','B','Y']
morph=['Hyphae','Buds','Yeast']
def table(k):
    return pd.read_csv(OUT/(k+'.csv'),dtype={'strain':str,'isolate':str})
def grid(n=1,m=1,w=3.3,h=2.6,**kw):
    fig,ax=plt.subplots(n,m,figsize=(m*w,n*h),layout=None if kw.get('subplot_kw',{}).get('projection')=='3d' else 'constrained',squeeze=False,**kw)
    return fig,ax.ravel()
def emit(fig,name):
    panel_letters(fig,name)
    folder=OUT/'panels'
    folder.mkdir(exist_ok=True,parents=True)
    file=folder/(name+'.png')
    fig.savefig(file,dpi=135,facecolor='white',bbox_inches='tight',pad_inches=.08)
    plt.close(fig)
    display(Image(filename=str(file),width=min(1000,int(fig.get_figwidth()*110))))
def stars(p):
    return '*'*sum(p<t for t in [.05,.01,.001,.0001])
def fieldbox(ax,arrays,labels,colors,ylabel='',compare=False):
    data=[np.asarray(pd.Series(z).dropna(),float) for z in arrays]
    for i,(y,c) in enumerate(zip(data,colors)):
        if not len(y):continue
        lo,hi=np.percentile(y,[25,75])
        ax.bar(i,hi-lo,.57,bottom=lo,facecolor=to_rgba(c,.18),edgecolor=c,lw=.85)
        ax.hlines(y.mean(),i-.28,i+.28,color='#344a53',lw=1.1)
        if len(y)>1:ax.errorbar(i,y.mean(),y.std(ddof=1),capsize=3,color="#344a53",lw=1)
        ax.scatter(i+np.random.default_rng(i).uniform(-.18,.18,len(y)),y,s=18,facecolors=c,
                   alpha=.8,edgecolors='white',linewidth=.35,zorder=3)
    ax.set(xticks=range(len(labels)),xticklabels=labels,ylabel=ylabel,xlim=(-.6,len(labels)-.4))
    if compare:
        p=ttest_ind(*data,equal_var=True,alternative='two-sided').pvalue
        if stars(p):
            lo,hi=ax.get_ylim()
            ax.set_ylim(lo,hi+.18*(hi-lo))
            bracket(ax,0,1,hi+.06*(hi-lo),.03*(hi-lo),stars(p),C[labels[-1]])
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
    if points:ax.scatter(d[x],d[y],s=11,alpha=.42,color=c,edgecolors='none')
    ax.errorbar(t,a['mean'],a['std'],fmt=style+'o',color=c,mfc='white' if open_marker else c,
                markersize=3.5,capsize=2,label=label)
def plate(key):
    """Show the published layout independently of the recalculations below."""
    directory=ROOT/'figures'
    row=pd.read_csv(directory/'index.csv').set_index('figure').loc[key]
    path=directory/(key+'.png')
    with path.open('rb') as fh:
        if hashlib.file_digest(fh,'sha256').hexdigest()!=row.png_sha256:
            raise ValueError(f'Figure checksum mismatch for {key}')
    title='Extended Data Fig. '+key[2:] if key.startswith('ED') else 'Fig. '+key[3:]
    display(Markdown('### '+title))
    display(Image(filename=str(path),width=420 if key=='ED10b' else 1040,embed=True))
def ut(k):
    return 'Untreated' if k=='CTRL' else k
def abbr(s):
    return {'Ctr8':'08','Crs5':'05'}.get(s,s)
def signal(k):
    return 'cell fluo.' if k=='CAS' else 'LD fluo. ratio'
def norm(k,mean=False):
    return ('Normalised mean ' if mean else 'Normalised ')+signal(k)
def doses(ax,x):
    idx=list(range(len(x)))
    if len(x)>7:idx=[0,1,3,5,7] if x[-1]!=4 else [0,1,3,5,6,7]
    labels=['0' if not x[i] else '$2^{%d}$'%round(np.log2(x[i])) for i in idx]
    ax.set(xticks=idx,xticklabels=labels,xlabel='Concentration (µg/mL)')
def legend(fig,ax,ncols):
    handles,labels=ax.get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside upper center',ncol=ncols)
def mark(ax,letter):
    f=ax.text2D if hasattr(ax,'text2D') else ax.text
    f(-.17,1.055,letter,transform=ax.transAxes,weight='bold',size=11,va='bottom',ha='right')
def panel_letters(fig,name):
    if not name.startswith(('Fig','ED')):return
    if name=='Fig2beh': items=zip(range(3),'beh')
    elif name=='Fig2cfi': items=zip([0,2,4],'cfi')
    elif name=='ED2a-h':items=zip(range(0,24,3),'abcdefgh')
    else:items=[(0,name[-1])]
    for ix,letter in items:mark(fig.axes[ix],letter)
def bracket(ax,x1,x2,y,h,text,col='#344a53'):
    if text:
        ax.plot([x1,x1,x2,x2],[y-h,y,y,y-h],color=col,lw=.75,clip_on=False)
        ax.text((x1+x2)/2,y,text,ha='center',va='bottom',color='black',fontsize=9)
def box_style(ax,values,pos,color,width=.5,points=True):
    style={'color':color,'linewidth':.9}
    ax.boxplot(values,positions=[pos],widths=width,showfliers=False,boxprops=style,
        medianprops={'color':'#20252b'},whiskerprops=style,capprops=style)
    if points:
        ax.scatter(pos+np.random.default_rng(int(100*(pos+1))).uniform(-width*.33,width*.33,len(values)),values,
                   color=color,s=12,alpha=.73,edgecolor='none',zorder=4)
