"""Shared rendering in physical points. Plot calculations live in the notebooks."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox
from matplotlib.ticker import ScalarFormatter
from scipy.stats import ttest_ind, gaussian_kde
from IPython.display import display, Image
from PIL import Image as Raster
from .io_data import ROOT, OUT, load, check
from . import panels

# Use a locally licensed Arial installation when available.
if os.getenv('FIGURE_FONT_DIR'):
    for f in Path(os.environ['FIGURE_FONT_DIR']).glob('arial*.ttf'):
        font_manager.fontManager.addfont(str(f))
plt.rcParams.update({
    'font.family':'sans-serif','font.sans-serif':['Arial','Liberation Sans','DejaVu Sans'],
    'font.size':6, 'axes.labelsize':6, 'axes.titlesize':6, 'axes.titlepad':3,
    'axes.labelpad':2, 'axes.edgecolor':'#111111', 'text.color':'#111111',
    'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,
    'legend.fontsize':5.5,'legend.frameon':False,'legend.borderpad':.15,
    'legend.handlelength':1.2,'legend.handletextpad':.4,'legend.columnspacing':.8,
    'legend.labelspacing':.25, 'mathtext.default':'regular',
    'lines.linewidth':.8, 'lines.markersize':2.5, 'lines.markeredgewidth':.35,
    'grid.color':'#dce2e6','grid.linewidth':.38,'patch.linewidth':.5,'svg.fonttype':'none','svg.hashsalt':'candida-ast',
    **{axis+'tick.'+k:v for axis in ('x','y') for k,v in
       [('labelsize',5),('major.size',1.8),('major.width',.5),('major.pad',1.8)]}
})
C=dict(CTRL='#92999e',VRC='#3b79a5',AMB='#c96b65',CAS='#8d77af',
       H='#cc7379',B='#559bc0',Y='#9aa4a6')
species_colors={'albicans':'#4c78a8','auris':'#e66a4b','tropicalis':'#e69f00',
                'metapsilosis':'#009e73','parapsilosis':'#009e73'}
D=['VRC','AMB','CAS']
ALL=['CTRL']+D
H=['H','B','Y']
morph=['Hyphae','Buds','Yeast']

def table(k):
    return pd.read_csv(OUT/(k+'.csv'),dtype={'strain':str,'isolate':str})

def chart(width,height,projection=None):
    """Width and height of the data frame, in pt. Labels add outside margins."""
    fig=plt.figure(figsize=(width/72,height/72),layout='none',dpi=432)
    ax=fig.add_axes([0,0,1,1],projection=projection)
    ax.set_gid('plot-frame')
    return ax

def show(group,plots,cols=None):
    """Write each independent graph and embed a row-aligned preview of its output."""
    folder=OUT/'subplots'
    folder.mkdir(parents=True,exist_ok=True)
    images=[]
    for label,ax in plots:
        stem=group+('_'+label if label else '')
        fig=ax.figure
        # Explicit frame sizes stay fixed when tick labels or legends change.
        fig.canvas.draw()
        frame=ax.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
        renderer=fig.canvas.get_renderer()
        boxes=[fig.get_tightbbox(renderer)]
        for axis in (ax.xaxis,ax.yaxis):
            if axis.label.get_text() and axis.label.get_visible():
                boxes.append(axis.label.get_window_extent(renderer).transformed(fig.dpi_scale_trans.inverted()))
        bounds=Bbox.union(boxes).padded(4/72)
        opts=dict(bbox_inches=bounds,facecolor='white',dpi=432)
        fig.savefig(folder/(stem+'.svg'),metadata={'Date':None},**opts)
        png=folder/(stem+'.png')
        fig.savefig(png,**opts)
        plt.close(fig)
        with Raster.open(png) as image:
            images.append((image.convert('RGB'),round((bounds.y1-frame.y1)*432)))
    cols=cols or len(images)
    rows=[images[i:i+cols] for i in range(0,len(images),cols)]
    widths=[max(pic.width for pic,top in images[i::cols]) for i in range(cols)]
    above=[max(top for pic,top in row) for row in rows]
    below=[max(pic.height-top for pic,top in row) for row in rows]
    gap=20
    grid=Raster.new('RGB',(sum(widths)+gap*(cols-1),sum(above)+sum(below)+gap*(len(rows)-1)),'white')
    y=0
    for row,up,down in zip(rows,above,below):
        x=0
        for (pic,top),width in zip(row,widths):
            grid.paste(pic,(x+(width-pic.width)//2,y+up-top))
            x+=width+gap
        y+=up+down+gap
    grid.thumbnail((2020,2400),Raster.Resampling.LANCZOS)
    path=OUT/'panels'/(group+'.png')
    path.parent.mkdir(parents=True,exist_ok=True)
    grid.save(path)
    display(Image(filename=str(path),width=min(990,round(grid.width*.62)),embed=True))

def top_legend(ax,ncol=2,**kw):
    return ax.legend(loc='lower center',bbox_to_anchor=(.5,1.02),ncol=ncol,borderaxespad=0,**kw)

def ut(k):
    return 'Untreated' if k=='CTRL' else k

def abbr(s):
    return {'Ctr8':'08','Crs5':'05'}.get(s,s)

def signal(k):
    return 'cell fluo.' if k=='CAS' else 'LD fluo. ratio'

def norm(k,mean=False):
    return ('Normalised mean ' if mean else 'Normalised ')+signal(k)

def stars(p):
    return '*'*sum(p<t for t in [.05,.01,.001,.0001])

def bracket(ax,x1,x2,y,h,text,col='#344a53'):
    if text:
        ax.plot([x1,x1,x2,x2],[y-h,y,y,y-h],color=col,lw=.4,clip_on=False)
        ax.text((x1+x2)/2,y,text,ha='center',va='bottom',fontsize=6)

def pair(ax,data,key,control,col,drug,label,*,ticks=None,limits=None,short=False):
    """Field-level IQR, arithmetic mean, sample SD and independent two-sided test."""
    data=[data.loc[mask,col].dropna().to_numpy() for mask in
          (data[key].eq(control),data[key].ne(control))]
    for i,(y,c) in enumerate(zip(data,[C['CTRL'],C[drug]])):
        lo,hi=np.percentile(y,[25,75])
        ax.bar(i,hi-lo,.43,bottom=lo,facecolor=to_rgba(c,.17),edgecolor=c,lw=.52)
        ax.hlines(y.mean(),i-.21,i+.21,color='#344a53',lw=.62)
        ax.errorbar(i,y.mean(),y.std(ddof=1),capsize=1.45,color='#344a53',lw=.5)
        x=i+np.random.default_rng(i).uniform(-.19,.19,len(y))
        ax.scatter(x,y,s=6.25,color=c,alpha=.93,edgecolors='white',linewidth=.18,zorder=3)
    ax.set(xticks=[0,1],xticklabels=['UT' if short else 'Untreated',drug],ylabel=label,xlim=(-.58,1.58))
    ax.tick_params(axis='x',labelsize=5.8)
    if ticks is not None:
        ax.set_yticks(ticks)
    p=ttest_ind(*data,equal_var=True,alternative='two-sided').pvalue
    lo,hi=ax.get_ylim()
    if limits:ax.set_ylim(*limits)
    elif stars(p):ax.set_ylim(lo,hi+.22*(hi-lo))
    lo,hi=ax.get_ylim()
    level=max(np.max(z) for z in data)
    y=max(level+.055*(hi-lo),hi-.115*(hi-lo))
    bracket(ax,0,1,y,.031*(hi-lo),stars(p),C[drug])

def series(ax,d,x,y,c,label,style='-',points=True,open_marker=False):
    a=d.groupby(x)[y].agg(['mean','std'])
    if points:
        offset=np.random.default_rng(0).uniform(-.09,.09,len(d))*np.diff(a.index).min()
        ax.scatter(d[x]+offset,d[y],s=4,alpha=.6,color=c,edgecolors='none')
    ax.errorbar(a.index,a['mean'],a['std'],fmt=style+'o',color=c,mfc='white' if open_marker else c,
                markersize=2.4,capsize=1.2,elinewidth=.48,lw=.6,label=label)

def box_style(ax,values,pos,color,width=.5,points=True):
    style={'color':color,'linewidth':.55}
    ax.boxplot(values,positions=[pos],widths=width,showfliers=False,boxprops=style,
               medianprops={'color':'#20252b','linewidth':.65},whiskerprops=style,capprops=style)
    if points:
        x=pos+np.random.default_rng(int(100*(pos+1))).uniform(-width*.33,width*.33,len(values))
        ax.scatter(x,values,color=color,s=4.5,alpha=.8,edgecolor='none',zorder=4)

def violin(ax,y,i,c):
    y=np.asarray(pd.Series(y).dropna())
    if not len(y):return
    if len(y)>2 and np.ptp(y)>0:
        body=ax.violinplot([y],positions=[i],widths=.85,showextrema=False)['bodies'][0]
        body.set(facecolor=to_rgba(c,.63),edgecolor='#222',linewidth=.48,alpha=None)
    ax.hlines(np.median(y),i-.24,i+.24,color='#222',lw=.63,zorder=5)

def doses(ax,levels):
    labels=['0' if not v else '$2^{%d}$'%round(np.log2(v)) for v in levels]
    ax.set(xticks=range(len(labels)),xticklabels=labels,xlabel='Concentration (µg/mL)')
