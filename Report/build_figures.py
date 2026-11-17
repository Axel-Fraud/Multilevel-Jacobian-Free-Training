"""Regenerate compact report figures from saved numerical results; no retraining."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
C={'Implicit':'#233B6E','Fine JFB':'#D55E00','Adaptive JFB':'#8E5EA2','MLMC-JFB':'#009E73','Coarse JFB':'#CC79A7'}
plt.rcParams.update({'font.family':'DejaVu Serif','mathtext.fontset':'stix','font.size':9,
    'axes.titlesize':10,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,
    'legend.fontsize':7,'lines.linewidth':1.6,'lines.markersize':3.5,
    'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#94A3B8',
    'grid.color':'#CBD5E1','grid.alpha':.45,'pdf.fonttype':42})
def save(fig,name):
    for ext in ('pdf','png'):fig.savefig(OUT/f'{name}.{ext}',dpi=300,bbox_inches='tight',pad_inches=.035)
    plt.close(fig)
e=json.loads((ROOT/'Results/P2_estimator.json').read_text())
fig,ax=plt.subplots(1,2,figsize=(6.6,2.35),layout='constrained')
ax[0].semilogy(e['levels'][1:],e['coupled_variance'],'o-',color=C['MLMC-JFB'],label='Coupled')
ax[0].semilogy(e['levels'][1:],e['independent_variance'],'s--',color='#E69F00',label='Independent')
ax[0].set(title='(a) Correction variance',xlabel='Fine-level iteration budget',ylabel='Trace of covariance')
for method in ('Fine JFB','MLMC-JFB'):
    x=np.array(e['modeled_work'][method]);y=np.array(e['mse'][method]);b=np.array(e['mse_approx_95ci'][method])
    ax[1].loglog(x,y,'o-',color=C[method],label=method)
    ax[1].fill_between(x,y-b,y+b,color=C[method],alpha=.12)
ax[1].set(title='(b) Estimator error and work',xlabel='Modeled work per estimate',ylabel='Mean-squared update error')
for a in ax:a.legend();a.grid(True,which='major')
save(fig,'Estimator_Analysis')
rows=list(csv.DictReader((ROOT/'Results/P3_training.csv').open()))
fig,ax=plt.subplots(1,2,figsize=(6.6,2.5),layout='constrained')
for method in C:
    hs=[[r for r in rows if r['method']==method and int(r['seed'])==seed] for seed in (11,22,33)]
    loss=np.array([[float(r['validation_loss']) for r in h] for h in hs])
    for a,key in zip(ax,('step','modeled_work')):
        x=np.mean([[float(r[key]) for r in h] for h in hs],axis=0)
        if key=='modeled_work':x=x/1e8
        ls='--' if method=='Adaptive JFB' else (':' if method=='Coarse JFB' else '-')
        a.semilogy(x,loss.mean(axis=0),color=C[method],ls=ls,label=method)
        a.fill_between(x,loss.min(axis=0),loss.max(axis=0),color=C[method],alpha=.1)
ax[0].set(title='(a) Convergence per update',xlabel='SGD updates',ylabel='Validation loss')
ax[1].set(title='(b) Convergence per unit work',xlabel=r'Modeled training work ($10^8$ units)',ylabel='Validation loss')
for a in ax:a.legend(ncol=2,fontsize=6.6);a.grid(True,which='major')
save(fig,'Training_Performance')
m=np.load(ROOT/'Results/P4_maze.npz');r=json.loads((ROOT/'Results/P5_robustness.json').read_text())
fig,ax=plt.subplots(1,2,figsize=(6.6,2.4),layout='constrained')
ax[0].set_facecolor('#17223B')
im=ax[0].imshow(np.ma.masked_where(~m['open_mask'],m['value']),cmap='viridis',vmin=0,vmax=1)
path=m['path'];ax[0].plot(path[:,1],path[:,0],color='#FB7185',lw=.8)
ax[0].scatter([1,len(m['value'])-2],[1,len(m['value'])-2],c=['white','#FACC15'],s=9,zorder=4)
ax[0].set(title='(a) Bellman fixed-point planning',xticks=[],yticks=[])
cb=fig.colorbar(im,ax=ax[0],shrink=.8,pad=.02);cb.set_label('Discounted value',fontsize=8);cb.ax.tick_params(labelsize=7)
gain=np.array(r['gain_matrix']);im=ax[1].imshow(gain,cmap='PuBuGn',aspect='auto',vmin=1,vmax=9)
ax[1].set_xticks(range(6),[f'{q:g}' for q in r['q_values']]);ax[1].set_yticks(range(5),r['base_budgets'])
ax[1].set(title='(b) Multilevel hierarchy sensitivity',xlabel='Contraction bound q',ylabel='Base iteration budget')
for i in range(5):
    for j in range(6):ax[1].text(j,i,f'{gain[i,j]:.1f}',ha='center',va='center',fontsize=7,color='white' if gain[i,j]>5 else '#202B40')
cb=fig.colorbar(im,ax=ax[1],shrink=.8,pad=.02,ticks=[1,3,5,7,9]);cb.set_label('Modeled-work gain',fontsize=8);cb.ax.tick_params(labelsize=7)
save(fig,'Planning_and_Sensitivity')
print('Generated three compact report figures from saved data.')
