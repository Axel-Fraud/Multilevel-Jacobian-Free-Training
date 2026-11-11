"""Experiment 3: matched neural training and honest cost comparisons.

Five methods, three independent training seeds, one common teacher/dataset,
fixed architecture/readout, same SGD learning rate and minibatch schedule.
Fine JFB is a fixed-64-step baseline; Adaptive JFB is the stronger variable-
accuracy baseline. Time and arithmetic estimates are reported separately.
Validation work and pilot work are INCLUDED in measured time; validation
work is EXCLUDED from the training-only operation proxy and labeled so.
"""
import csv,time
import numpy as np
from core import *
from style import *
STEPS=600
SEEDS=(11,22,33)
BATCH=64
LR=.035
EVALUATE_EVERY=20
PILOT_EVERY=50

def train(method,seed,net,x,y,xv,yv,teacher):
    rng=np.random.default_rng(seed)
    B=np.random.default_rng(seed+900).normal(scale=.08,size=teacher.shape)
    # Fixed batch schedule across methods; a separate RNG samples MLMC levels.
    ids=np.random.default_rng(seed+700).integers(len(x),size=(STEPS,BATCH))
    work=0;fwtotal=0;bwtot=0;solves=0;rows=[];start=time.perf_counter()
    for step in range(STEPS+1):
        if step%EVALUATE_EVERY==0:
            loss=net.loss(xv,yv,B)
            rows.append(dict(method=method,seed=seed,step=step,validation_loss=float(loss),
                modeled_work=work,elapsed_seconds=time.perf_counter()-start,
                forward_evaluations=fwtotal,local_backwards=bwtot,adjoint_solves=solves))
        if step==STEPS:break
        if method=="MLMC-JFB" and step%PILOT_EVERY==0:
            pi=np.random.default_rng(seed+step+1000).integers(len(x),size=128)
            prob,_=pilot(net,x[pi],y[pi],B)
            fwp=128*(int(LEVELS[-1])+len(LEVELS));bwp=128*len(LEVELS)
            fwtotal+=fwp;bwtot+=bwp;work+=work_units(net,4,fwp,bwp)
        xx,yy=x[ids[step]],y[ids[step]];n=len(xx);ss=0
        if method=="MLMC-JFB":samples,fw,bw=mlmc_samples(net,xx,yy,B,prob,rng)
        elif method=="Fine JFB":
            z=net.trajectory(xx,B,[64])[64];samples=net.jfb(z,xx,yy,B)
            fw=n*65;bw=n
        elif method=="Coarse JFB":
            z=net.trajectory(xx,B,[2])[2];samples=net.jfb(z,xx,yy,B)
            fw=n*3;bw=n
        elif method=="Adaptive JFB":
            z,calls,_=net.solve(xx,B,tol=1e-7);samples=net.jfb(z,xx,yy,B)
            fw=calls+n;bw=n
        elif method=="Implicit":
            z,calls,_=net.solve(xx,B,tol=1e-10);samples=net.implicit(z,xx,yy,B)
            fw=calls;bw=n;ss=n
        else:raise ValueError(method)
        grad=samples.mean(axis=0)
        if not np.all(np.isfinite(grad)):raise RuntimeError((method,seed,step))
        B-=LR*grad
        fwtotal+=fw;bwtot+=bw;solves+=ss
        work+=work_units(net,4,fw,bw,ss)
    return rows,B

def plot_results(rows,models,net,xv,yv):
    fig,axes=plt.subplots(2,2,figsize=(13,10),layout="constrained")
    summaries=[]
    for method in METHODS:
        histories=[[r for r in rows if r['method']==method and r['seed']==seed] for seed in SEEDS]
        loss=np.array([[r['validation_loss'] for r in h] for h in histories])
        mean=loss.mean(axis=0);low=loss.min(axis=0);high=loss.max(axis=0)
        for ax,key in zip(axes.flat[:3],["step","modeled_work","elapsed_seconds"]):
            xx=np.mean([[r[key] for r in h] for h in histories],axis=0)
            # Show all seed curves faintly; band is observed range, not a CI.
            for h in histories:ax.semilogy([r[key] for r in h],[r['validation_loss'] for r in h],color=C[method],alpha=.12,lw=1)
            ax.semilogy(xx,mean,color=C[method],label=method)
            ax.fill_between(xx,low,high,color=C[method],alpha=.07)
        finals=[h[-1] for h in histories]
        summaries.append(dict(method=method,final_loss_mean=float(mean[-1]),
            final_loss_min=float(low[-1]),final_loss_max=float(high[-1]),
            mean_work=float(np.mean([r['modeled_work'] for r in finals])),
            mean_seconds=float(np.mean([r['elapsed_seconds'] for r in finals]))))
    for ax,ttl,xlabel in zip(axes.flat[:3],['(a) Convergence per optimization step','(b) Convergence versus modeled work','(c) Convergence versus elapsed time'],
                             ['SGD updates','Training-only modeled arithmetic work','Elapsed seconds (includes validation + pilots)']):
        ax.set(title=ttl,xlabel=xlabel,ylabel="Validation mean squared loss / 2")
        ax.legend(fontsize=9,ncol=2);grid(ax)
    # End-point prediction plot for one declared seed; all methods included.
    targets=yv[:120];order=np.argsort(targets)
    axes[1,1].plot(targets[order],targets[order],"k--",lw=1.4,label="Identity")
    for method in METHODS:
        z,_,_=net.solve(xv[:120],models[f"{method}_{SEEDS[0]}"])
        axes[1,1].scatter(targets,z@net.w,s=16,alpha=.55,color=C[method],label=method)
    axes[1,1].set(title="(d) Equilibrium prediction accuracy",xlabel="Teacher target",ylabel="Equilibrium prediction")
    axes[1,1].legend(fontsize=8,ncol=2);grid(axes[1,1])
    title(fig,"Training performance of implicit and multilevel JFB methods",
      f"{len(SEEDS)} independent training seeds; {STEPS} SGD updates; shading denotes the observed range across seeds.")
    save(fig,"P3_Training_Comparison")
    return summaries

def main():
    setup();net,x,y,xv,yv,teacher=dataset()
    rows=[];models={}
    for seed in SEEDS:
        for method in METHODS:
            history,B=train(method,seed,net,x,y,xv,yv,teacher)
            rows+=history;models[f"{method}_{seed}"]=B
            print(f"seed={seed} {method}: val={history[-1]['validation_loss']:.4e}, work={history[-1]['modeled_work']:.3e}, seconds={history[-1]['elapsed_seconds']:.2f}",flush=True)
    with (ROOT/"Results/P3_training.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n");w.writeheader();w.writerows(rows)
    np.savez_compressed(ROOT/"Results/P3_models.npz",**models)
    summaries=plot_results(rows,models,net,xv,yv)
    save_json("P3_summary.json",dict(seeds=list(SEEDS),steps=STEPS,batch=BATCH,learning_rate=LR,
       validation_size=len(xv),q=net.q,levels=LEVELS.tolist(),methods=summaries,
       timing_scope="Includes training, pilot estimation and validation; machine-dependent",
       cost_scope="Training and pilots only; leading arithmetic proxy; nonlinearities and Python overhead omitted"))

def plot_saved():
    setup()
    with (ROOT/"Results/P3_training.csv").open() as f:
        rows=list(csv.DictReader(f))
    for row in rows:
        for key in row:
            if key!="method":row[key]=float(row[key])
    models=np.load(ROOT/"Results/P3_models.npz")
    net,_,_,xv,yv,_=dataset()
    plot_results(rows,models,net,xv,yv)

if __name__=="__main__":
    import sys
    if "--plot-only" in sys.argv:plot_saved()
    else:main()
