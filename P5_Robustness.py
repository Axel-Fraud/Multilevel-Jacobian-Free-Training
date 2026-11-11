"""Experiment 5: contraction-strength and hierarchy sensitivity.

Enumerates the finite data distribution and random tail level exactly.
Efficiency is the variance-times-work ratio for estimating a frozen mean;
it is not a prediction of SGD speedup or wall-clock performance.
"""
import numpy as np
from core import *
from style import *

def main():
    setup();rng=np.random.default_rng(998)
    x=np.c_[rng.normal(size=(2048,3)),np.ones(2048)]
    B=rng.normal(scale=.06,size=(12,4));teacher=rng.normal(scale=.15,size=B.shape)
    qs=np.array([.3,.5,.7,.85,.93,.98]);bases=np.array([1,2,4,8,16])
    levels=np.array([1,2,4,8,16,32,64])
    gain=np.zeros((len(bases),len(qs)));trunc=[];records=[]
    for j,q in enumerate(qs):
        net=Network(q=float(q));zteacher,_,_=net.solve(x,teacher)
        y=zteacher@net.w
        states=net.trajectory(x,B,levels)
        grads=np.stack([net.jfb(states[int(k)],x,y,B) for k in levels])
        zs,_,_=net.solve(x,B)
        geq=net.jfb(zs,x,y,B).mean(axis=0)
        trunc.append([np.linalg.norm(g.mean(axis=0)-geq)/np.linalg.norm(geq) for g in grads])
        target=grads[-1].mean(axis=0)
        vf=np.mean(np.sum((grads[-1]-target)**2,axis=(1,2)))
        cf=work_units(net,4,65,1)
        for i,base in enumerate(bases):
            start=int(np.flatnonzero(levels==base)[0]);g0=grads[start]
            delta=grads[start+1:]-grads[start:-1]
            moments=np.mean(np.sum(delta*delta,axis=(2,3)),axis=1)
            fw=net.d**2+net.d*4;bw=net.d*4+4*net.d
            tailcost=(levels[start+1:]-base+2)*fw+2*bw
            raw=np.sqrt(np.maximum(moments,1e-30)/tailcost)
            prob=raw/raw.sum();floor=.003;prob=(1-len(prob)*floor)*prob+floor
            vm=0.
            for h in range(len(prob)):
                estimate=g0+delta[h]/prob[h]
                vm+=prob[h]*np.mean(np.sum((estimate-target)**2,axis=(1,2)))
            cm=work_units(net,4,int(base)+1,1)+np.sum(prob*tailcost)
            gain[i,j]=vf*cf/(vm*cm)
            records.append(dict(q=float(q),base=int(base),fine_variance=float(vf),mlmc_variance=float(vm),
                fine_work=cf,mlmc_expected_work=float(cm),equal_mse_work_gain=float(gain[i,j])))
    fig,axes=plt.subplots(1,2,figsize=(14,6),layout="constrained")
    for q,curve in zip(qs,trunc):axes[0].loglog(levels,np.maximum(curve,1e-16),"o-",label=f"q = {q:g}")
    axes[0].set(title="(a) Finite-iteration update bias",xlabel="Iteration budget",ylabel="Relative bias vs equilibrium JFB mean")
    axes[0].legend(ncol=2,fontsize=9);grid(axes[0])
    im=axes[1].imshow(np.log2(gain),cmap="PuBuGn",aspect="auto")
    axes[1].set_xticks(range(len(qs)),[f"{q:g}" for q in qs])
    axes[1].set_yticks(range(len(bases)),bases)
    axes[1].set(title="(b) Efficiency across contraction bounds",xlabel="Contraction bound, q",ylabel="Base iteration budget")
    for i in range(len(bases)):
        for j in range(len(qs)):
            axes[1].text(j,i,f"{gain[i,j]:.1f}×",ha="center",va="center",fontsize=11,
                         color="white" if np.log2(gain[i,j])>np.log2(gain).mean() else INK)
    cb=fig.colorbar(im,ax=axes[1],shrink=.8);cb.set_label(r"$\log_2$ equal-MSE modeled-work gain")
    title(fig,"Sensitivity to contraction strength and multilevel hierarchy",
       "Fixed parameters and exact empirical variances; gains above unity favor MLMC; pilot overhead is excluded.")
    save(fig,"P5_Contraction_Robustness")
    save_json("P5_robustness.json",dict(q_values=qs.tolist(),base_budgets=bases.tolist(),
              gain_matrix=gain.tolist(),records=records,scope="Expected variance-work gain at fixed parameters; no pilot costs or SGD claims"))
    print(f"Equal-MSE modeled-work gain range: {gain.min():.2f} to {gain.max():.2f}",flush=True)

if __name__=="__main__":main()
