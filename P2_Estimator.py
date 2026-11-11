"""Experiment 2: coupled multilevel gradients, MSE, work, and unbiasedness.

Targets the finite-population MEAN of finest-level JFB updates at fixed B.
It does NOT claim unbiasedness for the exact implicit gradient.
MSE work is a leading-arithmetic operation model, not elapsed time.
"""
import numpy as np
from core import *
from style import *

def main():
    setup();rng=np.random.default_rng(42)
    net,x,y,xv,yv,teacher=dataset(n=2048,nval=256)
    B=np.random.default_rng(123).normal(scale=.08,size=teacher.shape)
    states=net.trajectory(x,B)
    gradients=np.stack([net.jfb(states[int(k)],x,y,B) for k in LEVELS])
    corrections=gradients[1:]-gradients[:-1]
    centered=corrections-corrections.mean(axis=1,keepdims=True)
    variance=np.mean(np.sum(centered**2,axis=(2,3)),axis=1)
    independent=[]
    for j in range(1,len(LEVELS)):
        v1=gradients[j]-gradients[j].mean(axis=0)
        v0=gradients[j-1]-gradients[j-1].mean(axis=0)
        independent.append(np.mean(np.sum(v1*v1+v0*v0,axis=(1,2))))
    independent=np.array(independent)
    prob,second=pilot(net,x[:256],y[:256],B)
    target=gradients[-1].mean(axis=0)
    reps=192;sizes=np.array([4,16,64,256]);mse={"Fine JFB":[],"MLMC-JFB":[]}
    work={name:[] for name in mse};ci={name:[] for name in mse}
    for batch in sizes:
        ids=rng.integers(len(x),size=reps*batch)
        # Cached deterministic gradients give the exact single-level samples.
        means=gradients[-1,ids].reshape(reps,batch,net.d,4).mean(axis=1)
        errors=np.sum((means-target)**2,axis=(1,2))
        mse["Fine JFB"].append(float(errors.mean()))
        ci["Fine JFB"].append(float(1.96*errors.std(ddof=1)/np.sqrt(reps)))
        work["Fine JFB"].append(work_units(net,4,batch*(int(LEVELS[-1])+1),batch))
        ids=rng.integers(len(x),size=reps*batch)
        estimates,fw,bw=mlmc_samples(net,x[ids],y[ids],B,prob,rng)
        means=estimates.reshape(reps,batch,net.d,4).mean(axis=1)
        errors=np.sum((means-target)**2,axis=(1,2))
        mse["MLMC-JFB"].append(float(errors.mean()))
        ci["MLMC-JFB"].append(float(1.96*errors.std(ddof=1)/np.sqrt(reps)))
        work["MLMC-JFB"].append(work_units(net,4,fw,bw)/reps)
    # Exact conditional expectation via enumeration over all levels and data.
    # This checks the implemented base+tail target, independent of random luck.
    expectation=gradients[0].mean(axis=0)+sum(prob[j]*corrections[j].mean(axis=0)/prob[j] for j in range(len(prob)))
    exact_bias=float(np.linalg.norm(expectation-target))
    assert exact_bias<1e-12
    # Separate independent Monte Carlo check on 25,600 samples.
    ids=rng.integers(len(x),size=25600)
    samples,_,_=mlmc_samples(net,x[ids],y[ids],B,prob,rng)
    mcmean=samples.mean(axis=0)
    mc_error=float(np.linalg.norm(mcmean-target))
    se=float(np.sqrt(np.sum(samples.var(axis=0,ddof=1))/len(samples)))
    z,_,_=net.solve(x[:256],B)
    gi=net.implicit(z,x[:256],y[:256],B).mean(axis=0)
    jfb_implicit_gap=float(np.linalg.norm(gradients[-1,:256].mean(axis=0)-gi)/np.linalg.norm(gi))
    result=dict(levels=LEVELS.tolist(),probabilities=prob.tolist(),coupled_variance=variance.tolist(),
      independent_variance=independent.tolist(),exact_target_bias=exact_bias,
      monte_carlo_mean_error=mc_error,monte_carlo_rms_standard_error=se,
      jfb_to_implicit_relative_gap=jfb_implicit_gap,repetitions=reps,batch_sizes=sizes.tolist(),
      mse=mse,mse_approx_95ci=ci,modeled_work=work)
    save_json("P2_estimator.json",result)
    fig,axes=plt.subplots(2,2,figsize=(13,10),layout="constrained")
    axes[0,0].semilogy(LEVELS[1:],variance,"o-",color=TEAL,label="Coupled samples")
    axes[0,0].semilogy(LEVELS[1:],independent,"s--",color=GOLD,label="Independent examples")
    axes[0,0].set(title="(a) Effect of sample coupling",xlabel="Fine-level iteration budget",ylabel="Trace of correction covariance")
    axes[0,0].legend(fontsize=9);grid(axes[0,0])
    axes[0,1].bar(np.arange(len(prob)),prob,color=[BLUE,TEAL,GOLD,"#8E5EA2","#CC79A7"],width=.65)
    axes[0,1].set_xticks(np.arange(len(prob)),[f"{LEVELS[j]} → {LEVELS[j+1]}" for j in range(len(prob))])
    axes[0,1].set(title="(b) Correction-level sampling probabilities",xlabel="Coupled coarse → fine budget",ylabel="Tail-level sampling probability")
    for i,v in enumerate(prob):axes[0,1].text(i,v+.008,f"{v:.1%}",ha="center",fontsize=11)
    axes[0,1].set_ylim(0,max(prob)*1.2)
    for method in mse:
        xx=np.array(work[method]);yy=np.array(mse[method]);band=np.array(ci[method])
        axes[1,0].loglog(xx,yy,"o-",color=C[method],label=method)
        axes[1,0].fill_between(xx,np.maximum(yy-band,1e-30),yy+band,color=C[method],alpha=.12)
    axes[1,0].set(title="(c) Estimator error versus computational work",xlabel="Modeled arithmetic work per estimate",ylabel="Mean-squared update error")
    axes[1,0].legend();grid(axes[1,0])
    # Projection distributions show unbiasedness rather than hiding it in a scalar.
    unit=target/np.linalg.norm(target)
    projected=(samples*unit).sum(axis=(1,2)).reshape(400,64).mean(axis=1)
    truth=float(np.sum(target*unit))
    axes[1,1].hist(projected,bins=28,color=TEAL,alpha=.8,edgecolor="white",density=True)
    axes[1,1].axvline(truth,color=INK,ls="--",lw=2,label="Exact finest-JFB mean")
    axes[1,1].set(title="(d) Distribution of projected update estimates",xlabel="Projected minibatch update (batch = 64)",ylabel="Empirical density")
    axes[1,1].legend(fontsize=9)
    title(fig,"Variance and computational efficiency of multilevel JFB estimation",
      f"{reps} independent estimates per batch size; shading denotes approximate 95% Monte Carlo confidence intervals.")
    save(fig,"P2_Multilevel_Estimator")
    print(f"Exact target bias {exact_bias:.3e}; MC error {mc_error:.3e} / RMS SE {se:.3e}",flush=True)

if __name__=="__main__":main()
