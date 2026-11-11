"""Experiment 1: exact affine diagnostic and independent gradient checks."""
import numpy as np
from core import ROOT,Network,save_json
from style import *

def verify():
    rng=np.random.default_rng(88);net=Network(d=5,q=.8)
    x=np.c_[rng.normal(size=(7,3)),np.ones(7)]
    B=rng.normal(scale=.12,size=(5,4));y=rng.normal(size=7)
    z,_,_=net.solve(x,B,tol=1e-13)
    g=net.implicit(z,x,y,B).mean(axis=0)
    e=1e-6;fd=np.zeros_like(B)
    for index in np.ndindex(B.shape):
        b1=B.copy();b2=B.copy();b1[index]+=e;b2[index]-=e
        fd[index]=(net.loss(x,y,b1)-net.loss(x,y,b2))/(2*e)
    implicit_error=float(np.linalg.norm(g-fd)/np.linalg.norm(fd))
    # Finite-difference the DETACHED finite-state loss for the JFB check.
    fixed=net.trajectory(x,B,[3])[3]
    gj=net.jfb(fixed,x,y,B).mean(axis=0);fdj=np.zeros_like(B)
    def loss_fixed(b):return .5*np.mean((net.step(fixed,x,b)@net.w-y)**2)
    for index in np.ndindex(B.shape):
        b1=B.copy();b2=B.copy();b1[index]+=e;b2[index]-=e
        fdj[index]=(loss_fixed(b1)-loss_fixed(b2))/(2*e)
    jfb_error=float(np.linalg.norm(gj-fdj)/np.linalg.norm(fdj))
    residual=float(np.max(np.linalg.norm(net.step(z,x,B)-z,axis=1)))
    assert implicit_error<2e-6 and jfb_error<2e-6
    assert np.linalg.norm(net.A,2)<=net.q+1e-12
    result=dict(implicit_finite_difference_relative_error=implicit_error,
                jfb_detached_finite_difference_relative_error=jfb_error,
                fixed_point_residual=residual)
    save_json("P1_checks.json",result);print(result,flush=True)
    return result

def main():
    setup();checks=verify();rng=np.random.default_rng(31)
    b=rng.normal(size=4096);y=.5*b+rng.normal(scale=.2,size=len(b))
    ks=np.arange(0,161);rates=[.3,.6,.9,.98]
    fig,axes=plt.subplots(2,2,figsize=(13,10),layout="constrained")
    colors=[BLUE,TEAL,GOLD,"#CC79A7"]
    records=[]
    for a,col in zip(rates,colors):
        star=b/(1-a);z=np.zeros_like(b);errors=[];bounds=[]
        for k in ks:
            err=np.linalg.norm(z-star)/np.linalg.norm(star)
            r=np.linalg.norm(a*z+b-z)/(1-a)/np.linalg.norm(star)
            errors.append(err);bounds.append(r)
            records.append((a,k,err,r))
            z=a*z+b
        axes[0,0].semilogy(ks,np.maximum(errors,1e-16),color=col,label=f"a = {a:g}")
        if a==.9:
            axes[0,1].loglog(errors[1:80],bounds[1:80],"o",color=BLUE,ms=4,label="Measured bound")
    axes[0,0].set(title="(a) Fixed-point convergence",xlabel="Fixed-point iterations",ylabel="Relative state error")
    axes[0,0].legend(ncol=2);grid(axes[0,0])
    xx=np.geomspace(1e-4,1,30);axes[0,1].loglog(xx,xx,"k--",lw=1.4,label="Identity")
    axes[0,1].set(title="(b) Residual-based error bound",xlabel="True relative state error",ylabel=r"$r(z)/(1-a)$, normalized")
    axes[0,1].legend();grid(axes[0,1])
    a=.85;levels=np.array([1,2,4,8,16,32,64]);star=b/(1-a)
    # theta enters b_theta=theta*x at theta=1, x=b.
    gstar=b*(star-y);gimp=gstar/(1-a)
    g=[]
    for k in levels:
        z=star*(1-a**k);g.append(b*(a*z+b-y))
    g=np.array(g);trunc=np.linalg.norm(g-gstar,axis=1)/np.linalg.norm(gstar)
    total=np.linalg.norm(g-gimp,axis=1)/np.linalg.norm(gimp)
    axes[1,0].loglog(levels,trunc,"o-",color=TEAL,label="Error relative to equilibrium JFB")
    axes[1,0].loglog(levels,total,"s-",color=GOLD,label="Error relative to implicit gradient")
    axes[1,0].axhline(a,color="#64748B",ls=":",label=f"JFB relative-error limit = {a:g}")
    axes[1,0].set(title="(c) Gradient approximation error",xlabel="Iteration budget",ylabel="Relative sample-gradient error")
    axes[1,0].legend(fontsize=9);grid(axes[1,0])
    var=np.var(g[1:]-g[:-1],axis=1,ddof=0)
    axes[1,1].semilogy(levels[1:],var,"o-",color=BLUE,label="Coupled correction variance")
    independent=np.var(g[1:],axis=1,ddof=0)+np.var(g[:-1],axis=1,ddof=0)
    axes[1,1].semilogy(levels[1:],independent,"s--",color=GOLD,label="Independent-pair variance (exact)")
    axes[1,1].set(title="(d) Multilevel correction variance",xlabel="Fine-level iteration budget",ylabel="Correction variance")
    axes[1,1].legend();grid(axes[1,1])
    title(fig,"Convergence and gradient accuracy for an affine fixed-point model",
          "Affine contraction model; errors evaluated against analytical reference solutions.")
    save(fig,"P1_Analytic_Diagnostic")
    np.savez_compressed(ROOT/"Results/P1_affine.npz",records=np.array(records),levels=levels,
                        truncation=trunc,total_gradient_error=total,variance=var)

if __name__=="__main__":main()
