"""Numerical core: a controlled contractive implicit neural network.

f_B(z;x)=tanh(Az+Bx), with fixed ||A||_2=q<1, trainable B,
fixed readout w, and squared regression loss. This is a diagnostic neural
model, not a Transformer or a claim to reproduce the cited reasoning papers.
The bias is included as the last (constant) input coordinate.
All reported gradient-work counters count per-example operations.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("OMP_NUM_THREADS","1")
from pathlib import Path
import json,time
import numpy as np
ROOT=Path(__file__).resolve().parent
for _folder in ("Figures","Animations","Results"):
    (ROOT/_folder).mkdir(exist_ok=True)
LEVELS=np.array([2,4,8,16,32,64])
METHODS=["Implicit","Fine JFB","Adaptive JFB","MLMC-JFB","Coarse JFB"]

class Network:
    def __init__(self,seed=17,d=12,q=.88):
        rng=np.random.default_rng(seed)
        Q,_=np.linalg.qr(rng.normal(size=(d,d)))
        self.A=(Q*np.linspace(.25*q,q,d))@Q.T
        self.w=rng.normal(size=d);self.w/=np.linalg.norm(self.w)
        self.d=d;self.q=q
    def step(self,z,x,B):
        return np.tanh(z@self.A.T+x@B.T)
    def trajectory(self,x,B,levels=LEVELS):
        z=np.zeros((len(x),self.d));states={}; wanted=set(map(int,levels))
        for k in range(1,int(max(levels))+1):
            z=self.step(z,x,B)
            if k in wanted:states[k]=z.copy()
        return states
    def solve(self,x,B,tol=1e-11,maxiter=512):
        # Per-example stopping, and count actual active evaluations.
        z=np.zeros((len(x),self.d));active=np.ones(len(x),dtype=bool)
        calls=0;counts=np.zeros(len(x),dtype=int)
        for k in range(maxiter):
            ids=np.flatnonzero(active)
            if not len(ids):break
            new=self.step(z[ids],x[ids],B);calls+=len(ids);counts[ids]+=1
            residual=np.max(np.abs(new-z[ids]),axis=1)
            z[ids]=new;active[ids[residual<=tol]]=False
        if active.any():raise RuntimeError("Forward solver reached its iteration cap")
        return z,calls,counts
    def jfb(self,z,x,y,B):
        # Differentiate loss at f_B(stopgrad(z);x), not at an unrelated state.
        refreshed=self.step(z,x,B)
        err=refreshed@self.w-y
        latent=(err[:,None]*self.w)*(1-refreshed**2)
        return latent[:,:,None]*x[:,None,:]
    def implicit(self,z,x,y,B):
        # v=(w^T z-y)w; solve (I-A^T D)lambda=v; gradient=(D lambda)x^T.
        D=1-z*z;v=(z@self.w-y)[:,None]*self.w
        mats=np.eye(self.d)[None]-self.A.T[None]*D[:,None,:]
        adj=np.linalg.solve(mats,v[...,None])[...,0]
        return (D*adj)[:,:,None]*x[:,None,:]
    def loss(self,x,y,B):
        z,_,_=self.solve(x,B)
        return .5*np.mean((z@self.w-y)**2)

def dataset(seed=200,n=3072,nval=512,d=12):
    rng=np.random.default_rng(seed)
    net=Network(d=d)
    x=rng.normal(size=(n+nval,3));x=np.c_[x,np.ones(len(x))]
    teacher=rng.normal(scale=.19,size=(d,4))
    z,_,_=net.solve(x,teacher)
    y=z@net.w # noiseless teacher: no irreducible noise floor is added.
    return net,x[:n],y[:n],x[n:],y[n:],teacher

def pilot(net,x,y,B,prob_floor=.003):
    states=net.trajectory(x,B)
    g=[net.jfb(states[int(k)],x,y,B) for k in LEVELS]
    deltas=np.stack([g[j]-g[j-1] for j in range(1,len(g))])
    second=np.mean(np.sum(deltas*deltas,axis=(2,3)),axis=1)
    # An always-present base estimate + a randomized tail correction.
    # Extra forward work K_l-K_0; two local JFB evaluations per tail sample.
    fw=net.d**2+net.d*x.shape[1]
    bw=net.d*x.shape[1]+4*net.d
    costs=(LEVELS[1:]-LEVELS[0]+2)*fw+2*bw
    raw=np.sqrt(np.maximum(second,1e-30)/costs)
    prob=raw/raw.sum();prob=(1-len(prob)*prob_floor)*prob+prob_floor
    return prob,second

def mlmc_samples(net,x,y,B,prob,rng):
    # G_0(x)+Delta_H(x)/p_H, H independent of x. Same x, B and
    # deterministic trajectory within each correction. Mean targets E[G_L].
    base=net.trajectory(x,B,[int(LEVELS[0])])[int(LEVELS[0])]
    g0=net.jfb(base,x,y,B);out=g0.copy()
    h=rng.choice(len(prob),size=len(x),p=prob)+1
    forward=len(x)*(int(LEVELS[0])+1);backward=len(x)
    for level in range(1,len(LEVELS)):
        ids=np.flatnonzero(h==level)
        if not len(ids):continue
        z=base[ids].copy();coarse=None
        if level==1:coarse=z.copy()
        for k in range(int(LEVELS[0])+1,int(LEVELS[level])+1):
            z=net.step(z,x[ids],B)
            if k==LEVELS[level-1]:coarse=z.copy()
        gf=net.jfb(z,x[ids],y[ids],B)
        gc=net.jfb(coarse,x[ids],y[ids],B)
        out[ids]+=(gf-gc)/prob[level-1]
        forward+=len(ids)*(int(LEVELS[level]-LEVELS[0])+2)
        backward+=2*len(ids)
    return out,forward,backward

def work_units(net,ninput,forward,backward,solves=0):
    # Leading arithmetic proxy, NOT seconds; nonlinear scalar work omitted.
    fw=net.d**2+net.d*ninput
    bw=net.d*ninput+4*net.d
    return int(forward*fw+backward*bw+solves*(2/3*net.d**3+2*net.d**2))

def save_json(name,data):
    (ROOT/"Results").mkdir(exist_ok=True)
    (ROOT/"Results"/name).write_text(json.dumps(data,indent=2))
