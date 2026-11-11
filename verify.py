"""Independent numerical and artifact checks. Run after run_all.py."""
import csv,json
import numpy as np
from PIL import Image
from core import *
from P1_Analytic import verify as derivative_checks
from P4_Maze import maze,solve

class ForcedLevel:
    def __init__(self,index):self.index=index
    def choice(self,n,size,p):return np.full(size,self.index,dtype=int)

def main():
    checks=derivative_checks()
    net,x,y,_,_,teacher=dataset(n=32,nval=16)
    B=np.random.default_rng(12).normal(scale=.08,size=teacher.shape)
    states=net.trajectory(x,B)
    g=np.stack([net.jfb(states[int(k)],x,y,B) for k in LEVELS])
    prob,_=pilot(net,x,y,B);expectation=np.zeros_like(g[0]);worst=0.
    for level in range(len(prob)):
        actual,fw,bw=mlmc_samples(net,x,y,B,prob,ForcedLevel(level))
        expected=g[0]+(g[level+1]-g[level])/prob[level]
        worst=max(worst,float(np.max(np.abs(actual-expected))))
        assert np.allclose(actual,expected,rtol=1e-11,atol=1e-12)
        expectation+=prob[level]*actual
        # Counts must match actual implemented evaluation structure.
        n=len(x);wantfw=n*(int(LEVELS[0])+1+int(LEVELS[level+1]-LEVELS[0])+2)
        assert fw==wantfw and bw==3*n
    assert np.allclose(expectation,g[-1],rtol=1e-11,atol=1e-12)
    rows=list(csv.DictReader((ROOT/"Results/P3_training.csv").open()))
    for seed in (11,22,33):
        initial=[float(r['validation_loss']) for r in rows if int(r['seed'])==seed and int(r['step'])==0]
        assert len(initial)==len(METHODS) and max(initial)-min(initial)<1e-14
        for method in METHODS:
            h=[r for r in rows if int(r['seed'])==seed and r['method']==method]
            w=np.array([float(r['modeled_work']) for r in h]);assert np.all(np.diff(w)>0)
            assert all(np.isfinite(float(r['validation_loss'])) for r in h)
    # Independently recompute saved final validation losses.
    net,x,y,xv,yv,teacher=dataset();models=np.load(ROOT/"Results/P3_models.npz")
    for seed in (11,22,33):
        for method in METHODS:
            loss=net.loss(xv,yv,models[f"{method}_{seed}"])
            target=float(next(r for r in rows if int(r['seed'])==seed and int(r['step'])==600 and r['method']==method)['validation_loss'])
            assert abs(loss-target)<1e-13
    for n in (5,9,13):
        for seed in (7,13):solve(maze(n,seed)) # unseen maze seeds, BFS + residual checks
    for f in (ROOT/"Figures").glob("*.png"):
        with Image.open(f) as im:im.verify()
    with Image.open(ROOT/"Animations/P4_Maze_Convergence.gif") as im:assert im.n_frames>=40
    required=["P1_Analytic_Diagnostic","P2_Multilevel_Estimator","P3_Training_Comparison","P4_Maze_Planning","P5_Contraction_Robustness"]
    for name in required:
        for ext in ("png","pdf"):assert (ROOT/"Figures"/f"{name}.{ext}").is_file()
    save_json("verification.json",dict(status="PASS",checks=checks,
       max_forced_level_gradient_difference=worst,
       checks_performed=["Implicit gradient finite differences","Detached JFB finite differences",
       "Every forced MLMC tail level and exact expectation","Forward/backward work counters",
       "Matched initializations for all methods","15 saved-model validation losses",
       "Six unseen mazes: BFS shortest path and residual certificate","PNG integrity and GIF frames"]))
    print("PASS: independent gradients, every MLMC level, work counters, all trained models, and maze references.")

if __name__=="__main__":main()
