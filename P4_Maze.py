"""Experiment 4: a visual fixed-point planning problem, with exact BFS checks.

This is discounted deterministic Bellman value iteration, NOT a trained
Transformer and NOT evidence that the MLMC-trained regression network solves
mazes. It demonstrates input-dependent iterative computation on an actual
planning task with an independently known fixed point.
"""
from collections import deque
import numpy as np
from matplotlib.animation import FuncAnimation,PillowWriter
from core import ROOT,save_json
from style import *
GAMMA=.985

def maze(cells=19,seed=19):
    rng=np.random.default_rng(seed);n=2*cells+1
    open_=np.zeros((n,n),dtype=bool);seen={(0,0)};stack=[(0,0)];open_[1,1]=True
    while stack:
        r,c=stack[-1]
        choices=[(r+dr,c+dc) for dr,dc in [(1,0),(-1,0),(0,1),(0,-1)]
                 if 0<=r+dr<cells and 0<=c+dc<cells and (r+dr,c+dc) not in seen]
        if not choices:stack.pop();continue
        rr,cc=choices[rng.integers(len(choices))]
        open_[r+rr+1,c+cc+1]=True;open_[2*rr+1,2*cc+1]=True
        seen.add((rr,cc));stack.append((rr,cc))
    return open_

def distances(open_,goal):
    dist=np.full(open_.shape,-1,dtype=int);dist[goal]=0;q=deque([goal])
    while q:
        r,c=q.popleft()
        for dr,dc in [(1,0),(-1,0),(0,1),(0,-1)]:
            rr,cc=r+dr,c+dc
            if 0<=rr<len(open_) and 0<=cc<len(open_) and open_[rr,cc] and dist[rr,cc]<0:
                dist[rr,cc]=dist[r,c]+1;q.append((rr,cc))
    return dist

def bellman(v,open_,goal):
    a=np.pad(v,1,constant_values=-np.inf)
    best=np.maximum.reduce([a[2:,1:-1],a[:-2,1:-1],a[1:-1,2:],a[1:-1,:-2]])
    new=np.where(open_,GAMMA*best,0);new[goal]=1
    return new

def solve(open_,tol=1e-12,keep=False):
    goal=(len(open_)-2,len(open_)-2);dist=distances(open_,goal)
    exact=np.where(open_,GAMMA**np.maximum(dist,0),0)
    v=np.zeros(open_.shape);frames=[v.copy()];errors=[];bounds=[]
    for k in range(int(dist.max())+3):
        r=np.max(np.abs(bellman(v,open_,goal)-v))
        error=np.max(np.abs(v-exact));errors.append(error);bounds.append(r/(1-GAMMA))
        assert error<=r/(1-GAMMA)+1e-12
        if r<=tol:break
        v=bellman(v,open_,goal)
        if keep:frames.append(v.copy())
    assert np.max(np.abs(v-exact))<1e-12
    # Follow the greedy policy and independently compare its length to BFS.
    pos=(1,1);path=[pos]
    while pos!=goal:
        r,c=pos;neighbors=[(r+dr,c+dc) for dr,dc in [(1,0),(-1,0),(0,1),(0,-1)] if open_[r+dr,c+dc]]
        pos=max(neighbors,key=lambda t:v[t]);path.append(pos)
        if len(path)>open_.sum():raise AssertionError("Greedy policy loop")
    assert len(path)-1==dist[1,1]
    return v,frames,np.array(errors),np.array(bounds),np.array(path),dist

def main(animate=True):
    setup();open_=maze();v,frames,errors,bounds,path,dist=solve(open_,keep=True)
    fig=plt.figure(figsize=(16,8),layout="constrained");gs=fig.add_gridspec(2,3,width_ratios=[1.15,1.15,1.35])
    ax=fig.add_subplot(gs[:,:2]);ax.set_facecolor("#17223B")
    shown=np.ma.masked_where(~open_,v)
    im=ax.imshow(shown,cmap="viridis",vmin=0,vmax=1,interpolation="nearest")
    ax.plot(path[:,1],path[:,0],color="#FB7185",lw=1.8,alpha=.95,label="Greedy path = BFS shortest path")
    ax.scatter([1,len(open_)-2],[1,len(open_)-2],s=75,c=["white","#FACC15"],edgecolor="#17223B",zorder=5)
    ax.text(1,1,"  START",color="white",fontsize=10,va="bottom")
    ax.text(len(open_)-2,len(open_)-2,"GOAL  ",color="white",fontsize=10,ha="right",va="bottom")
    ax.set(title=f"(a) Converged value function and shortest path")
    ax.set_xticks([]);ax.set_yticks([])
    cb=fig.colorbar(im,ax=ax,shrink=.7,pad=.015);cb.set_label("Discounted value")
    a=fig.add_subplot(gs[0,2]);kk=np.arange(len(errors))
    a.semilogy(kk,np.maximum(errors,1e-15),color=TEAL,label="True sup-norm error")
    a.semilogy(kk,np.maximum(bounds,1e-15),color=GOLD,ls="--",label=r"Residual / $(1-\gamma)$")
    a.set(title="(b) Convergence and residual bound",xlabel="Bellman iterations",ylabel="Error / bound")
    a.legend(fontsize=9);grid(a)
    rows=[]
    for cells in [5,9,13,17,21]:
        for seed in range(4):
            m=maze(cells,seed);_,_,e,_,pa,di=solve(m)
            rows.append(dict(cells=cells,seed=seed,states=int(m.sum()),iterations=len(e)-1,
                             path_length=len(pa)-1,max_distance=int(di.max())))
    a=fig.add_subplot(gs[1,2])
    for j,cells in enumerate([5,9,13,17,21]):
        rr=[r for r in rows if r['cells']==cells]
        xx=np.array([r['states'] for r in rr]);yy=np.array([r['iterations'] for r in rr])
        a.scatter(xx,yy,s=35,color=BLUE,alpha=.65)
        a.plot(xx.mean(),yy.mean(),"D",color=TEAL,ms=7)
    a.set(title="(c) Iteration count versus problem size",xlabel="Traversable maze states",ylabel="Iterations to convergence")
    grid(a)
    title(fig,"Fixed-point solution of a discounted maze-planning problem",
      "Discounted Bellman iteration; the extracted path is verified independently by breadth-first search.")
    save(fig,"P4_Maze_Planning")
    if not animate:return
    # A compact, real iteration animation (no synthesized or interpolated states).
    picks=np.unique(np.linspace(0,len(frames)-1,55).astype(int))
    plt.rcParams.update({"font.family":"DejaVu Sans","axes.titleweight":"bold","axes.titlesize":17})
    fig,ax=plt.subplots(figsize=(7,7.5),layout="constrained");ax.set_facecolor("#17223B")
    image=ax.imshow(np.ma.masked_where(~open_,frames[0]),cmap="viridis",vmin=0,vmax=1,interpolation="nearest")
    ax.set_xticks([]);ax.set_yticks([])
    line,=ax.plot([],[],color="#FB7185",lw=1.8)
    header=ax.set_title("Bellman iteration 0",fontsize=19,pad=16)
    fig.colorbar(image,ax=ax,shrink=.75,pad=.02,label="Discounted value")
    fig.supxlabel("Value propagates from the goal; the greedy route emerges at convergence.",fontsize=10)
    def update(i):
        k=picks[i];image.set_data(np.ma.masked_where(~open_,frames[k]))
        header.set_text(f"Fixed-point planning • iteration {k}")
        if i==len(picks)-1:line.set_data(path[:,1],path[:,0])
        else:line.set_data([],[])
        return image,line,header
    anim=FuncAnimation(fig,update,frames=len(picks),interval=100,blit=False)
    anim.save(ROOT/"Animations/P4_Maze_Convergence.gif",writer=PillowWriter(fps=10),dpi=110)
    plt.close(fig)
    save_json("P4_maze.json",dict(gamma=GAMMA,path_length=len(path)-1,
        traversable_states=int(open_.sum()),iterations=len(errors)-1,
        max_distance=int(dist.max()),benchmark=rows))
    np.savez_compressed(ROOT/"Results/P4_maze.npz",open_mask=open_,value=v,path=path,
                        error=errors,residual_bound=bounds,distances=dist)
    print(f"Maze verified: {len(path)-1} moves, {len(errors)-1} iterations, exact BFS agreement",flush=True)

if __name__=="__main__":
    import sys
    main(animate="--plot-only" not in sys.argv)
