"""Solve the original maze by a Laplace PDE and implicit heat fixed points.

Run: python P6_Maze_PDE.py --out .
NumPy, SciPy, Matplotlib, Pillow. No trained model is used in either planner.
The maze generator is reproduced from P4_Maze.py (cells=19, seed=19).
Source-free heat equation: zero flux at walls, start=1 and goal=0.
"""
import argparse,json,time
from collections import deque
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu,eigsh,cg
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation,PillowWriter

def maze(cells=19,seed=19):
    rng=np.random.default_rng(seed);n=2*cells+1
    open_=np.zeros((n,n),dtype=bool);seen={(0,0)};stack=[(0,0)];open_[1,1]=True
    while stack:
        r,c=stack[-1]
        choices=[(r+dr,c+dc) for dr,dc in [(1,0),(-1,0),(0,1),(0,-1)] if 0<=r+dr<cells and 0<=c+dc<cells and (r+dr,c+dc) not in seen]
        if not choices:stack.pop();continue
        rr,cc=choices[rng.integers(len(choices))]
        open_[r+rr+1,c+cc+1]=True;open_[2*rr+1,2*cc+1]=True
        seen.add((rr,cc));stack.append((rr,cc))
    return open_

def neighbors(mask,p):
    r,c=p
    return [(r+dr,c+dc) for dr,dc in [(1,0),(-1,0),(0,1),(0,-1)] if 0<=r+dr<mask.shape[0] and 0<=c+dc<mask.shape[1] and mask[r+dr,c+dc]]

def bfs(mask,goal):
    d=np.full(mask.shape,-1,int);d[goal]=0;q=deque([goal])
    while q:
        p=q.popleft()
        for n in neighbors(mask,p):
            if d[n]<0:d[n]=d[p]+1;q.append(n)
    return d

def laplacian(mask,goal,start):
    # Unit grid spacing, kappa=1. Each open/open face has conductance one;
    # a wall face has conductance zero. Eliminate both Dirichlet cells.
    coords=np.argwhere(mask);coords=coords[np.any(coords!=goal,axis=1)&np.any(coords!=start,axis=1)]
    index=np.full(mask.shape,-1,int)
    for i,p in enumerate(coords):index[tuple(p)]=i
    row=[];col=[];val=[];rhs=np.zeros(len(coords))
    for i,p in enumerate(coords):
        ns=neighbors(mask,tuple(p));row.append(i);col.append(i);val.append(len(ns))
        for n in ns:
            if n==start:rhs[i]+=1.
            elif n!=goal:row.append(i);col.append(index[n]);val.append(-1.)
    return sparse.csc_matrix((val,(row,col)),shape=(len(coords),len(coords))),coords,rhs

def image_state(u,mask,coords,goal):
    out=np.full(mask.shape,np.nan);out[tuple(coords.T)]=u;out[goal]=0;out[1,1]=1.;return out

def descend(mask,field,start,goal):
    path=[start];seen={start}
    while path[-1]!=goal:
        p=path[-1];n=min(neighbors(mask,p),key=lambda t:field[t])
        if not field[n]<field[p]-1e-10:raise AssertionError('No strictly descending neighbor')
        if n in seen:raise AssertionError('Route contains a cycle')
        path.append(n);seen.add(n)
    assert all(mask[p] for p in path)
    return np.array(path)

def looped(mask,count,seed):
    mask=mask.copy();rng=np.random.default_rng(seed)
    candidates=[]
    for r in range(1,len(mask)-1):
        for c in range(1,len(mask)-1):
            if mask[r,c]:continue
            vertical=mask[r-1,c] and mask[r+1,c] and not mask[r,c-1] and not mask[r,c+1]
            horizontal=mask[r,c-1] and mask[r,c+1] and not mask[r-1,c] and not mask[r+1,c]
            if vertical or horizontal:candidates.append((r,c))
    for i in rng.permutation(len(candidates))[:count]:mask[candidates[i]]=True
    return mask

def solve_case(mask,heat=False):
    goal=(len(mask)-2,len(mask)-2);start=(1,1);A,coords,rhs=laplacian(mask,goal,start);lu=splu(A);reference=lu.solve(rhs)
    field=image_state(reference,mask,coords,goal);path=descend(mask,field,start,goal);distance=bfs(mask,goal)
    # Independent CG solve of the stationary Laplace PDE.
    u_cg,info=cg(A,rhs,rtol=1e-11,atol=0,maxiter=10*A.shape[0]);assert info==0
    cgerr=float(np.linalg.norm(u_cg-reference)/np.linalg.norm(reference));assert cgerr<1e-8
    residual=float(np.linalg.norm(A@reference-rhs,np.inf));assert residual<1e-8
    # The discrete maximum principle bounds the harmonic field. Dead-end
    # branches may be flat, so strict descent is required along the route,
    # not at every cell. A descending route cannot enter a flat branch.
    assert np.nanmin(field)>-1e-10 and np.nanmax(field)<1+1e-10
    path_gap=min(field[tuple(a)]-field[tuple(b)] for a,b in zip(path[:-1],path[1:]))
    assert path_gap>0
    result=dict(states=int(mask.sum()),unknowns=len(coords),bfs_moves=int(distance[start]),pde_moves=len(path)-1,pde_relative_residual=float(np.linalg.norm(A@reference-rhs)/np.linalg.norm(rhs)),cg_relative_solution_difference=cgerr,minimum_route_descent_gap=float(path_gap))
    data=dict(mask=mask,A=A,coords=coords,goal=goal,reference=reference,field=field,path=path,distances=distance)
    if not heat:return result,data
    lam=float(eigsh(A,k=1,which='SA',tol=1e-10,return_eigenvectors=False,maxiter=100000)[0]);tau=1000.;q=1/(1+tau*lam)
    step=splu(sparse.eye(A.shape[0],format='csc')+tau*A)
    u=np.zeros_like(reference);errors=[];bounds=[];residuals=[];frames=[image_state(u,mask,coords,goal)];allstates=[u.copy()]
    for k in range(1000):
        r=np.linalg.norm(A@u-rhs)/np.linalg.norm(rhs)
        errors.append(np.linalg.norm(u-reference)/np.linalg.norm(reference));residuals.append(r)
        bounds.append(np.linalg.norm(A@u-rhs)/(lam*np.linalg.norm(reference)))
        if r<=1e-10 and bounds[-1]<=1e-7:break
        u=step.solve(u+tau*rhs);allstates.append(u.copy());frames.append(image_state(u,mask,coords,goal))
    else:raise AssertionError('Heat iteration did not converge')
    assert np.all(np.array(errors)<=np.array(bounds)*(1+1e-6)+1e-10)
    path_heat=descend(mask,image_state(u,mask,coords,goal),start,goal);assert np.array_equal(path,path_heat)
    # Independent heat equation step versus the resolvent fixed-point residual.
    last=allstates[-1];prev=allstates[-2]
    step_defect=np.linalg.norm((last-prev)/tau+A@last-rhs)/np.linalg.norm(rhs)
    assert step_defect<1e-9
    # Bellman iteration on exactly the same mask; compare its route, not just length.
    gamma=.985;v=np.zeros(mask.shape);v[goal]=1
    for bell_k in range(int(distance.max())+1):
        old=v.copy()
        for p in np.argwhere(mask):
            p=tuple(p)
            if p!=goal:v[p]=gamma*max(old[n] for n in neighbors(mask,p))
        if np.max(np.abs(v-old))<1e-12:break
    bell_path=descend(mask,-v,start,goal)
    assert np.array_equal(bell_path,path)
    # On the original perfect maze the cell-adjacency graph is a tree.
    edge_count=sum(len(neighbors(mask,tuple(p))) for p in np.argwhere(mask))//2
    assert edge_count==mask.sum()-1
    assert len(path)-1==distance[start]
    # Independent exact tree voltage: linear from start to goal along the
    # unique route, constant on each attached dead-end branch.
    parent={goal:None};queue=[goal]
    for pos in queue:
        for n in neighbors(mask,pos):
            if n not in parent:parent[n]=pos;queue.append(n)
    exact={tuple(pos):1-j/(len(path)-1) for j,pos in enumerate(path)}
    for pos in queue:
        if pos not in exact:exact[pos]=exact[parent[pos]]
    treeerr=max(abs(field[pos]-exact[pos]) for pos in queue)
    assert treeerr<1e-10
    result.update(tau=tau,lambda_min=lam,q_2=q,heat_steps=len(allstates)-1,heat_final_relative_residual=float(residuals[-1]),heat_final_relative_error=float(errors[-1]),heat_step_defect=float(step_defect),bellman_same_route=True,tree_voltage_identity_max_error=float(treeerr),heat_relative_errors=np.array(errors).tolist(),heat_relative_bounds=np.array(bounds).tolist(),heat_relative_residuals=np.array(residuals).tolist())
    data.update(frames=frames,value=v,errors=np.array(errors),bounds=np.array(bounds),residuals=np.array(residuals))
    return result,data

def main(out,animate=True):
    out.mkdir(parents=True,exist_ok=True);beg=time.perf_counter();mask=maze();res,d=solve_case(mask,heat=True)
    tests=[]
    for cells in [7,11,15]:
        for seed in [7,13]:
            r,_=solve_case(maze(cells,seed));r.update(cells=cells,seed=seed,loops_added=0);tests.append(r)
            r,_=solve_case(looped(maze(cells,seed),12,seed));r.update(cells=cells,seed=seed,loops_added=12);tests.append(r)
    assert all(r['pde_moves']==r['bfs_moves'] for r in tests if r['loops_added']==0)
    res.update(seed=19,cells=19,grid_spacing=1.,kappa=1.,benchmark=tests,runtime_seconds=time.perf_counter()-beg,scope='Same maze as P4; fixed PDE solver, not a trained maze network. The no-flux wall stencil is a masked Cartesian discretization, not a regularized-delta immersed-boundary method. Heat steps are relaxation to a Laplace equilibrium, not a physical final-time accuracy study.')
    (out/'P6_maze_results.json').write_text(json.dumps(res,indent=2)+'\n')
    np.savez_compressed(out/'P6_maze_data.npz',open_mask=mask,pde_field=d['field'],pde_path=d['path'],bellman_value=d['value'],distances=d['distances'],heat_errors=d['errors'],heat_residual_bounds=d['bounds'],heat_residuals=d['residuals'])
    plt.rcParams.update({'font.family':'DejaVu Serif','mathtext.fontset':'stix','font.size':8,'axes.titlesize':9,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(1,3,figsize=(7.2,2.3),layout='constrained')
    path=d['path']
    for a,field,title,label in [(ax[0],d['value'],'(a) Bellman fixed point','Discounted value'),(ax[1],d['field'],'(b) Laplace maze solution','Harmonic potential')]:
        a.set_facecolor('#142038');shown=field if a is ax[0] else field/np.nanmax(field)
        im=a.imshow(np.ma.masked_where(~mask,shown),cmap='viridis' if a is ax[0] else 'magma',vmin=0,vmax=1)
        a.plot(path[:,1],path[:,0],color='#28E0CF' if a is ax[1] else '#FF8DA1',lw=1.)
        a.scatter([1,len(mask)-2],[1,len(mask)-2],c=['white','#75F443'],s=12,edgecolors='#18243A',linewidths=.4,zorder=5)
        a.set(title=title,xticks=[],yticks=[]);cb=fig.colorbar(im,ax=a,shrink=.8,pad=.025);cb.set_label(label,fontsize=7)
    k=np.arange(len(d['errors']));ax[2].semilogy(k,np.maximum(d['errors'],1e-16),color='#235789',label='Relative state error');ax[2].semilogy(k,np.maximum(d['bounds'],1e-16),'--',color='#D55E00',label='Residual certificate')
    ax[2].set(title='(c) Implicit heat convergence',xlabel='Fixed-point updates',ylabel='Relative error / bound');ax[2].legend(loc='upper right',fontsize=6);ax[2].grid(alpha=.2)
    for ext in ['pdf','png']:fig.savefig(out/f'Maze_PDE_Comparison.{ext}',dpi=300,bbox_inches='tight',pad_inches=.02)
    plt.close(fig)
    if animate:
        picks=np.unique(np.linspace(0,len(d['frames'])-1,min(55,len(d['frames']))).astype(int))
        fig,ax=plt.subplots(1,2,figsize=(10,5),layout='constrained')
        for a in ax:a.set_facecolor('#142038');a.set_xticks([]);a.set_yticks([])
        im=ax[0].imshow(np.ma.masked_where(~mask,d['frames'][0]),cmap='magma',vmin=0,vmax=1)
        ax[1].imshow(np.ma.masked_where(~mask,d['field']),cmap='magma');ax[1].plot(path[:,1],path[:,0],color='#28E0CF',lw=1.5);ax[1].set_title(f'Converged PDE route: {len(path)-1} moves')
        for a in ax:a.scatter([1,len(mask)-2],[1,len(mask)-2],c=['white','#75F443'],s=25,zorder=4)
        header=ax[0].set_title('Implicit heat iteration 0');fig.suptitle('The same maze solved through heat relaxation',fontsize=15)
        def update(i):
            k=picks[i];im.set_data(np.ma.masked_where(~mask,d['frames'][k]));header.set_text(f'Implicit heat iteration {k}');return [im,header]
        FuncAnimation(fig,update,frames=len(picks),interval=100,blit=False).save(out/'Maze_PDE_Heat_Relaxation.gif',writer=PillowWriter(fps=10),dpi=110);plt.close(fig)
    print(json.dumps({k:v for k,v in res.items() if not k.startswith('heat_relative')},indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=Path(__file__).resolve().parent);p.add_argument('--no-animation',action='store_true');a=p.parse_args();main(a.out,not a.no_animation)
