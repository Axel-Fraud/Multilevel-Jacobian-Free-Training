// Seeded six-neighbor graph. All solvers operate on these same passages.
export function random(seed) { let s=seed>>>0; return ()=>{s+=0x6D2B79F5;let t=Math.imul(s^s>>>15,1|s);t^=t+Math.imul(t^t>>>7,61|t);return ((t^t>>>14)>>>0)/4294967296;}; }
export function createMaze(n=7,seed=42) {
 const rng=random(seed), count=n**3, adj=Array.from({length:count},()=>[]), coords=Array.from({length:count},(_,i)=>[i%n,Math.floor(i/n)%n,Math.floor(i/n/n)]);
 const neighbors=i=>{let [x,y,z]=coords[i];return [[x-1,y,z],[x+1,y,z],[x,y-1,z],[x,y+1,z],[x,y,z-1],[x,y,z+1]].filter(p=>p.every(v=>v>=0&&v<n)).map(([a,b,c])=>a+n*b+n*n*c);};
 const add=(a,b)=>{adj[a].push(b);adj[b].push(a);};
 let visited=new Set([0]),stack=[0];
 while(stack.length){const a=stack.at(-1),options=neighbors(a).filter(i=>!visited.has(i));if(!options.length){stack.pop();continue;}const b=options[Math.floor(rng()*options.length)];add(a,b);visited.add(b);stack.push(b);}
 // A small number of loops makes replanning and harmonic detours meaningful.
 for(let k=0;k<n*3;k++){const a=Math.floor(rng()*count),options=neighbors(a).filter(b=>!adj[a].includes(b));if(options.length)add(a,options[Math.floor(rng()*options.length)]);}
 return {n,count,adj,coords,start:0,goal:count-1,seed};
}
export function shortestPath(maze,start=maze.start,goal=maze.goal){const parent=new Int32Array(maze.count).fill(-1),queue=[start];parent[start]=start;for(let k=0;k<queue.length;k++){const a=queue[k];if(a===goal)break;for(const b of maze.adj[a])if(parent[b]<0){parent[b]=a;queue.push(b);}}if(parent[goal]<0)return [];const path=[goal];while(path.at(-1)!==start)path.push(parent[path.at(-1)]);return path.reverse();}
export function fieldPath(maze,values,method){const path=[maze.start],seen=new Set(path);for(let k=0;k<maze.count;k++){const a=path.at(-1);if(a===maze.goal)return path;let best=-1;for(const b of maze.adj[a])if(best<0||(method==='harmonic'?values[b]<values[best]:values[b]>values[best]))best=b;if(best<0||seen.has(best))return [];if(method==='harmonic'?values[best]>=values[a]-1e-14:values[best]<=values[a]+1e-14)return [];path.push(best);seen.add(best);}return [];}
export class Solver{
 constructor(maze,method='bellman'){this.maze=maze;this.method=method;this.values=new Float64Array(maze.count);this.iteration=0;this.residual=Infinity;this.done=false;this.computeMs=0;this.path=[];this.shortest=shortestPath(maze);this.updates=0;if(method==='harmonic'){this.values.fill(.5);this.values[maze.start]=1;this.values[maze.goal]=0;}else this.values[maze.goal]=1;this.queue=[maze.goal];this.seen=new Set(this.queue);this.parents=new Int32Array(maze.count).fill(-1);this.parents[maze.goal]=maze.goal;}
 step(){if(this.done)return;const t=performance.now(),m=this.maze;
 if(this.method==='bfs'){const front=this.queue;this.queue=[];for(const a of front)for(const b of m.adj[a]){this.updates++;if(!this.seen.has(b)){this.seen.add(b);this.parents[b]=a;this.values[b]=1;this.queue.push(b);}}this.iteration++;this.residual=this.queue.length;if(this.seen.has(m.start)){this.path=[m.start];while(this.path.at(-1)!==m.goal)this.path.push(this.parents[this.path.at(-1)]);}this.done=this.queue.length===0;
 }else{const next=new Float64Array(m.count);let residual=0;for(let a=0;a<m.count;a++){let v;if(a===m.goal)v=this.method==='harmonic'?0:1;else if(a===m.start&&this.method==='harmonic')v=1;else if(this.method==='harmonic')v=m.adj[a].reduce((s,b)=>s+this.values[b],0)/m.adj[a].length;else v=.985*Math.max(...m.adj[a].map(b=>this.values[b]));next[a]=v;residual=Math.max(residual,Math.abs(v-this.values[a]));this.updates++;}this.values=next;this.iteration++;this.residual=residual;this.done=residual<1e-7;this.path=fieldPath(m,this.values,this.method);}
 this.computeMs+=performance.now()-t;
 }
}
export function blockRoute(maze,path){for(let i=Math.floor(path.length/2);i<path.length-1;i++){const a=path[i],b=path[i+1];maze.adj[a]=maze.adj[a].filter(v=>v!==b);maze.adj[b]=maze.adj[b].filter(v=>v!==a);if(shortestPath(maze).length)return [a,b];maze.adj[a].push(b);maze.adj[b].push(a);}return null;}
