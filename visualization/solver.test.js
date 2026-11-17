import assert from 'node:assert/strict';
import {createMaze,shortestPath,Solver,blockRoute} from './solver.js';
function solve(m,method){const s=new Solver(m,method);while(!s.done&&s.iteration<100000)s.step();assert.ok(s.done,`${method} failed to converge`);return s;}
function valid(m,p){assert.equal(p[0],m.start);assert.equal(p.at(-1),m.goal);assert.equal(new Set(p).size,p.length);for(let i=1;i<p.length;i++)assert.ok(m.adj[p[i-1]].includes(p[i]),'route crosses a wall');}
export function verify(){let checks=0;const details=[];
 for(let seed=40;seed<50;seed++){const m=createMaze(5,seed);assert.deepEqual(m,createMaze(5,seed));const b=solve(m,'bellman'),search=solve(m,'bfs');valid(m,b.path);valid(m,search.path);assert.equal(b.path.length,b.shortest.length);assert.equal(search.path.length,b.shortest.length);
 // Bellman fixed point has an independent closed-form graph-distance reference.
 for(let i=0;i<m.count;i++){const distance=shortestPath(m,i,m.goal).length-1;assert.ok(Math.abs(b.values[i]-.985**distance)<1e-12);}
 const cut=blockRoute(m,b.path);if(cut){assert.ok(!m.adj[cut[0]].includes(cut[1]));const changed=solve(m,'bellman');valid(m,changed.path);assert.equal(changed.path.length,shortestPath(m).length);}checks++;}
 for(const seed of [42,43,44]){const m=createMaze(7,seed),s=solve(m,'harmonic');valid(m,s.path);assert.equal(s.values[m.start],1);assert.equal(s.values[m.goal],0);for(let i=1;i<m.goal;i++){const avg=m.adj[i].reduce((a,b)=>a+s.values[b],0)/m.adj[i].length;assert.ok(Math.abs(avg-s.values[i])<1.1e-7);assert.ok(s.values[i]>=0&&s.values[i]<=1);}assert.ok(s.path.length>=s.shortest.length);details.push({seed,iterations:s.iteration,moves:s.path.length-1,shortest:s.shortest.length-1});checks++;}
 return {passed:checks,details};}
export const result=verify();
console.log(JSON.stringify(result,null,2));
