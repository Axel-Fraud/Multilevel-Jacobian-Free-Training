# Fixed-point networks and PDE-based maze planning

This corrects the earlier interpretation: the PDE solves **the original maze**, rather than a separate heated plate.

## What the PDE does

The professor's sketch is the source-free heat equation `phi_t - Delta phi = 0`. At a fixed point in time, `phi_t = 0`, so the field satisfies Laplace's equation `Delta phi = 0`.

The same maze is the PDE domain: walls have zero normal flux, the start cell is fixed at one, and the goal at zero. The converged field is harmonic. Following lower potentials produces a route. These boundary values are an explicit modeling choice; the sketch did not label them.

The discrete Laplace equation says that a cell equals the average of its accessible neighbors. Repeating that averaging is a fixed-point recurrence, giving a direct connection to iterative neural state refinement. The experiment uses backward-Euler heat relaxation to reach the same harmonic equilibrium. This is a classical PDE solver, not a claim that the trained regression network solves mazes. The masked-wall stencil is not a regularized-delta immersed-boundary implementation.

## Reproduce

Requires Python with NumPy, SciPy, Matplotlib, and Pillow:

```bash
python P6_Maze_PDE.py --out .
```

Use `--no-animation` to skip the GIF. The script is standalone and reproduces the original maze generator (19 logical cells per direction, seed 19).

## Results and checks

- Exactly the original 721-cell maze, with 719 PDE unknowns after clamping start and goal.
- The PDE's full route matches the original saved Bellman route cell-by-cell: 248 moves, also checked against independent BFS.
- Sparse direct and conjugate-gradient Laplace solutions agree independently.
- Implicit heat relaxation reaches relative PDE residual below `1e-10` and a relative state-error certificate below `1e-7` in 192 steps; every step uses a reused sparse factorization. Update counts are not comparable in cost to Bellman sweeps.
- A spectral residual certificate bounds the heat state error; heat-step equations and a separate exact tree-voltage identity are checked.
- Six additional tree mazes match BFS. All six looped-maze routes are valid, but two are longer than BFS; the largest excess is 52 versus 44 moves. Harmonic navigation is not generally shortest-path optimization.

## Files

- `pde_journal.tex`: revised two-column report, retaining all original study topics.
- `Maze_PDE_Comparison.pdf/png`: same-maze comparison and heat convergence.
- `Maze_PDE_Heat_Relaxation.gif`: actual iteration states.
- `P6_Maze_PDE.py`: standalone new experiment.
- `P6_maze_results.json`, `P6_maze_data.npz`: recorded results and arrays.

In Overleaf, `pde_journal.tex` is selected for compilation. The original `main.tex` and original figure files are preserved. Original neural code/data: https://github.com/Axel-Fraud/Multilevel-Jacobian-Free-Training. This new extension has not been pushed to GitHub.
