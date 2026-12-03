# Solving mazes with Laplace's equation

Can a local rule find a route through an entire maze? The 2D solver fixes the entrance at one and the exit at zero, averages over open neighbors, then follows the steepest decrease. FIELD lets you compare this rule with Bellman planning in an interactive 3D maze.

| Start here | What you can reproduce |
|---|---|
| [Two-page MATH 550 report](Report/Fixed_Point_Networks_Two_Page.pdf) | The equation, convergence study, route comparison, and limitations |
| [2D Python solver](P6_Maze_PDE.py) | Heat relaxation, direct harmonic solve, and route checks against breadth-first search |
| [Manufactured-solution test](verify_maze_order.py) | Spatial convergence using the same matrix assembly as the maze |
| [FIELD app source and guide](visualization/README.md) | A seeded 3D maze with interactive Bellman, harmonic, and breadth-first solvers |

## Watch the 2D solver

![Heat diffusing from the entrance as the 2D maze solver approaches its equilibrium route](Animations/Maze_PDE_Heat_Relaxation.gif)

The left panel shows the evolving temperature. The right panel traces the final downhill route. The walls insulate the corridors and the exit stays cold. [Open the full animation](Animations/Maze_PDE_Heat_Relaxation.gif).

### The same 2D maze as a fixed-point planning problem

![Discounted Bellman values propagating across the 2D maze](Animations/P4_Maze_Convergence.gif)

The [Bellman planner](P4_Maze.py) works backward from the goal. Every sweep updates each open cell from its best neighbor. At convergence its value is the discount factor raised to the number of moves remaining, so following the highest value gives a shortest path. The [PDE solver](P6_Maze_PDE.py) instead uses the average of accessible neighbors. Both are fixed-point solvers. The learned fixed-point regression model is a separate experiment.

The two movies use the same 39 x 39 mask. Its open-cell graph is a tree, so the start and goal have only one connecting path. The exact harmonic voltage drops by 1/248 on each edge of that path and is constant along dead-end branches. A breadth-first search checks the route independently. In the [spatial refinement test](Results/maze_spatial_order.csv), halving the mesh spacing in a smooth test corridor reduces the maximum error by about four, giving order 2.0001 on the finest pair of grids.

## Explore the 3D app

![FIELD desktop app showing synchronized 3D maze views, numerical fields, route lengths, and controls](visualization/assets/field-desktop.png)

[Launch in a browser](#run-field-in-a-browser) or [build the Mac desktop app](#fresh-clone). Step through a solve, block a passage, and compare the new harmonic route with the BFS shortest path.

## Reproduce the 2D experiment

From a clone of this repository, run these commands with Python 3 and Node.js 18 or newer:

~~~sh
python -m pip install -r requirements.txt
python verify_maze_order.py
python P6_Maze_PDE.py --out maze-run --no-animation
node visualization/solver.test.js
~~~

The first Python experiment halves the mesh spacing in a straight corridor and reports maximum error and observed order. The second solves the seeded maze and writes results and figures to the requested directory. Omit the animation flag to generate the heat-relaxation movie. Compare your results with the [mesh-refinement data](Results/maze_spatial_order.csv) and [maze results](Results/P6_maze_results.json).

On the original tree maze, harmonic descent and breadth-first search both take 248 moves. Opening passages changes the answer: one looped maze takes 52 harmonic moves against a 44-move shortest path. [See the maze and convergence plots](Figures/Maze_PDE_Comparison.png).

## Run FIELD in a browser

~~~sh
python -m http.server 8000 --bind 127.0.0.1 --directory visualization
~~~

Open **http://localhost:8000**, select the side-by-side comparison, and step both solvers through the same maze. The Mac desktop build is described below.


**[Open the app](#open-field-on-your-mac) � [Explore the experiment](#inside-the-app) � [Understand the measurements](#the-data) � [Read the original research](docs/RESEARCH.md)**

## Open FIELD on your Mac

### Already built on this computer

Open the **`Fixed Reasoners`** folder in Finder and double-click **`FIELD.app`** at the top level. That is the application. It opens in its own window; Chrome and Google are not needed.

If you are looking at VS Code:

1. Find **`FIELD.app`** in the left-hand Explorer.
2. Right-click it and choose **Reveal in Finder**.
3. Double-click **FIELD** in Finder.

VS Code displays application bundles as folders; clicking a source file does not launch the app. The actual bundle lives at `visualization/desktop/FIELD.app`; the top-level `FIELD.app` points to it.

**To build or refresh the app:** double-click **`Open FIELD.command`** in Finder. This launcher checks the source files, rebuilds when needed, and opens the app. A Terminal window may appear while the launcher works; the visualization itself runs in a separate app window. Quit an older running copy before opening a rebuilt version.

### Fresh clone

Requires **macOS 13+** and Apple's **Xcode Command Line Tools** to build. The repository contains source; the generated application bundle is intentionally excluded from Git.

```sh
git clone https://github.com/Axel-Fraud/Multilevel-Jacobian-Free-Training.git
cd Multilevel-Jacobian-Free-Training
bash visualization/desktop/build.sh
```

Then double-click the generated top-level **FIELD.app**. No Python, Node.js, package installation, model download, or external account is required to run the built desktop app. Its assets are bundled locally.

## Inside the app

| Control | What to explore |
|---|---|
| **Propagate / Pause / Step** | Watch the actual numerical field evolve, or inspect one update at a time. |
| **Compare two solvers** | View the same maze with a shared camera and independent solver states. |
| **Update rule** | Compare discounted Bellman or breadth-first search against harmonic Laplace relaxation. |
| **Compute stopwatches** | See each solver's accumulated update time alongside iteration counts and route lengths. |
| **Benchmark � 7 runs** | Measure repeated complete solves without rendering or deliberate animation delays. |
| **Export raw data** | Save benchmark measurements as JSON through a native Mac Save dialog. |
| **Volume cutaway** | Peel away layers to inspect the interior of the 7 x 7 x 7 maze. |
| **Block route & recompute** | Remove a passage after verifying an alternate route exists, then restart both solvers. |
| **New maze** | Generate the next deterministic maze seed. |
| **Immersive view** | Expand the scene; drag to orbit and scroll to zoom. |

The moving tracer follows the route extracted from the computed field. Colors come from numerical values. Glow and camera movement make those computations visible.

## The data

FIELD reports **iterations, maximum update residual, extracted route length, BFS shortest-path length, and compute time**. Both comparison views use the same iteration budget per playback tick. A short route can appear before its field has fully converged.

The repeatable benchmark uses:

- The same maze, start, and goal for both methods.
- One discarded warm-up batch, then **seven measured batches per method** in alternating order.
- Complete solves repeated for **at least 50 ms per batch**, divided by repetition count to reduce timer-resolution effects.
- Median and min-max of the per-solve batch averages.
- Raw export containing every batch's duration and repetition count, iterations, residual, route length, seed, graph size, timestamp, and environment.

**Live stopwatches measure accumulated solver-update time, not animation duration.** Benchmark times include initialization, solve, and route extraction, but exclude drawing and UI delays. Sub-millisecond live totals are shown as below 1 ms. Timings depend on hardware, system load, runtime warm-up, and timer precision.

Bellman and Laplace have **different targets**. Discounted Bellman values encode shortest-path distance; harmonic relaxation solves the graph Laplace equation and may yield a longer valid route. An equal update tolerance does not establish equal solution accuracy. The benchmark describes these implementations; it is not a general ranking of the algorithms.

Full definitions and limitations are in [the experiment guide](visualization/README.md).

## The research behind FIELD

This repository began as **Multilevel Jacobian-Free Training of Fixed-Point Neural Networks**: a controlled numerical study of approximate gradients, coupled multilevel estimators, and training cost. FIELD extends its maze/PDE demonstrations into an interactive desktop experiment.

The original neural study reports nearly identical fine-JFB validation loss with **4.50x less modeled arithmetic work** and a smaller **1.18x measured runtime gain**. Those results concern a small synthetic regression model, not the 3D desktop maze.

**The current maze solvers are classical algorithms.** FIELD does not yet run a trained neural maze reasoner or demonstrate multilevel training speedups in 3D. That is a future research extension, alongside a shifting maze escape game.

- [Original neural model, experiments, figures, and references](docs/RESEARCH.md)
- [Desktop app and numerical experiment guide](visualization/README.md)
- [PDE extension and report notes](Report/README_PDE.md)
- [Numerical outputs](Results/) � [Research figures](Figures/) � [Animations](Animations/)

## Project map

| Location | Purpose |
|---|---|
| **`FIELD.app`** | Generated top-level shortcut to the Mac app. |
| **`Open FIELD.command`** | Builds when necessary and launches the app. |
| `visualization/index.html`, `style.css`, `app.js` | Interactive interface and 3D rendering. |
| `visualization/solver.js` | Seeded maze generation, Bellman, harmonic relaxation, BFS, and passage removal. |
| `visualization/benchmark.js` | Repeated complete-solve timing. |
| `visualization/desktop/` | Native Mac window, local asset server, export dialog, and build script. |
| `P1_Analytic.py`-`P6_Maze_PDE.py`, `core.py` | Original Python research experiments. |
| `Report/`, `Results/`, `Figures/`, `Animations/` | Report sources and numerical artifacts. |

## Verification

With Node.js 18+ available, run:

```sh
node visualization/solver.test.js
```

The checks cover seeded reproducibility, valid routes, Bellman agreement with the exact graph-distance formula, shortest-path lengths, connectivity after passage removal, and harmonic boundary values and residuals. Node is only needed for these checks, not for the app.

The original Python workflow remains available in [the research guide](docs/RESEARCH.md).
