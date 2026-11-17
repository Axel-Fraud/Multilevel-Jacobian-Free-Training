# FIELD — Computational Labyrinth

### Watch two solvers find their way through the same 3D maze.

**FIELD is an interactive Mac desktop app for exploring fixed-point computation.** Orbit a glowing three-dimensional labyrinth, watch Bellman and Laplace fields evolve side by side, close a passage, and measure what happens. Shared geometry and independent numerical state turn the visualization into a reproducible experiment.

![FIELD desktop app: two synchronized 3D maze views, independent compute stopwatches, route lengths, and experiment controls](visualization/assets/field-desktop.png)

**[Open the app](#open-field-on-your-mac) · [Explore the experiment](#inside-the-app) · [Understand the measurements](#the-data) · [Read the original research](docs/RESEARCH.md)**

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
| **Benchmark · 7 runs** | Measure repeated complete solves without rendering or deliberate animation delays. |
| **Export raw data** | Save benchmark measurements as JSON through a native Mac Save dialog. |
| **Volume cutaway** | Peel away layers to inspect the interior of the 7 × 7 × 7 maze. |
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
- Median and min–max of the per-solve batch averages.
- Raw export containing every batch's duration and repetition count, iterations, residual, route length, seed, graph size, timestamp, and environment.

**Live stopwatches measure accumulated solver-update time, not animation duration.** Benchmark times include initialization, solve, and route extraction, but exclude drawing and UI delays. Sub-millisecond live totals are shown as below 1 ms. Timings depend on hardware, system load, runtime warm-up, and timer precision.

Bellman and Laplace have **different targets**. Discounted Bellman values encode shortest-path distance; harmonic relaxation solves the graph Laplace equation and may yield a longer valid route. An equal update tolerance does not establish equal solution accuracy. The benchmark describes these implementations; it is not a general ranking of the algorithms.

Full definitions and limitations are in [the experiment guide](visualization/README.md).

## The research behind FIELD

This repository began as **Multilevel Jacobian-Free Training of Fixed-Point Neural Networks**: a controlled numerical study of approximate gradients, coupled multilevel estimators, and training cost. FIELD extends its maze/PDE demonstrations into an interactive desktop experiment.

The original neural study reports nearly identical fine-JFB validation loss with **4.50× less modeled arithmetic work** and a smaller **1.18× measured runtime gain**. Those results concern a small synthetic regression model, not the 3D desktop maze.

**The current maze solvers are classical algorithms.** FIELD does not yet run a trained neural maze reasoner or demonstrate multilevel training speedups in 3D. That is a future research extension, alongside a shifting maze escape game.

- [Original neural model, experiments, figures, and references](docs/RESEARCH.md)
- [Desktop app and numerical experiment guide](visualization/README.md)
- [PDE extension and report notes](Report/README_PDE.md)
- [Numerical outputs](Results/) · [Research figures](Figures/) · [Animations](Animations/)

## Project map

| Location | Purpose |
|---|---|
| **`FIELD.app`** | Generated top-level shortcut to the Mac app. |
| **`Open FIELD.command`** | Builds when necessary and launches the app. |
| `visualization/index.html`, `style.css`, `app.js` | Interactive interface and 3D rendering. |
| `visualization/solver.js` | Seeded maze generation, Bellman, harmonic relaxation, BFS, and passage removal. |
| `visualization/benchmark.js` | Repeated complete-solve timing. |
| `visualization/desktop/` | Native Mac window, local asset server, export dialog, and build script. |
| `P1_Analytic.py`–`P6_Maze_PDE.py`, `core.py` | Original Python research experiments. |
| `Report/`, `Results/`, `Figures/`, `Animations/` | Report sources and numerical artifacts. |

## Verification

With Node.js 18+ available, run:

```sh
node visualization/solver.test.js
```

The checks cover seeded reproducibility, valid routes, Bellman agreement with the exact graph-distance formula, shortest-path lengths, connectivity after passage removal, and harmonic boundary values and residuals. Node is only needed for these checks, not for the app.

The original Python workflow remains available in [the research guide](docs/RESEARCH.md).
