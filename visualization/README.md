# FIELD — computational labyrinth

An interactive, dependency-free visualization of real synchronous solvers on a seeded 7 × 7 × 7 maze graph. It extends the original two-dimensional planning demonstration; it does not run a trained neural network or demonstrate MLMC training gains.

## Standalone Mac app (recommended)

Double-click **`FIELD.app` at the repository root** in Finder. To build or refresh it, double-click **`Open FIELD.command`**. From VS Code, right-click the app and choose **Reveal in Finder**, then open it there. You can also run `bash visualization/desktop/build.sh` from the repository root. The generated top-level shortcut points to `visualization/desktop/FIELD.app`. Requires the Xcode Command Line Tools to build; the compiled app uses native AppKit and WebKit and runs in its own window. It includes its assets and starts a loopback-only local asset server on a dynamically assigned port. No Chrome, Google account, external service, Python process, or Node runtime is needed to run the app. Closing its last window terminates it and its server. The launcher rebuilds when source files are newer than the executable. Quit a running older copy before reopening to load updated assets. The generated app bundle and top-level shortcut are ignored by Git; source, launcher, and build script are tracked.

Raw benchmark export opens a native Save dialog.

## Optional browser preview

From the repository root:

```sh
python3 -m http.server 8000 --directory visualization
```

Open http://localhost:8000. No build step, package installation, or GPU is required. System fonts work offline; no external assets are fetched. The renderer uses perspective projection and depth-sorted Canvas drawing of the three-dimensional graph.

## Explore

- Drag to orbit, scroll to zoom, or focus the scene and use arrow keys. Immersive View expands the scene to fullscreen.
- Run/pause or single-step discounted Bellman iteration, harmonic Jacobi relaxation, or breadth-first search.
- Inspect a layer cutaway, restart a solve, or generate another deterministic maze.
- Block a passage on the current route and recompute. A passage is removed only if an alternate start–goal route still exists.
- Compare the extracted route length against an independently computed BFS reference.

## Numerical meaning

The maze is an undirected six-neighbor grid graph with randomized depth-first spanning-tree passages and 21 additional connections. Bellman fixes the goal at 1, initializes other values at 0, and updates with discount 0.985. Harmonic relaxation fixes start=1 and goal=0, initializes other cells at 0.5, and averages accessible neighbors (the graph Laplace equation). Its reported residual is the maximum absolute synchronous update, not a certified solution-error bound. BFS displays frontier size instead.

Stop tolerance is 1e-7 for maximum update. Harmonic routes require strict potential descent; if numerical plateaus prevent extraction, the interface reports that rather than substituting a BFS path. Harmonic routes may be longer than shortest paths. Compute time counts solver updates only, excludes rendering and maze generation, and is browser/machine dependent. Playback advances every 100 ms: both comparison views receive the same number of iterations. In single-view mode only, harmonic relaxation uses a 20× batch multiplier. These are presentation batches, not physical time.

The animated tracer follows the computed route. Orbiting, glow, and scene transitions are presentation effects; field colors come from the computed values. Changing a passage restarts the numerical solve; it is not an incremental learned replanner.

The future shifting-maze escape game and learned multilevel solver are separate next stages.

## Numerical regression checks

With Node.js 18+ available, run `node visualization/solver.test.js` from the repository root (or `npm test` inside this folder). The browser demo itself does not require Node.

## Side-by-side comparison and timing

Comparison mode shares exactly the same geometry, camera, cutaway, and start/goal cells. Solver values, convergence, routes, and compute clocks remain independent. Each clock sums time spent inside synchronous solver updates and route extraction, excluding rendering and intentional playback delays. It is a compute stopwatch, not elapsed animation time. Harmonic Jacobi requires many more iterations; convergence is not forced to match Bellman.

The benchmark performs one discarded warm-up batch followed by seven measured batches per method, alternating execution order. Each timing batch repeats complete solves for at least 50 ms, then divides by its repetition count to reduce timer-quantization effects. Timings include solver initialization, numerical iterations, and route extraction; exclude rendering and yields between runs. It reports medians and min/max and exports every batch with repetition count, total duration, seed, node/edge counts, tolerance, residual, iterations, route lengths, timestamp, and environment. Numerical targets differ (discounted optimal value vs harmonic potential), so equal update tolerance is not equal solution accuracy. Results describe these implementations, not general method superiority. Tiny timings are sensitive to system load and timer precision.

Neither solver is a trained neural reasoner. Spatial/temporal multilevel sampling, neural maze training, and automated shifting escape-game rules remain future work.
