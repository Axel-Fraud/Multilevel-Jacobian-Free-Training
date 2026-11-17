# Multilevel Jacobian-Free Training of Fixed-Point Neural Networks

**Numerical implementation, verification, and computational analysis.**

A reproducible numerical study of iterative neural computation: how states converge, how approximate gradients behave, and how multilevel sampling changes the cost of learning. Five experiments connect analytical reference solutions, independently checked gradients, three-seed neural training comparisons, and a visual planning demonstration.

![Discounted fixed-point maze planning](../Animations/P4_Maze_Convergence.gif)

*Discounted Bellman iteration propagates value through the maze and recovers a shortest path verified by breadth-first search. This planning demonstration is separate from the trained neural regression model.*

### Numerical highlights

- **Gradient checks:** implicit and detached-state JFB gradients agree with finite differences to relative error below 1e-9.
- **Multilevel estimation:** exact finite-population expectation checks, coupled correction variances, and replicated mean-square-error studies.
- **Training:** MLMC–JFB reaches nearly the same validation loss as fixed-budget JFB with about **4.5× less modeled arithmetic work** in this small experiment, including pilot costs. Wall-clock gains are smaller and reported separately.
- **Robustness:** contraction-strength and hierarchy sweeps show how numerical accuracy and estimator efficiency change.

The computational study is complete. Local reports and the PDE extension are in `Report/`; the interactive desktop application is introduced in the repository README.

## Run

Python 3.10+ with NumPy, Matplotlib, and Pillow. No GPU, model downloads, API keys, or external datasets are needed.

```bash
git clone https://github.com/Axel-Fraud/Multilevel-Jacobian-Free-Training.git
cd Multilevel-Jacobian-Free-Training
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_all.py
```

To regenerate training plots from stored results, use `python P3_Training.py --plot-only`. To update the static maze figure without regenerating the animation, use `python P4_Maze.py --plot-only`.

Run one experiment with `python run_all.py --only 3`, or run `python verify.py` after the saved results exist. Windows activation: `.venv\Scripts\activate`.

## Experiments

| Program | Numerical question | Outputs |
|---|---|---|
| `P1_Analytic.py` | Can we verify contraction error, residual bounds, and both gradient implementations? | Exact affine diagnostic; finite-difference checks |
| `P2_Estimator.py` | Do coupled multilevel updates reduce variance per unit work? Are they unbiased for the declared target? | Correction variance, level probabilities, MSE–work study, update distribution |
| `P3_Training.py` | Do the savings survive actual neural training? | Five methods × three seeds; loss against updates, counted work, and measured time |
| `P4_Maze.py` | Can an iterative fixed-point planner solve a real planning instance? | Maze/value/path figure; convergence GIF; exact BFS comparisons |
| `P5_Robustness.py` | How sensitive are the gains to contraction and the hierarchy? | Six contraction bounds × five base budgets; equal-MSE variance–work gains |

`core.py` implements the neural model, solvers, gradients, estimator, and operation counters. `style.py` handles shared figure styling. `run_all.py` is the reproducible entry point; `verify.py` performs independent numerical checks.

## Model and target

The trained diagnostic is a **12-state contractive recurrent network**, not a Transformer:

`f_B(z;x) = tanh(Az + Bx)`, with fixed `||A||_2 = 0.88 < 1`.

Only `B` is trained. The input has three Gaussian features plus a bias coordinate. A fixed readout predicts a noiseless equilibrium teacher target. The dataset has 3,072 training and 512 validation examples. All five methods share data, initializations, minibatch schedules, learning rate, and 600 SGD updates for each of three seeds.

- **Implicit:** converged forward state and an independently solved adjoint system.
- **Fine JFB:** 64 forward iterations and one detached-state local backward.
- **Adaptive JFB:** per-example residual stopping at 1e-7, then one local backward.
- **MLMC–JFB:** a two-iteration base plus a randomized coupled correction over budgets 4, 8, 16, 32, 64. Probabilities are refreshed every 50 steps using a separate 128-example pilot, with a positive floor.
- **Coarse JFB:** two iterations, with no fine corrections.

The randomized estimator is `G_0 + (G_H - G_(H-1))/p_H`. Its expectation is the **finest-level JFB mean**, not the exact implicit gradient. Both paired updates use the same sample, parameters, and trajectory. One local backward differentiates the loss at `f_B(stopgrad(z);x)`, matching the theoretical proposal's finite-state definition.

The maze solver is **classical discounted Bellman value iteration**, validated by breadth-first search. It is a separate demonstration, not evidence that the trained regression network solves mazes.

## Reading the outputs

- `Figures/`: five complete study figures, each as a high-resolution PNG and PDF.
- `Figures/Panels/`: individual vector panels for readable inclusion in a short report.
- `Animations/P4_Maze_Convergence.gif`: 55 sampled **actual iteration states**, ending with the verified shortest route.
- `Results/`: raw arrays, training histories, checkpoints, summaries, environment metadata, and verification results.

The comparison uses one matched learning rate rather than a separate hyperparameter search for each method; it is a controlled diagnostic, not a claim of optimal method tuning.

The first three experiments form the main neural-training study. Robustness and the PDE maze extension provide supporting experiments; see `Report/` for local report sources.

## Cost and uncertainty

Arithmetic work is a leading-operation proxy. A forward sample costs `d² + d*ninput`; a local backward costs `d*ninput + 4d`; an implicit solve adds `2d³/3 + 2d²`. Nonlinear scalar operations and Python overhead are omitted. These are explicit approximations, not hardware FLOP measurements.

Training counters include **pilot work**. Measured training times include pilots and validation; the training-only operation proxy excludes validation. The frozen-parameter robustness study excludes pilot overhead and is labeled accordingly. Runtime on this tiny CPU model is short and machine-dependent: a reduction in modeled work is not the same factor of wall-clock acceleration.

Training bands show the **observed range across three seeds**, not a confidence interval. MSE bands show approximate 95% Monte Carlo intervals across 192 independent estimates per batch size. Frozen-estimator means refer to the finite empirical data distribution. Teacher-generated validation is an independent sample from the same synthetic distribution; there is no claim of generalization to language or puzzle benchmarks.

## Selected figures

### Training performance

![Training performance of implicit and multilevel JFB methods](../Figures/P3_Training_Comparison.png)

### Multilevel estimator analysis

![Variance and computational efficiency of multilevel JFB estimation](../Figures/P2_Multilevel_Estimator.png)

See [`Figures/`](../Figures/) for all five studies and individual PDF panels suitable for a technical paper. Numerical output and independent verification records are in [`Results/`](../Results/).

## References underlying the project

Only the three references used in Paul's theoretical proposal are linked here:

1. Movahedi et al., *Fixed-Point Reasoners: Stable and Adaptive Deep Looped Transformers* (2026). https://arxiv.org/abs/2606.18206
2. Fein-Ashley and Rashidinejad, *Solve the Loop: Attractor Models for Language and Reasoning* (2026). https://arxiv.org/abs/2605.12466
3. Fung et al., *JFB: Jacobian-Free Backpropagation for Implicit Networks* (2022). https://doi.org/10.1609/aaai.v36i6.20619

The code is an original controlled numerical study motivated by those methods; it does not reproduce their Transformer architectures or published performance.


## PDE maze extension

`P6_Maze_PDE.py` solves the original maze using Laplace's equation, reached through source-free heat relaxation. The start is fixed at one, the goal at zero, and walls have zero flux. Its harmonic route matches the original 248-move Bellman route exactly. The stencil's neighbor-averaging equation connects the PDE to iterative fixed-point state refinement; this is a classical solver, not a trained maze network.

Run separately with `python P6_Maze_PDE.py --out Results/P6_Maze_PDE`. This also creates a comparison figure, an animation, and independent correctness checks. The separate two-column report is `Report/pde_journal.tex`; `Report/main.tex` is unchanged. See `Report/README_PDE.md` for the looped-maze limitations and additional details.
