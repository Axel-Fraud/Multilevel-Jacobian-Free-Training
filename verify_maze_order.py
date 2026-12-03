"""Measure the spatial order of the maze stencil in a straight corridor."""
import csv
import sys

import numpy as np
from scipy.sparse.linalg import spsolve

from P6_Maze_PDE import laplacian


def corridor_error(intervals):
    # The wall rows are closed. Only the two ends have prescribed values.
    mask = np.zeros((3, intervals + 1), dtype=bool)
    mask[1, :] = True
    matrix, coords, boundary = laplacian(mask, (1, intervals), (1, 0))
    h = 1 / intervals
    x = coords[:, 1] * h
    exact = 1 - x + np.sin(np.pi * x)
    forcing = np.pi**2 * np.sin(np.pi * x)
    # The maze matrix is dimensionless, so multiply the PDE forcing by h^2.
    numerical = spsolve(matrix, boundary + h**2 * forcing)
    return np.max(np.abs(numerical - exact))


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["intervals", "spacing", "max_error", "observed_order"])
    previous = None
    for n in (8, 16, 32, 64, 128):
        error = corridor_error(n)
        order = np.log2(previous / error) if previous is not None else None
        writer.writerow([n, 1 / n, f"{error:.10g}", "" if order is None else f"{order:.5f}"])
        previous = error
    if not 1.98 < order < 2.02:
        raise RuntimeError(f"Expected second-order spatial convergence, measured {order}")
