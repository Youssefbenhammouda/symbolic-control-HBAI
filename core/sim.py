"""Closed-loop simulation of the symbolic controller on the real dynamics.

Each step: find the cell of x, read the command, apply f with a random disturbance, update psi.
"""
from typing import Protocol

import numpy as np
import numpy.typing as npt

from backend import FLOAT, INT, to_numpy, xp
from core.grid import Grid, points_to_ids
from core.product import command, start_task_state


class SimProblem(Protocol):
    """What simulate() reads from a problem."""
    U: npt.ArrayLike            # (C, n_u) real value of each command
    W_lo: npt.ArrayLike         # (n_w,) disturbance lower bounds
    W_hi: npt.ArrayLike         # (n_w,) disturbance upper bounds
    delta: npt.ArrayLike        # (T, L) task automaton
    psi_init: int               # task state before the first observation
    accepting: list[int]        # task states that mean success

    def f(self, x: npt.NDArray[FLOAT], u: npt.NDArray[FLOAT], w: npt.NDArray[FLOAT]) -> npt.NDArray[FLOAT]:
        """Next state: x (m, d), u (n_u,), w (n_w,) -> (m, d)."""
        ...


def simulate(
    problem: SimProblem,
    grid: Grid,
    labels: npt.ArrayLike,
    h: npt.ArrayLike,
    x0: npt.ArrayLike,
    rng: np.random.Generator,
    max_steps: int = 10_000,
) -> tuple[npt.NDArray[FLOAT], npt.NDArray[INT], npt.NDArray[INT]]:
    """Run the controller on the real system from x0 until the task state is accepting.

    Args:
        labels: (N,) region label of each cell.
        h: (P, N) command id per (task state, cell), -1 if not winning.
        x0: (d,) initial state.
        rng: random generator for the disturbances.
        max_steps: stop with an error after this many steps.

    Returns:
        xs: (T+1, d) states x(0) .. x(T); angles are not wrapped.
        psis: (T+1,) task state after each x(t).
        cmds: (T,) command id applied at each step.
    """
    W_lo = to_numpy(problem.W_lo).astype(FLOAT)                         # NumPy: the rng draws on the CPU
    W_hi = to_numpy(problem.W_hi).astype(FLOAT)
    U = xp.asarray(problem.U, dtype=FLOAT)
    labels = xp.asarray(labels, dtype=INT)
    delta = xp.asarray(problem.delta, dtype=INT)
    accepting = set(problem.accepting)

    x = xp.array(x0, dtype=FLOAT).reshape(1, -1)                         # copy: x0 is not modified
    psi = start_task_state(grid, labels, delta, problem.psi_init, x[0])
    cell = int(points_to_ids(grid, x)[0])
    if psi not in accepting and int(xp.asarray(h)[psi, cell]) == -1:
        raise ValueError(f"x0 = {x[0].tolist()} is not in the winning set (task state {psi}, cell {cell})")

    xs, psis, cmds = [x[0]], [psi], []
    while psi not in accepting:
        if len(cmds) == max_steps:
            raise RuntimeError(f"task not done after {max_steps} steps")
        c = command(h, psi, cell)
        w = xp.asarray(rng.uniform(W_lo, W_hi), dtype=FLOAT)            # new disturbance at each step
        x = problem.f(x, U[c], w)
        cell = int(points_to_ids(grid, x)[0])
        if cell == 0:
            raise RuntimeError(f"left the grid at step {len(cmds) + 1}: x = {x[0].tolist()}")
        psi = int(delta[psi, labels[cell]])
        xs.append(x[0])
        psis.append(psi)
        cmds.append(c)

    return xp.stack(xs), xp.asarray(psis, dtype=INT), xp.asarray(cmds, dtype=INT)
