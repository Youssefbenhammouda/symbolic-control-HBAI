"""Reachable sets: for every (command, cell), the index box of cells reachable in one step.

C = number of commands, N = n_cells + 1 (row 0 = the outside cell), d = number of axes.
"""
from typing import Any, Callable, Protocol

import numpy as np
import numpy.typing as npt

from backend import FLOAT, INT, xp
from core.grid import Grid, index_dtype, make_grid, ids_to_boxes, boxes_to_ranges

Boxes = tuple[npt.NDArray[np.unsignedinteger], npt.NDArray[np.unsignedinteger], npt.NDArray[np.bool_]]
# (lo, hi, leaves); lo, hi use index_dtype(grid), the smallest unsigned type that holds a cell index


class ReachMethod(Protocol):
    """Computes the transitions: (grid, problem) -> (lo, hi, leaves) for every command and cell."""
    def __call__(self, grid: Grid, problem: Any, /) -> Boxes: ...


class GridProblem(Protocol):
    """What abstraction() reads from a problem: the grid and the reach method."""
    lower: npt.ArrayLike        # (d,) grid lower bounds
    upper: npt.ArrayLike        # (d,) grid upper bounds
    n: npt.ArrayLike            # (d,) number of cells per axis
    periodic: npt.ArrayLike     # (d,) bool, True = the axis wraps (period = upper - lower)
    reach_method: ReachMethod   # the function itself, e.g. growth_bound_method


class GrowthBoundProblem(Protocol):
    """What growth_bound_method reads from a problem."""
    U: npt.ArrayLike            # (C, n_u) real value of each command
    W_lo: npt.ArrayLike         # (n_w,) disturbance lower bounds, n_w may be 0
    W_hi: npt.ArrayLike         # (n_w,) disturbance upper bounds

    def f(self, x: npt.NDArray[FLOAT], u: npt.NDArray[FLOAT], w: npt.NDArray[FLOAT]) -> npt.NDArray[FLOAT]:
        """Next state: x (m, d), u (n_u,), w (n_w,) -> (m, d)."""
        ...

    def Dx(self, u: npt.NDArray[FLOAT]) -> npt.NDArray[FLOAT]:
        """Entrywise bound of |df/dx| over the grid: u (n_u,) -> (d, d)."""
        ...

    def Dw(self, u: npt.NDArray[FLOAT]) -> npt.NDArray[FLOAT]:
        """Entrywise bound of |df/dw|: u (n_u,) -> (d, n_w)."""
        ...


class MonotoneProblem(Protocol):
    """What monotone_corners_method reads from a problem. f must be non-decreasing in x and w."""
    U: npt.ArrayLike            # (C, n_u) real value of each command
    W_lo: npt.ArrayLike         # (n_w,) disturbance lower bounds, n_w may be 0
    W_hi: npt.ArrayLike         # (n_w,) disturbance upper bounds

    def f(self, x: npt.NDArray[FLOAT], u: npt.NDArray[FLOAT], w: npt.NDArray[FLOAT]) -> npt.NDArray[FLOAT]:
        """Next state: x (m, d), u (n_u,), w (n_w,) -> (m, d)."""
        ...


def growth_bound(
    grid: Grid,
    f: Callable[..., npt.NDArray[FLOAT]],
    U: npt.ArrayLike,
    W_lo: npt.ArrayLike,
    W_hi: npt.ArrayLike,
    Dx: Callable[[npt.NDArray[FLOAT]], npt.NDArray[FLOAT]],
    Dw: Callable[[npt.NDArray[FLOAT]], npt.NDArray[FLOAT]],
) -> Boxes:
    """One-step over-approximation from every cell and command: f(x*, u, w*) -/+ (Dx @ dx + Dw @ dw).

    Args:
        grid: the state grid.
        f: dynamics, x (m, d), u (n_u,), w (n_w,) -> next x (m, d).
        U: (C, n_u) real value of each command; row c is command id c.
        W_lo, W_hi: (n_w,) disturbance bounds, n_w may be 0.
        Dx: u (n_u,) -> (d, d) entrywise bound of |df/dx| over the grid.
        Dw: u (n_u,) -> (d, n_w) entrywise bound of |df/dw|.

    Returns:
        lo, hi: (C, N, d) first and last cell index of each successor box, per axis.
        leaves: (C, N) bool, True if the box goes outside the grid. Row 0 is lo = hi = 0, leaves = True.
    """
    x_low,x_high = grid.cell_boxes()
    U = xp.asarray(U, dtype=FLOAT)
    W_lo = xp.asarray(W_lo, dtype=FLOAT)
    W_hi = xp.asarray(W_hi, dtype=FLOAT)
    x_star = (x_low + x_high) / 2           
    x_half_width = grid.width / 2           
    w_star = (W_lo+W_hi)/2

    w_half_width = (W_hi-W_lo)/2

    index_type = index_dtype(grid)
    out_lo = xp.zeros((len(U), grid.n_cells+1, grid.dim), dtype=index_type)
    out_hi = xp.zeros((len(U), grid.n_cells+1, grid.dim),dtype=index_type)
    out_leaves = xp.zeros((len(U), grid.n_cells+1),dtype=np.bool_)
    for i in range(len(U)):
        u = U[i]
        f_ev = f(x_star, u, w_star)
        s = Dx(u) @ x_half_width + Dw(u) @ w_half_width   
        lower_bound = f_ev - s
        upper_bound = f_ev + s

        lo,hi,leaves = boxes_to_ranges(grid, lower_bound,upper_bound)
        out_lo[i,1:] = lo
        out_hi[i,1:] = hi
        out_leaves[i,1:] = leaves
    out_leaves[:, 0] = True
    return out_lo, out_hi, out_leaves


def growth_bound_method(grid: Grid, problem: GrowthBoundProblem) -> Boxes:
    """Reach method: growth_bound applied to the problem's f, U, W_lo, W_hi, Dx, Dw."""
    return growth_bound(grid, problem.f, problem.U, problem.W_lo, problem.W_hi, problem.Dx, problem.Dw)


def abstraction(problem: GridProblem) -> tuple[Grid, npt.NDArray[np.unsignedinteger], npt.NDArray[np.unsignedinteger], npt.NDArray[np.bool_]]:
    """Build the grid of a problem and all its transitions with problem.reach_method.

    Args:
        problem: object with the names of GridProblem plus those its reach method reads.

    Returns:
        grid: the state grid.
        lo, hi: (C, N, d) first and last cell index of each successor box, inclusive; lo > hi wraps.
        leaves: (C, N) bool, True if the successors include the outside cell 0.
    """
    grid = make_grid(problem.lower, problem.upper, problem.n, problem.periodic)
    if not callable(problem.reach_method):
        raise TypeError(f"problem.reach_method must be a reach method such as growth_bound_method, "
                        f"got {problem.reach_method!r}")
    lo, hi, leaves = problem.reach_method(grid, problem)
    return grid, lo, hi, leaves


def monotone_corners(
    grid: Grid,
    f: Callable[..., npt.NDArray[FLOAT]],
    U: npt.ArrayLike,
    W_lo: npt.ArrayLike,
    W_hi: npt.ArrayLike,
) -> Boxes:
    """One-step over-approximation for a monotone f: [f(x_lo, u, W_lo), f(x_hi, u, W_hi)] per cell.

    f must be non-decreasing in x and w; this is not checked. The grid must have no periodic axis.

    Args:
        grid: the state grid.
        f: dynamics, x (m, d), u (n_u,), w (n_w,) -> next x (m, d).
        U: (C, n_u) real value of each command; row c is command id c.
        W_lo, W_hi: (n_w,) disturbance bounds, n_w may be 0.

    Returns:
        lo, hi, leaves: same shapes and meaning as growth_bound.
    """
    
    if bool(xp.any(xp.asarray(grid.periodic))):
        raise ValueError("monotone_corners needs a grid without periodic axes")
    x_low, x_high = grid.cell_boxes()
    U = xp.asarray(U, dtype=FLOAT)
    W_lo = xp.asarray(W_lo, dtype=FLOAT)
    W_hi = xp.asarray(W_hi, dtype=FLOAT)
    index_type = index_dtype(grid)
    out_lo = xp.zeros((len(U), grid.n_cells + 1, grid.dim), dtype=index_type)
    out_hi = xp.zeros((len(U), grid.n_cells + 1, grid.dim), dtype=index_type)
    out_leaves = xp.zeros((len(U), grid.n_cells + 1), dtype=np.bool_)
    for i in range(len(U)):
        u = U[i]
        lower_bound = f(x_low, u, W_lo)        # lower corner gives the lowest successor
        upper_bound = f(x_high, u, W_hi)       # upper corner gives the highest successor

        lo, hi, leaves = boxes_to_ranges(grid, lower_bound, upper_bound)
        out_lo[i, 1:] = lo
        out_hi[i, 1:] = hi
        out_leaves[i, 1:] = leaves
    out_leaves[:, 0] = True
    return out_lo, out_hi, out_leaves


def monotone_corners_method(grid: Grid, problem: MonotoneProblem) -> Boxes:
    """Reach method: monotone_corners applied to the problem's f, U, W_lo, W_hi."""
    return monotone_corners(grid, problem.f, problem.U, problem.W_lo, problem.W_hi)
