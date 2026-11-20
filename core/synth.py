"""Safety and reachability synthesis (Girard, Meyer & Saoud 2024, Algorithms 1 and 2).

Tests which (command, cell) pairs keep every successor in a set R, on GPU (CuPy) or CPU threads.
Set the environment variable SYMBOLIC_THREADS=1 to use one CPU thread.
"""
from __future__ import annotations

import os
import warnings
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING
import numpy as np
import numpy.typing as npt

from backend import GPU, INT, to_numpy, xp

if TYPE_CHECKING:
    from core.grid import Grid

CHUNK = 4096          # CPU: cells per chunk, sized to fit in the CPU cache
THREADS = max(1, int(os.environ.get("SYMBOLIC_THREADS", os.cpu_count() or 1)))
_pool = ThreadPoolExecutor(THREADS) if not GPU and THREADS > 1 else None
_warned = False       # warn about the GPU fallback only once

# GPU kernel: one thread per (row, command). Built only with CuPy, compiled on first use.
_kernel = xp.ElementwiseKernel(                          # type: ignore[attr-defined]  (CuPy only)
    "raw P pos, raw V flat, raw bool stays, raw R rows, raw int32 signs, "
    "int32 n_corner, int64 n_row, int64 n_cmd, int32 use_rows",
    "bool ok",
    r"""
    const long long r = i / n_cmd;                       // which checked row
    const long long c = i - r * n_cmd;                   // which command
    const long long row = use_rows ? (long long)rows[r] : r;   // row in the prepared arrays (rows: INT)
    long long bad = 0;
    for (int k = 0; k < n_corner; ++k) {
        bad += (long long)signs[k] * (long long)flat[pos[((long long)k * n_row + row) * n_cmd + c]];
    }
    ok = stays[row * n_cmd + c] && bad == 0;
    """,
    "box_all_in_kernel") if GPU else None


def prepare_boxes(grid: Grid, lo: npt.ArrayLike, hi: npt.ArrayLike, leaves: npt.ArrayLike) -> tuple:
    """Compute the prefix-table corner positions of every successor box. Call once per abstraction.

    Args:
        grid: grid with cell counts and periodic axes.
        lo, hi: (C, N, d) any integer type, inclusive grid-index bounds; lo > hi wraps on a periodic axis.
        leaves: (C, N) bool, True if the transition may leave the grid.

    Returns:
        (positions, signs, stays); row = cell ID - 1 (cell 0 dropped), column = command.
        positions: (2^d, N-1, C) flat index of each box corner in the prefix table.
        signs: (2^d,) int32, inclusion-exclusion sign (+1 or -1) of each corner.
        stays: (N-1, C) bool, True if the transition cannot leave the grid.
    """
    lo = xp.asarray(lo)                                         # keep the input dtype, no copy
    hi = xp.asarray(hi)
    leaves = xp.asarray(leaves, dtype=bool)

    shape = tuple(int(n) for n in to_numpy(grid.n))
    periodic = [bool(p) for p in to_numpy(grid.periodic)]
    d = len(shape)
    table = tuple(n * (2 if p else 1) + 1 for n, p in zip(shape, periodic))   # periodic axes doubled
    strides = [int(np.prod(table[a + 1:])) for a in range(d)]
    pos = np.int32 if int(np.prod(table)) < 2**31 else INT       # int32 when the table allows it

    n_commands, n_cells = leaves.shape
    pair = (n_cells - 1, n_commands)                             # one row per cell, cell 0 dropped

    # Per axis: upper = (hi + 1) * stride (sign +1) and lower = lo * stride (sign -1).
    terms = []
    for axis in range(d):
        s = strides[axis]
        upper = xp.empty(pair, dtype=pos)
        lower = xp.empty(pair, dtype=pos)
        upper[...] = hi[:, 1:, axis].T                           # widen before multiplying
        xp.multiply(upper, s, out=upper)
        xp.add(upper, s, out=upper)                              # upper = (hi + 1) * s
        lower[...] = lo[:, 1:, axis].T
        xp.multiply(lower, s, out=lower)                         # lower = lo * s
        if periodic[axis]:
            wrap = (lower >= upper).astype(pos)                  # lo > hi  <=>  lo*s >= (hi+1)*s
            wrap *= shape[axis] * s
            upper += wrap                                        # wrapped range: hi becomes hi + n
        terms.append(((upper, 1), (lower, -1)))

    # A corner takes one term per axis: position = sum of terms, sign = product of signs.
    # walk goes through the axes depth-first so partial sums are reused.
    positions = xp.empty((2**d, *pair), dtype=pos)
    signs: list[int] = []

    def walk(axis: int, partial, sign: int) -> None:
        for term, term_sign in terms[axis]:
            if axis == d - 1:                                    # last axis: corner complete
                k = len(signs)
                if partial is None:
                    positions[k] = term
                else:
                    xp.add(partial, term, out=positions[k])
                signs.append(sign * term_sign)
            else:
                walk(axis + 1, term if partial is None else partial + term, sign * term_sign)

    walk(0, None, 1)                                             # corner 0: all upper terms, sign +1
    terms.clear()        # free the per-axis buffers
    stays = xp.ascontiguousarray(~leaves[:, 1:].T)
    return positions, xp.asarray(signs, dtype=np.int32), stays


def box_all_in(grid: Grid, boxes: tuple, R: npt.ArrayLike, ids: npt.ArrayLike | None = None) -> np.ndarray:
    """Check which (command, cell) pairs have all successors in R.

    Args:
        grid: the grid given to prepare_boxes.
        boxes: output of prepare_boxes.
        R: (N,) bool, allowed cells; R[0] is ignored.
        ids: optional (K,) cell IDs in 1..N-1 to check; other IDs raise ValueError.

    Returns:
        (C, N) bool, or (C, K) when ids is given (column j is cell ids[j]).
        True when the transition stays in the grid and every successor is in R; column 0 is False.
    """
    positions, signs, stays = boxes
    n_cells = stays.shape[0] + 1
    n_commands = stays.shape[1]
    R = xp.asarray(R, dtype=bool)
    if R.shape != (n_cells,):
        raise ValueError(f"R must have shape ({n_cells},), got {R.shape}")

    # Prefix table P: P[k] = number of cells not in R with index < k on every axis.
    # Periodic axes are repeated twice, as in prepare_boxes.
    shape = tuple(int(n) for n in to_numpy(grid.n))
    periodic = to_numpy(grid.periodic)
    bad_grid = xp.tile((~R[1:]).reshape(shape), tuple(2 if p else 1 for p in periodic))
    prefix = xp.zeros(tuple(m + 1 for m in bad_grid.shape), dtype=positions.dtype)
    prefix[(slice(1, None),) * len(shape)] = bad_grid          # zero padding: P[0, ...] = 0
    for axis in range(len(shape)):
        prefix = xp.cumsum(prefix, axis=axis, dtype=positions.dtype)
    flat = prefix.ravel()

    rows = None if ids is None else xp.asarray(ids, dtype=INT) - 1
    if rows is not None and rows.size and not (0 <= int(rows.min()) and int(rows.max()) < n_cells - 1):
        raise ValueError(f"ids must be cell IDs in 1..{n_cells - 1}")   # avoids negative wrap and out-of-bounds reads
    n_rows = n_cells - 1 if rows is None else int(rows.shape[0])
    out = xp.empty((n_rows, n_commands), dtype=bool)            # out[row, command]
    sign_list = [int(s) for s in to_numpy(signs)]
    step = CHUNK if not GPU else max(n_rows, 1)                # GPU fallback: one chunk

    def check(start: int) -> None:
        """Fill out for rows start..start+step (CPU path and GPU fallback)."""
        stop = min(start + step, n_rows)
        cells = slice(start, stop) if rows is None else rows[start:stop]
        bad = flat[positions[0, cells]]                         # corner 0 has sign +1
        for k in range(1, len(sign_list)):
            if sign_list[k] == 1:
                bad += flat[positions[k, cells]]
            else:
                bad -= flat[positions[k, cells]]
        xp.logical_and(stays[cells], bad == 0, out=out[start:stop])

    starts = range(0, n_rows, step)
    if _kernel is not None:                                     # GPU
        try:
            _kernel(positions, flat, stays, xp.zeros(1, dtype=INT) if rows is None else rows, signs,
                    np.int32(len(sign_list)), np.int64(n_cells - 1), np.int64(n_commands),
                    np.int32(rows is not None), out)
        except Exception as error:                              # e.g. no CUDA compiler
            global _warned
            if not _warned:
                _warned = True
                warnings.warn(f"GPU kernel unavailable, using plain CuPy instead: {error}")
            for start in starts:
                check(start)
    elif _pool is None or len(starts) <= 1:
        for start in starts:
            check(start)
    else:
        list(_pool.map(check, starts))                          # list() re-raises worker errors

    if ids is not None:
        return out.T
    ok = xp.zeros((n_commands, n_cells), dtype=bool)
    ok[:, 1:] = out.T
    return ok


def pre(grid: Grid, boxes: tuple, R: npt.ArrayLike, ids: npt.ArrayLike | None = None) -> np.ndarray:
    """Return the (N,) bool mask of cells where some command keeps every successor in R.

    Args:
        ids: optional cell IDs to check; other cells are False. Entry 0 is always False.
    """
    pre = xp.zeros(boxes[2].shape[0] + 1, dtype=bool)
    if ids is None:
        pre[1:] = xp.any(box_all_in(grid, boxes, R)[:, 1:], axis=0)
    else:
        ids = xp.asarray(ids, dtype=INT)
        pre[ids] = xp.any(box_all_in(grid, boxes, R, ids), axis=0)
    return pre



def safety(grid: Grid,lo: np.ndarray, hi: np.ndarray, leaves: np.ndarray, R: np.ndarray,)-> tuple[np.ndarray, np.ndarray]:
    """Compute the safety winning set (Girard, Meyer & Saoud 2024, Algorithm 1).

    Returns:
        win: (N,) bool, cells that can stay in R forever; win[0] is False.
        allowed: (C, N) bool, True when command c keeps every successor of the cell in win.
    """
    boxes = prepare_boxes(grid, lo, hi, leaves)    # corner positions do not depend on win

    win = xp.array(R, dtype=bool)
    win[0] = False # cell 0 is outside the grid

    while True:
        ids = xp.nonzero(win)[0]                   # only cells in win can leave it
        next_win = pre(grid, boxes, win, ids)
        if not bool(xp.any(next_win != win)): # fixed point reached
            break
        win = next_win

    allowed = box_all_in(grid, boxes, win) & win[xp.newaxis, :]
    # win[xp.newaxis, :] broadcasts win over all commands
    return win, allowed


def reachability(grid: Grid, lo: np.ndarray, hi: np.ndarray, leaves: np.ndarray, R: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute the cells that can reach R (Girard, Meyer & Saoud 2024, Algorithm 2).

    Returns:
        win: (N,) bool, cells that can reach R; win[0] is False.
        layer: (N,) INT, round in which the cell entered win; 0 in R, -1 if never.
        h: (N,) INT, lowest valid command ID at entry; -1 in R and for losing cells.
    """
    boxes = prepare_boxes(grid, lo, hi, leaves)    # corner positions do not depend on win

    win = xp.array(R, dtype=bool)
    win[0] = False
    layer = xp.full(win.shape, -1, dtype=INT)
    layer[win] = 0 # target cells are round 0
    h = xp.full(win.shape, -1, dtype=INT)
    # h[cell]: lowest valid command ID, or -1 if none.

    round_id = 0
    while True:
        ids = xp.nonzero(~win[1:])[0] + 1         # only cells not yet in win can enter
        if ids.size == 0:
            break
        valid = box_all_in(grid, boxes, win, ids)
        # valid[c, j]: command c leads cell ids[j] into win.

        new = xp.any(valid, axis=0)
        # new[j]: cell ids[j] is in Pre(win) \ win
        if not bool(xp.any(new)):
        # no new cells: fixed point reached
            break

        round_id += 1
        entering = ids[new]
        layer[entering] = round_id
        # argmax of a bool column gives the lowest valid command ID
        h[entering] = xp.argmax(valid, axis=0)[new].astype(INT)
        win[entering] = True

    return win, layer, h
