"""Cell labels and reachability synthesis on the product of the grid abstraction and a task automaton.
Shared inputs (not modified): grid with N cells (cell 0 is outside); lo, hi (C, N, d) INT successor bounds;
leaves (C, N) bool; labels (N,) INT in 0..L-1; delta (T, L) INT, next task state per [state, label].
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from backend import xp, FLOAT, INT,to_numpy

from core.grid import Grid, ids_to_boxes, points_to_ids
from core.synth import box_all_in, prepare_boxes
from typing import Literal

def label_cells(
    grid: Grid,
    regions: list[tuple[np.ndarray, np.ndarray]],
    kinds: list[Literal["target", "obstacle"]],
) -> np.ndarray:
    """Assign a region label to each cell.

    Args:
        grid: the grid.
        regions: list of (lower, upper) bounds, each shape (d,).
        kinds: "target" or "obstacle", one per region.

    Returns:
        (N,) INT labels: region index starting at 1, 0 for no region; labels[0] = 0.
        A target covers cells fully inside it; an obstacle covers cells it touches and overrides targets.
    """
    if len(regions) != len(kinds):
        raise ValueError("Provide one kind per region.")

    if any(kind not in ("target", "obstacle") for kind in kinds):
        raise ValueError(
            'Region kinds must be "target" or "obstacle".'
        )

    shape = tuple(int(n) for n in to_numpy(grid.n))
    width = grid.width

    labels = xp.zeros(grid.n_cells + 1, dtype=INT)
    label_grid = labels[1:].reshape(shape)

    # Cell bounds along each axis.
    axis_lo = []
    axis_hi = []

    for axis, n in enumerate(shape):
        indices = xp.arange(n, dtype=INT)
        lower = grid.lower[axis] + indices * width[axis]

        axis_lo.append(lower)
        axis_hi.append(lower + width[axis])

    # Obstacles last, so they override targets.
    for wanted_kind in ("target", "obstacle"):
        for region_id, ((lower, upper), kind) in enumerate(
            zip(regions, kinds), start=1
        ):
            if kind != wanted_kind:
                continue

            lower = xp.nextafter(
                xp.asarray(lower, dtype=FLOAT), -xp.inf
            )
            upper = xp.nextafter(
                xp.asarray(upper, dtype=FLOAT), xp.inf
            )

            slices = []

            for axis in range(len(shape)):
                if kind == "target":
                    # cell_lo >= region_lo
                    start = xp.searchsorted(
                        axis_lo[axis], lower[axis], side="left"
                    )

                    # cell_hi <= region_hi
                    stop = xp.searchsorted(
                        axis_hi[axis], upper[axis], side="right"
                    )

                else:
                    # cell_hi >= region_lo (contact counts)
                    start = xp.searchsorted(
                        axis_hi[axis], lower[axis], side="left"
                    )

                    # cell_lo <= region_hi (contact counts)
                    stop = xp.searchsorted(
                        axis_lo[axis], upper[axis], side="right"
                    )

                slices.append(slice(int(start), int(stop)))

            label_grid[tuple(slices)] = region_id

    return labels

def product_reach(
    grid: Grid,
    lo: npt.ArrayLike,
    hi: npt.ArrayLike,
    leaves: npt.ArrayLike,
    labels: npt.ArrayLike,
    delta: npt.ArrayLike,
    accepting: list[int],
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[INT], npt.NDArray[INT]]:
    """Find the (task state, cell) pairs from which an accepting task state can be reached.

    Args:
        accepting: accepting task-state IDs (other inputs: see module docstring).

    Returns:
        win: (T, N) bool, winning pairs; column 0 is False.
        layer: (T, N) INT, round in which the pair entered win; 0 if accepting, -1 if losing.
        h: (T, N) INT, lowest valid command at entry; -1 if accepting or losing.
    """
    leaves = xp.asarray(leaves, dtype=bool)
    labels = xp.asarray(labels, dtype=INT)
    delta = xp.asarray(delta, dtype=INT)

    if bool(xp.any((labels < 0) | (labels >= delta.shape[1]))):
        raise ValueError(
            "Every label must be between 0 and delta.shape[1] - 1"
        )

    n_commands, n_cells = leaves.shape
    n_task = delta.shape[0]
    win = xp.zeros((n_task, n_cells), dtype=bool) # win[psi, j]: from cell j in task state psi, acceptance is reachable
    layer = xp.full((n_task, n_cells), -1, dtype=INT)
    h = xp.full((n_task, n_cells), -1, dtype=INT)
    accepting_ids = xp.asarray(accepting, dtype=INT)
    win[accepting_ids, 1:] = True 
    layer[win] = 0

    if n_commands == 0:
        return win, layer, h

    boxes = prepare_boxes(grid, lo, hi, leaves)    # corner positions do not depend on win
    cells = xp.arange(n_cells, dtype=INT)
    next_task = delta[:, labels] # next task state for each (task state, destination cell)
    round_id = 0

    # Rows of win read by each task state, and which rows gained cells in the last round.
    reads = [to_numpy(xp.unique(next_task[p])) for p in range(n_task)]
    last_win_tasks = np.zeros(n_task, dtype=bool)
    last_win_tasks[accepting] = True
    while True:
        entering = xp.zeros_like(win)
        # win is updated only after all task states, so every row uses the previous round.
        for psi in range(n_task):
            if psi in accepting:
                continue
            if not last_win_tasks[reads[psi]].any():
                continue   # no row read by psi changed last round, so row psi cannot change
            destinations = win[next_task[psi], cells]
            if not bool(xp.any(destinations)):
                continue
            ids = xp.nonzero(~win[psi][1:])[0] + 1
            if ids.size == 0:
                continue                                       # row already wins everywhere

            # valid[c, j]: command c leads cell ids[j] into a winning pair
            valid = box_all_in(grid, boxes, destinations, ids)
            new = xp.any(valid, axis=0)
            entering[psi, ids] = new
            h[psi, ids[new]] = xp.argmax(valid, axis=0)[new]
        last_win_tasks = to_numpy(xp.any(entering, axis=1))
        if not bool(xp.any(entering)):
            break
        round_id += 1
        layer[entering] = round_id
        win |= entering

    return win, layer, h


def start_task_state(
    grid: Grid,
    labels: npt.ArrayLike,
    delta: npt.ArrayLike,
    psi_init: int,
    x0: npt.ArrayLike,
) -> int:
    """Return the task state after observing the label of the initial cell.

    Args:
        psi_init: task state before the first observation.
        x0: (d,) FLOAT initial position; ValueError if outside the grid.

    Returns:
        delta[psi_init, labels[cell of x0]] as an int.
    """
    labels = xp.asarray(labels, dtype=INT)
    delta = xp.asarray(delta, dtype=INT)
    x0 = xp.asarray(x0, dtype=FLOAT)
    cell = int(points_to_ids(grid, x0.reshape(1, -1))[0])

    if cell == 0:
        raise ValueError("Initial position is outside the grid")

    return int(delta[psi_init, labels[cell]])


def command(h: npt.ArrayLike, psi: int, cell: int) -> int:
    """Return the command ID of controller h for task state psi and cell.

    Raises IndexError for IDs outside h, ValueError where h is -1.
    """
    h = xp.asarray(h)
    if not 0 <= psi < h.shape[0] or not 0 <= cell < h.shape[1]:
        raise IndexError("Task state or cell ID is outside the controller.")
    command_id = int(h[psi, cell])
    if command_id == -1:
        raise ValueError("No command is available for this task state and cell.")
    return command_id
