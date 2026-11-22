"""Ring of N rooms: the maximal safety controller, stored once per symmetry class of cells.

Same model as problems/rooms.py. Sits between problems/rooms_naive.py (H stored for every cell) and
problems/rooms.py (one table for one room). A cell is one cell index per room, so there are n^N cells;
a command is one heater level per room, so there are 3^N commands.

1. Abstraction: the one-room table of problems/rooms.py. A command keeps the ring in [LOW, HIGH] when it
   keeps every room in it.
2. Safety domain: every cell, because every (left, own, right) triple has a safe level (rooms.ipynb,
   section 4). Algorithm 1 would stop after its first iteration, so it is not run.
3. Controller: H(cell) = every safe command (Theorem 2), the maximal safety controller.
   Rotating the ring or reversing it maps H(cell) to H(moved cell), with the commands moved the same way:
   every room has the same f, and f is symmetric in T_{i-1} and T_{i+1}. So H is stored only for the
   smallest cell of each class, about n^N / (2N) cells instead of n^N.

Ids: a cell id is its cell indices in base n, room 1 first (rooms_naive order, without the outside cell 0).
A command id is its level indices in base 3, room 1 first (rooms_naive.U order). Comparing two ids
compares the cells room by room, so the smallest cell of a class is the one with the smallest id.
"""
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from problems.rooms import LEVELS, n

N = 8                     # number of rooms
N_U = len(LEVELS)         # heater levels per room
CHUNK = 4096              # classes per chunk when building H, to bound memory
CHUNK_CELLS = 1 << 20     # cells per chunk when finding the classes, to bound memory
THREADS = max(1, int(os.environ.get("SYMBOLIC_THREADS", os.cpu_count() or 1))-1)   # chunks run at once; 1 = no threads


def to_digits(ids, base):
    """Ids (...) -> (..., N) uint8 digits in base, room 1 first (1 byte per room instead of 8)."""
    digits = np.asarray(ids, dtype=np.int64)[..., None] // base ** np.arange(N - 1, -1, -1) % base
    return digits.astype(np.uint8)


def to_ids(digits, base):
    """(..., N) digits in base, room 1 first -> ids (...)."""
    return np.asarray(digits, dtype=np.int64) @ base ** np.arange(N - 1, -1, -1)


def commands():
    """(3^N, N) heater level of each room in each command, same order as rooms_naive.U."""
    return np.asarray(LEVELS)[to_digits(np.arange(N_U ** N), N_U)]


def symmetries():
    """(2N, N) room orders: row k starts the ring at room k; rows N .. 2N-1 are the same orders reversed."""
    rotations = (np.arange(N)[:, None] + np.arange(N)) % N
    return np.concatenate([rotations, rotations[:, ::-1]])


def canonical(ids):
    """Smallest cell of the class of each cell.

    Args:
        ids: (m,) cell ids.

    Returns:
        rep: (m,) id of the smallest cell among the 2N rotations and reversals of the cell.
        order: (m,) row p of symmetries() that gives it: rep has the digits cell_digits[p].

    Each order is computed from the previous one on the id itself (one room moves from one end to the
    other), so the digits are needed only once, for the reversal.
    """
    ids = np.asarray(ids, dtype=np.int64)
    top = n ** (N - 1)                                     # weight of room 1's digit
    rep = np.full(len(ids), np.iinfo(np.int64).max)
    order = np.zeros(len(ids), dtype=np.int64)

    def keep(moved, row):
        """Keep moved where it is smaller than the smallest id so far."""
        smaller = moved < rep
        rep[smaller] = moved[smaller]
        order[smaller] = row

    moved = ids
    for k in range(N):                                     # rows 0 .. N-1 of symmetries()
        keep(moved, k)
        moved = moved % top * n + moved // top             # next rotation: room 1 moves to the end
    moved = to_ids(to_digits(ids, n)[:, ::-1], n)          # the cell reversed: the only digits -> id step
    for k in range(N):                                     # rows N .. 2N-1 of symmetries()
        keep(moved, N + k)
        moved = moved % n * top + moved // n               # next reversed order: the last room moves to the front
    return rep, order


def classes():
    """(K,) sorted ids of the smallest cell of every class: the cells H is stored for."""
    def chunk(start):
        """Stored cells among the ids start .. start + CHUNK_CELLS - 1."""
        ids = np.arange(start, min(start + CHUNK_CELLS, n ** N))
        digits = to_digits(ids, n)
        ids = ids[digits[:, 0] == digits.min(axis=1)]      # a stored cell starts with its smallest digit
        return ids[canonical(ids)[0] == ids]

    # the chunks are independent; map returns them in order, so the result stays sorted
    with ThreadPoolExecutor(THREADS) as pool:
        return np.concatenate(list(pool.map(chunk, range(0, n ** N, CHUNK_CELLS))))


def maximal_controller(leaves, ids):
    """H(cell) for the given cells: every command that keeps every room in [LOW, HIGH] (Theorem 2).

    Args:
        leaves: (3, n, n, n) from rooms.one_room_table(); leaves[level, left, own, right].
        ids: (K,) cell ids, usually classes().

    Returns:
        (K, ceil(3^N / 8)) uint8: row k holds the 3^N bits of H(ids[k]), 8 per byte. Bit c is set when
        command c is safe in the cell.
    """
    safe = ~leaves
    H = np.empty((len(ids), (N_U ** N + 7) // 8), dtype=np.uint8)

    def fill(start):
        """Rows start .. start + CHUNK - 1 of H."""
        cells = to_digits(ids[start:start + CHUNK], n)    # (m, N) cell index of each room
        ok = np.ones((len(cells), 1), dtype=bool)         # (m, 1): no room combined yet
        for i in range(N):
            left, own, right = cells[:, i - 1], cells[:, i], cells[:, (i + 1) % N]   # room N is next to room 1
            room = safe[:, left, own, right].T            # (m, 3): room i safe at each level, 3 lookups per cell
            # every command of rooms 1..i-1 followed by each level of room i: (m, 3^i) -> (m, 3^(i+1));
            # room 1 stays the most significant digit, so the commands keep the rooms_naive.U order
            ok = (ok[:, :, None] & room[:, None, :]).reshape(len(cells), -1)
        H[start:start + CHUNK] = np.packbits(ok, axis=1)

    # the chunks are independent and each writes its own rows of H
    with ThreadPoolExecutor(THREADS) as pool:
        list(pool.map(fill, range(0, len(ids), CHUNK)))   # list() re-raises a chunk's error
    return H


def safe_commands(H, reps, ids):
    """H(cell) for any cells, read from the row of their class.

    Args:
        H, reps: maximal_controller(leaves, reps) and reps = classes().
        ids: (m,) cell ids.

    Returns:
        (m, 3^N) bool, True when the command is safe in the cell.
    """
    rep, order = canonical(ids)
    rows = np.unpackbits(H[np.searchsorted(reps, rep)], axis=1, count=N_U ** N).astype(bool)
    # rep is the cell with its rooms reordered by p, so command d is safe in the cell
    # when d reordered by p is safe in rep
    levels = to_digits(np.arange(N_U ** N), N_U)
    moved = np.stack([to_ids(levels[:, p], N_U) for p in symmetries()])   # (2N, C) id of each reordered command
    return np.take_along_axis(rows, moved[order], axis=1)
