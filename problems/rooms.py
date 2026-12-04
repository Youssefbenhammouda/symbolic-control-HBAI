"""Ring of N rooms, each with a heater: keep every room in [LOW, HIGH] degrees forever.

f is non-decreasing in every temperature, so one room's next cells come from the lowest and highest
corners of its (left, own, right) cells. One table of 3 x n^3 entries covers every N.

Each room has its own heater, so the maximal safety controller is one set of safe levels per room:
controller() stores it per (left, own, right) triple and commands() reads it for a cell of the ring.
"""
import numpy as np

N = 268_435_456           # number of rooms (2^28): the simulation of rooms.ipynb needs about 11 GB
T_E = -1.0                # outside temperature
T_H = 50.0                # heater temperature
ALPHA = 0.45              # heat exchange between neighbouring rooms
BETA = 0.045              # heat loss to the outside
GAMMA = 0.09              # heater strength
LEVELS = [0.0, 0.3, 0.6]  # heater levels

LOW, HIGH = 17.0, 22.0    # safe band of every room
n = 10                    # cells per room
WIDTH = (HIGH - LOW) / n  # 0.5 degree per cell
MARGIN = 1e-9             # outward widening of boxes before indexing

SMALL = np.uint8          # cell indices and safe-level bits: 1 byte per room instead of 8
assert n <= 256 and len(LEVELS) <= 8, "cell indices and level bits no longer fit in SMALL"


def f(x, u):
    """One step of the ring. x: (m, N) temperatures, u: (m, N) or (N,) heater levels. Returns (m, N).

    T_i' = T_i + ALPHA*(T_{i+1} + T_{i-1} - 2*T_i) + BETA*(T_E - T_i) + GAMMA*(T_H - T_i)*u_i, room N next to room 1.
    """
    x = np.asarray(x, dtype=np.float64)
    # Same formula with the T_i terms grouped, built in place: with millions of rooms every
    # temporary is a full copy of x.
    new = np.roll(x, -1, axis=-1)                    # T_{i+1}
    new += np.roll(x, 1, axis=-1)                    # + T_{i-1}
    new *= ALPHA
    new += (1 - 2 * ALPHA - BETA) * x
    new += BETA * T_E
    new += GAMMA * (T_H - x) * np.asarray(u)
    return new


def f_middle_room(left, own, right, u):
    """One step of one room from its own and its neighbours' temperatures (same formula as f)."""
    return own + ALPHA * (right + left - 2 * own) + BETA * (T_E - own) + GAMMA * (T_H - own) * u


def one_room_table():
    """Cells one room can reach in one step, for every heater level and (left, own, right) cell.

    Returns:
        lo, hi: (3, n, n, n) first and last reachable cell, lo[level, left, own, right].
        leaves: (3, n, n, n) True if the room can leave [LOW, HIGH].
    """
    left, own, right = np.indices((n, n, n))            # cell index of each room in the triple
    lo, hi, leaves = [], [], []
    for u in LEVELS:
        lowest = f_middle_room(LOW + left * WIDTH, LOW + own * WIDTH, LOW + right * WIDTH, u)
        highest = f_middle_room(LOW + (left + 1) * WIDTH, LOW + (own + 1) * WIDTH, LOW + (right + 1) * WIDTH, u)
        raw_lo = np.floor((lowest - MARGIN - LOW) / WIDTH).astype(np.int64)
        raw_hi = np.floor((highest + MARGIN - LOW) / WIDTH).astype(np.int64)
        lo.append(np.clip(raw_lo, 0, n - 1))
        hi.append(np.clip(raw_hi, 0, n - 1))
        leaves.append((raw_lo < 0) | (raw_hi > n - 1))
    return np.stack(lo), np.stack(hi), np.stack(leaves)


def winning_domain(leaves):
    """First iteration of Algorithm 1, one room at a time.

    Returns:
        (n, n, n) bool: win[left, own, right] is True when some heater level keeps the room in [LOW, HIGH].

    Each room has its own heater, so a cell of the ring keeps a safe command exactly when every room has a
    safe level. When win is all True no cell is removed: the fixed point is reached at the first iteration
    and the winning domain is every cell of [LOW, HIGH]^N.
    """
    return ~leaves.all(axis=0)


def controller(leaves):
    """Maximal safety controller: h[left, own, right] = every heater level that keeps the room in [LOW, HIGH].

    The safe levels are stored as bits: bit k of h is set when LEVELS[k] is safe. For LEVELS = [0, 0.3, 0.6],
    h = 6 (binary 110) means 0.3 and 0.6. A command of the ring is safe exactly when every room gets one of
    its safe levels, so h holds every safe command of every cell, for any N.
    """
    assert winning_domain(leaves).all(), "some cell triple has no safe heater level: the winning domain is smaller"
    shifts = np.arange(len(LEVELS), dtype=SMALL)[:, None, None, None]   # bit k for level k
    return np.bitwise_or.reduce((~leaves).astype(SMALL) << shifts, axis=0)


def to_cells(x):
    """Cell index 0 .. n-1 of every room. x: (..., N) temperatures."""
    cells = np.asarray(x) - LOW        # float copy of x, then reused in place
    cells /= WIDTH
    np.floor(cells, out=cells)
    np.clip(cells, 0, n - 1, out=cells)
    return cells.astype(SMALL)


def commands(h, cells):
    """All the safe commands of a cell: the safe heater levels of every room, as bits (see controller).

    cells: (..., N) cell indices. Returns (..., N): any choice of one safe level per room is a safe command.
    """
    out = np.empty(cells.shape, h.dtype)
    # interior rooms: left, own and right are views of cells, no copy
    out[..., 1:-1] = h[cells[..., :-2], cells[..., 1:-1], cells[..., 2:]]
    # the ring closes: room 1 is next to room N
    out[..., 0] = h[cells[..., -1], cells[..., 0], cells[..., 1]]
    out[..., -1] = h[cells[..., -2], cells[..., -1], cells[..., 0]]
    return out
