"""Ring of N rooms on the generic grid pipeline (the naive way): 10^N cells and 3^N commands.

Same model and constants as problems/rooms.py. State x = (T_1 .. T_N) in degrees, command u = (u_1 .. u_N)
heater levels. The module is the problem object read by core.reach.abstraction, like problems/robot.py.
"""
import numpy as np
import numpy.typing as npt

from backend import xp, FLOAT
from core.reach import monotone_corners_method
from problems.rooms import T_E, T_H, ALPHA, BETA, GAMMA, LEVELS, LOW, HIGH, n as CELLS

N = 5                              # number of rooms; the largest that fits in memory (see rooms-naive.ipynb)

# ---- Grid ----
lower: npt.ArrayLike = xp.full(N, LOW)                 # (N,) lower bound of each room
upper: npt.ArrayLike = xp.full(N, HIGH)                # (N,) upper bound of each room
n: npt.ArrayLike = xp.full(N, CELLS)                   # (N,) cells per room
periodic: npt.ArrayLike = xp.zeros(N, dtype=bool)      # (N,) a temperature does not wrap

# ---- Commands and disturbance ----
U: npt.ArrayLike = xp.array(np.stack(np.meshgrid(*[LEVELS] * N, indexing="ij"), axis=-1).reshape(-1, N))   # (3^N, N) all heater level combinations, room 1 varies slowest
W_lo: npt.ArrayLike = xp.zeros(0)                      # (0,) no disturbance
W_hi: npt.ArrayLike = xp.zeros(0)
reach_method = monotone_corners_method                 # f is non-decreasing in every temperature


def f(x: npt.ArrayLike, u: npt.ArrayLike, w: npt.ArrayLike) -> npt.NDArray[FLOAT]:
    """One time step of the ring for m points.

    T_i' = T_i + ALPHA*(T_{i+1} + T_{i-1} - 2*T_i) + BETA*(T_E - T_i) + GAMMA*(T_H - T_i)*u_i, room N next to room 1.

    Args:
        x: (m, N) temperatures; not modified.
        u: (m, N) or (N,) heater levels.
        w: (0,) unused, there is no disturbance.

    Returns:
        (m, N) next temperatures.
    """
    x = xp.asarray(x, dtype=FLOAT)
    u = xp.asarray(u, dtype=FLOAT)
    right = xp.roll(x, -1, axis=-1)    # T_{i+1}
    left = xp.roll(x, 1, axis=-1)      # T_{i-1}
    return x + ALPHA * (right + left - 2 * x) + BETA * (T_E - x) + GAMMA * (T_H - x) * u
