"""Unicycle robot (Girard, Meyer & Saoud 2024, section 3): visit R1 or R2 (only one), then R3, avoid R4.

State x = (x1, x2, heading) in m, m, rad. Command u = (speed, turn rate).
"""
from typing import Literal

import numpy as np
import numpy.typing as npt
from backend import to_numpy, xp, FLOAT, INT
from core.reach import growth_bound_method

TAU = 1.0                          # s, sampling period (Girard, Meyer & Saoud 2024, Table 1)

# ---- Grid ----
lower: npt.ArrayLike = xp.array([0.0, 0.0, -np.pi])       # (3,) lower bound of each axis
upper: npt.ArrayLike = xp.array([10.0, 10.0, np.pi])       # (3,) upper bound of each axis
n: npt.ArrayLike = xp.array([100, 100, 30])           # (3,) number of cells per axis
periodic: npt.ArrayLike = xp.array([False, False, True])    # (3,) True for the heading

# ---- Commands and disturbance ----
U: npt.ArrayLike = xp.array(np.stack(np.meshgrid([0.25,0.625,1],[-1,-0.5,0,0.5,1],indexing='ij'),axis=-1).reshape(-1,2))          # (15, 2) all (speed, turn rate) pairs, speed varies slowest
W_lo: npt.ArrayLike = xp.array([-0.05,-0.05,-0.05])        # (3,) disturbance lower bounds
W_hi: npt.ArrayLike = xp.array([0.05,0.05,0.05])        # (3,) disturbance upper bounds
reach_method = growth_bound_method                      # how the transitions are computed


def f(x: npt.ArrayLike, u: npt.ArrayLike, w: npt.ArrayLike) -> npt.NDArray[FLOAT]:
    """One time step of the robot (Girard, Meyer & Saoud 2024, eq. 16) for m points.

    Args:
        x: (m, 3) states (x1, x2, heading); not modified.
        u: (m, 2) or (2,) commands (speed, turn rate).
        w: (m, 3) or (3,) disturbances in [W_lo, W_hi].

    Returns:
        (m, 3) next states; the heading is not wrapped.
    """
    x_s = xp.array(x,dtype=FLOAT)
    w_s = xp.array(w,dtype=FLOAT)
    u_s = xp.array(u,dtype=FLOAT)
    
    x_s[...,0] = x_s[...,0] +  TAU * (u_s[...,0]*xp.cos(x_s[...,2]) + w_s[...,0])
    x_s[...,1] = x_s[...,1] +  TAU * (u_s[...,0]*xp.sin(x_s[...,2]) + w_s[...,1])
    x_s[...,2] = x_s[...,2] +  TAU * (u_s[...,1] + w_s[...,2])
    
        
    return x_s


def Dx(u: npt.ArrayLike) -> npt.NDArray[FLOAT]:
    """Bound D[i, j] >= |df_i/dx_j| for command u (2,), as a (3, 3) array (section 3.2)."""
    u_arr = to_numpy(u)
    return xp.array(
        [
            [1, 0, TAU * abs(float(u_arr[0]))],
            [0, 1, TAU * abs(float(u_arr[0]))],
            [0, 0, 1],
        ],dtype=FLOAT
    )


def Dw(u: npt.ArrayLike) -> npt.NDArray[FLOAT]:
    """Bound D[i, j] >= |df_i/dw_j| for command u (2,), as a (3, 3) array (section 3.2)."""
    return xp.array(
        [
            [TAU, 0,0],
            [0, TAU,0],
            [0, 0, TAU],
        ],dtype=FLOAT
    )



# ---- Regions and task ----
# Each region is (lower corner, upper corner) in (x1, x2, heading); label = list position + 1.

regions: list = [
    # R1, label 1
    (
        xp.array([4.0, 8.5, -xp.pi], dtype=FLOAT),
        xp.array([5.0, 9.5,  xp.pi], dtype=FLOAT),
    ),

    # R2, label 2
    (
        xp.array([8.5, 2.0, -xp.pi], dtype=FLOAT),
        xp.array([9.5, 3.0,  xp.pi], dtype=FLOAT),
    ),

    # R3, label 3
    (
        xp.array([2.0, 0.5, -xp.pi], dtype=FLOAT),
        xp.array([3.0, 1.5,  xp.pi], dtype=FLOAT),
    ),

    # R4, label 4
    (
        xp.array([3.0, 3.0, -xp.pi], dtype=FLOAT),
        xp.array([7.0, 7.0,  xp.pi], dtype=FLOAT),
    ),
]

region_kind: list[Literal["target", "obstacle"]] = [
    "target",
    "target",
    "target",
    "obstacle",
]

# Task automaton: delta[task state, label] = next task state.
# Rows: task states 0 to 4. Columns: label 0 (no region), R1, R2, R3, R4.
delta: npt.ArrayLike = xp.array(
     [  # 0 R1 R2 R3 R4
         [0, 1, 2, 0, 4], # 0: nothing visited yet
         [1, 1, 4, 3, 4], # 1: R1 visited, go to R3
         [2, 4, 2, 3, 4], # 2: R2 visited, go to R3
         [3, 3, 3, 3, 3], # 3: task done (accepting)
         [4, 4, 4, 4, 4], # 4: task failed (trap)
     ],
     dtype=INT,
 )

psi_init: int = 0
accepting: list[int] = [3]
trap: list[int] = [4]


