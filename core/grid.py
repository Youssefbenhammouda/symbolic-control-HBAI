"""Uniform grid over a box of the state space, with conversions between points, cells and boxes.

Cell id = 1 + sum(index * stride) (last axis fastest); id 0 is the outside of the grid.
"""




from backend import xp, FLOAT, INT
import numpy as np
import numpy.typing as npt

MARGIN = 1e-9   # outward widening of boxes before indexing


def _as_points(grid: "Grid", a: npt.ArrayLike, copy: bool = False) -> npt.NDArray[FLOAT]:
    """Convert a to a FLOAT xp array of shape (..., d); copy=True always returns a new array."""
    a = xp.array(a, dtype=FLOAT) if copy else xp.asarray(a, dtype=FLOAT)
    if grid.dim == 1 and (a.ndim == 0 or a.shape[-1] != 1):
        a = a[..., None]
    if a.ndim == 0 or a.shape[-1] != grid.dim:
        raise ValueError(f"points must have shape (..., {grid.dim}), got {a.shape}")
    return a

class Grid:
    """Uniform grid of cells over the box [lower, upper].

    Args:
        lower, upper: (d,) bounds of each axis.
        n: (d,) number of cells on each axis.
        periodic: (d,) True if the axis wraps around (angles).
    """
    lower: npt.NDArray[FLOAT]
    upper: npt.NDArray[FLOAT]
    n: npt.NDArray[INT]
    periodic: npt.NDArray[np.bool_]

    def __init__(self, lower: npt.ArrayLike, upper: npt.ArrayLike, n: npt.ArrayLike, periodic: npt.ArrayLike) -> None:
        # Copy the inputs; a plain number becomes shape (1,).
        self.lower = xp.atleast_1d(xp.array(lower, dtype=FLOAT))
        self.upper = xp.atleast_1d(xp.array(upper, dtype=FLOAT))
        self.n = xp.atleast_1d(xp.array(n, dtype=INT))
        self.periodic = xp.atleast_1d(xp.array(periodic, dtype=np.bool_))
        if any(a.ndim != 1 for a in (self.lower, self.upper, self.n, self.periodic)):
            raise ValueError("Grid parameters lower, upper, n, periodic must be 1-D (one value per axis).")
        if self.n.size < 1:
            raise ValueError("Grid needs at least one axis.")
        if (self.n<=0).any():
            raise ValueError("Grid needs at least one cell on each axis.")
        if (self.upper < self.lower).any():
            raise ValueError("Grid upper bound must be >= lower bound on each axis.")
        if (self.upper - self.lower <= 1e-9).any():
            raise ValueError("Grid upper bound must be > lower bound on each axis.")
        if self.lower.shape != self.upper.shape or self.lower.shape != self.n.shape or self.lower.shape != self.periodic.shape:
            raise ValueError("Grid parameters lower, upper, n, periodic must have the same shape.")

    @property
    def width(self) -> npt.NDArray[FLOAT]:
        """Cell size on each axis, shape (d,)."""
        return (self.upper - self.lower) / self.n 

    @property 
    def n_cells(self) -> int:
        """Number of cells in the grid, not counting the outside cell 0."""
        return int(np.prod(self.n))


    @property
    def stride(self) -> npt.NDArray[INT]:
        """Increase of the cell id for +1 on each axis, shape (d,); last axis is 1."""
        return  xp.concatenate([xp.cumprod(self.n[:0:-1])[::-1], xp.ones(1, dtype=INT)])

    def cell_boxes(self) -> tuple[npt.NDArray[FLOAT], npt.NDArray[FLOAT]]:
        """Lower and upper corners of every cell, in id order.

        Returns:
            lo, hi: (n_cells, d) corners; row k is cell id k + 1.
        """
        return ids_to_boxes(self, xp.arange(1, self.n_cells + 1, dtype=INT))

    @property
    def dim(self) -> int:
        """Number of axes d."""
        return self.lower.size


def make_grid(lower: npt.ArrayLike, upper: npt.ArrayLike, n: npt.ArrayLike, periodic: npt.ArrayLike) -> Grid:
    """Build a Grid from lists or arrays (same arguments as Grid)."""

    return Grid(lower, upper, n, periodic)




def points_to_ids(grid: Grid, x: npt.ArrayLike) -> npt.NDArray[INT]:
    """Cell id of each point (the abstraction map q).

    Args:
        x: (..., d) points.

    Returns:
        ids: (...) cell ids in 1 .. n_cells, or 0 for points outside the grid.
    """
    x = _as_points(grid, x, copy=True)        # copy: the periodic wrap writes into it
    lead = x.shape[:-1]
    x_gpu = x.reshape(-1, grid.dim)           # (m, d)
    if grid.periodic.any():
        # 1. Wrap periodic axes into [lower, upper)
        periodic_cols = xp.nonzero(grid.periodic)[0]
        lo = grid.lower[periodic_cols]
        xp_cols = x_gpu[:, periodic_cols]
        span = grid.upper[periodic_cols] - lo
        x_gpu[:, periodic_cols] = (xp_cols - lo) % span + lo
      
    
    # 2. Points outside the grid on a non-periodic axis (the upper bound is inside)
    flag_out_of_bounds = False
    if not grid.periodic.all():
        flag_out_of_bounds = True
        non_periodic_cols = xp.nonzero(~grid.periodic)[0]
        xs = x_gpu[:, non_periodic_cols]
        out_of_bounds_mask = ((xs < grid.lower[non_periodic_cols]) | (xs > grid.upper[non_periodic_cols])).any(axis=1)

    # 3. Index on each axis
    out = xp.floor((x_gpu - grid.lower) / grid.width).astype(INT)
    # Fix rounding of the division (0.3 / 0.1 = 2.999...) using the same boundaries as ids_to_boxes.
    out = out + (x_gpu >= grid.lower + (out + 1) * grid.width)
    out = out - (x_gpu < grid.lower + out * grid.width)
    out = xp.minimum(xp.maximum(out, 0), grid.n - 1)    # the upper bound goes to the last cell

    # 4. One id per point; points outside the grid get 0
    ids = out @ grid.stride + 1
    if flag_out_of_bounds:
        ids[out_of_bounds_mask] = 0 # type: ignore
    return ids.reshape(lead)


def ids_to_indices(grid: Grid, ids: npt.ArrayLike) -> npt.NDArray[INT]:
    """Per-axis index of each cell.

    Args:
        ids: (...) cell ids in 1 .. n_cells.

    Returns:
        idx: (..., d) 0-based index of each cell on each axis.
    """
    ids_gpu = xp.asarray(ids, dtype=INT)
    if ids_gpu.size and (ids_gpu.min() < 1 or ids_gpu.max() > grid.n_cells):
        raise ValueError(f"cell ids must be in 1..{grid.n_cells} (id 0 = outside has no indices)")
    result = (ids_gpu - 1)[..., None]          # (..., 1)
    return (result // grid.stride) % grid.n
    


def ids_to_boxes(grid: Grid, ids: npt.ArrayLike) -> tuple[npt.NDArray[FLOAT], npt.NDArray[FLOAT]]:
    """Lower and upper corners of each cell.

    Args:
        ids: (...) cell ids in 1 .. n_cells.

    Returns:
        lo, hi: (..., d) corners; the cell is [lo, hi).
    """
    return indices_to_boxes(grid, ids_to_indices(grid, ids))


def indices_to_boxes(grid: Grid, indices: npt.ArrayLike) -> tuple[npt.NDArray[FLOAT], npt.NDArray[FLOAT]]:
    """Lower and upper corners of each cell, given by its per-axis indices.

    Args:
        indices: (..., d) 0-based index on each axis, in 0 .. n-1.

    Returns:
        lo, hi: (..., d) corners, lower + index * width and lower + (index + 1) * width.
    """
    idx = xp.asarray(indices, dtype=INT)
    if idx.ndim == 0 or idx.shape[-1] != grid.dim:
        raise ValueError(f"indices must have shape (..., {grid.dim}), got {idx.shape}")
    if ((idx < 0) | (idx >= grid.n)).any():
        raise ValueError("cell indices must be in 0..n-1 on each axis")
    lo = grid.lower + idx * grid.width
    hi = grid.lower + (idx + 1) * grid.width
    return lo, hi




def boxes_to_ranges(
    grid: Grid, lo_real: npt.ArrayLike, hi_real: npt.ArrayLike
) -> tuple[npt.NDArray[INT], npt.NDArray[INT], npt.NDArray[np.bool_]]:
    """Range of cells touched by each box, widened outward by MARGIN (over-approximation).

    Args:
        lo_real, hi_real: (..., d) corners of each box.

    Returns:
        lo, hi: (..., d) first and last cell index on each axis, inclusive; lo > hi wraps on a periodic axis.
        leaves: (...) True if the box goes outside the grid on a non-periodic axis.
    """

    # 1. Widen the boxes outward
    lo_x = _as_points(grid, lo_real) - MARGIN
    hi_x = _as_points(grid, hi_real) + MARGIN

    # 2. First and last index on each axis, before clipping or wrapping
    raw_lo = xp.floor((lo_x - grid.lower) / grid.width).astype(INT)
    raw_hi = xp.floor((hi_x - grid.lower) / grid.width).astype(INT)

    # 3. Non-periodic axes: clip to [0, n-1]; clipping means the box leaves the grid
    clip_lo = xp.minimum(xp.maximum(raw_lo, 0), grid.n - 1)
    clip_hi = xp.minimum(xp.maximum(raw_hi, 0), grid.n - 1)
    clipped = (raw_lo != clip_lo) | (raw_hi != clip_hi)
    leaves = (clipped & ~grid.periodic).any(axis=-1)

    # 4. Periodic axes: wrap modulo n; n cells or more covers the whole axis
    full_turn = (raw_hi - raw_lo + 1) >= grid.n
    wrap_lo = xp.where(full_turn, 0, raw_lo % grid.n)
    wrap_hi = xp.where(full_turn, grid.n - 1, raw_hi % grid.n)

    # 5. Per axis: periodic -> wrapped, otherwise clipped
    lo = xp.where(grid.periodic, wrap_lo, clip_lo)
    hi = xp.where(grid.periodic, wrap_hi, clip_hi)
    return lo, hi, leaves


def index_dtype(grid: Grid) -> np.dtype:
    """Smallest unsigned integer type that holds every per-axis cell index (0 .. max(n) - 1)."""
    return np.min_scalar_type(int(grid.n.max()) - 1)
