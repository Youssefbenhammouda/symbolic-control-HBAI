"""Array backend: CuPy on the GPU if it works, otherwise NumPy.

Set FORCE_CPU=1 to force NumPy. FLOAT and INT set the precision for the whole code base.
"""
import os
from typing import TYPE_CHECKING, TypeAlias
import numpy as np

FLOAT: TypeAlias = np.float64      # states, bounds, boxes
INT: TypeAlias = np.int64          # cell ids and indices

GPU = False

if TYPE_CHECKING:
    import numpy as xp      # editor type hints only
else:
    xp = np
    if os.environ.get("FORCE_CPU") != "1":
        try:
            import cupy as cp
            cp.cuda.runtime.getDeviceCount()        # fails without a driver or GPU
            cp.zeros(1).sum()                       # fails if the CUDA libraries are broken
            cp.cuda.compiler.compile_using_nvrtc('extern "C" __global__ void k() {}')   # fails if the CUDA compiler is missing
            xp, GPU = cp, True
        except Exception:
            pass

if GPU:
    print("Using CuPy on the GPU")
else:
    print("Using NumPy on the CPU")

def to_numpy(a):
    """Return `a` as a NumPy array on the CPU."""
    if GPU:
        import cupy
        return cupy.asnumpy(a)
    return np.asarray(a)


def synchronize():
    """Wait for queued GPU work to finish (no-op on CPU)."""
    if GPU:
        import cupy
        cupy.cuda.Device().synchronize()
