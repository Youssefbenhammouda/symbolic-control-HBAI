"""Time and memory of one function call, for the notebooks."""
import time
import tracemalloc


def timed(fn, *args):
    """Run fn(*args). Returns (result, seconds)."""
    t0 = time.perf_counter()
    result = fn(*args)
    return result, time.perf_counter() - t0


def peak_mb(fn, *args):
    """Run fn(*args) under tracemalloc. Returns (result, peak memory allocated during the call, in MB).

    Counts the memory allocated on the CPU only, not on the GPU.
    """
    tracemalloc.start()
    result = fn(*args)
    peak = tracemalloc.get_traced_memory()[1] / 1e6
    tracemalloc.stop()
    return result, peak
