"""Array back end: NumPy on the CPU, CuPy on an NVIDIA GPU.

All of LGT is written against the NumPy API, so the same code runs on either device. The device is chosen once, when a
model is created (``LGT(device="cuda")``); inputs and outputs of the public functions are NumPy arrays unless the caller
passes CuPy arrays.
"""
import time

import numpy as np


def get_array_module(device="cpu"):
    """The array module for a device: NumPy for ``"cpu"``, CuPy for ``"cuda"``."""
    if device in (None, "cpu"):
        return np
    if device in ("cuda", "gpu"):
        try:
            import cupy
        except ImportError as err:  # pragma: no cover - depends on the machine
            raise ImportError("device='cuda' needs CuPy, e.g. `pip install cupy-cuda12x`") from err
        return cupy
    raise ValueError(f"unknown device {device!r}; use 'cpu' or 'cuda'")


def array_module(*arrays):
    """CuPy if any of the arguments is a CuPy array, NumPy otherwise."""
    for a in arrays:
        if type(a).__module__.split(".")[0] == "cupy":
            import cupy
            return cupy
    return np


def to_numpy(a):
    """A NumPy version of ``a`` (CuPy arrays are copied to the host; NumPy arrays pass through)."""
    return a.get() if type(a).__module__.split(".")[0] == "cupy" else np.asarray(a)


def clock(xp):
    """Wall-clock seconds, after waiting for queued GPU work, so that GPU time is attributed to the right step."""
    if xp is not np:
        xp.cuda.Device().synchronize()
    return time.perf_counter()
