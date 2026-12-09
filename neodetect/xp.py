"""NumPy or CuPy: the array module for registration and preprocessing.

Registration (``register``) and preprocessing (``preprocess``) run on the
GPU when the shift-and-stack does (backend ``cupy``, see ``backend``),
unless ``NEOFIND_PREP_GPU=0``. The same code serves both: CuPy arrays go
through NumPy's functions (NEP 18 dispatch), and only the image filters
(``ndimage``) and array creation name their module. Sums, products and
comparisons give the same values on either; the spline and convolution
filters agree to float rounding (~1e-7 relative), which can flip a pixel
right at a mask threshold now and then.

Steps that are fast already, or need SciPy's ``find_objects`` (the frame's
sky, its stars' sharpness, connected-region shapes), stay on the CPU.
"""

import os

import numpy as np
from scipy import ndimage as _sndi

PREP_GPU_ENV = "NEOFIND_PREP_GPU"

try:  # pragma: no cover - GPU only
    import cupy as _cp
    import cupyx.scipy.ndimage as _cndi
    HAVE_CUPY = True
except Exception:  # ImportError, or CUDA libraries missing
    _cp = _cndi = None
    HAVE_CUPY = False

_memory_limited = False


def use_gpu(backend: str = "auto") -> bool:
    """Registration and preprocessing on the GPU: with the ``cupy`` stack
    backend (``auto`` resolves to it on a GPU that passes its self-test),
    unless ``NEOFIND_PREP_GPU=0``."""
    if os.environ.get(PREP_GPU_ENV, "1").strip() == "0" or not HAVE_CUPY:
        return False
    from .backend import resolve
    try:
        ok = resolve(backend) == "cupy"
    except Exception:
        return False
    if ok:  # pragma: no cover - GPU only
        global _memory_limited
        if not _memory_limited:
            from .backend import _apply_gpu_memory_limit, gpu_limit
            _apply_gpu_memory_limit(_cp, gpu_limit())
            _memory_limited = True
    return ok


def module(gpu: bool):
    """(array module, its ndimage)."""
    return (_cp, _cndi) if gpu else (np, _sndi)


def of(*arrays):
    """(array module, its ndimage) of ``arrays``: CuPy if any is a CuPy array."""
    if HAVE_CUPY and any(isinstance(a, _cp.ndarray) for a in arrays):
        return _cp, _cndi
    return np, _sndi


def to(xp, a):
    """``a`` as an array of module ``xp`` (no copy when it already is one)."""
    if xp is np:
        return host(a)
    return xp.asarray(a)


def host(a):
    """``a`` as a NumPy array."""
    if HAVE_CUPY and isinstance(a, _cp.ndarray):
        return _cp.asnumpy(a)
    return np.asarray(a)
