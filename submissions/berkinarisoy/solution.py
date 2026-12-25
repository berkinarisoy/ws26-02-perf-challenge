"""Passes the NumPy arrays to our CUDA library, which build.sh compiles. The work happens in solver.cu."""
import ctypes
import os

import numpy as np

_library = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "liblegacyflow.so"))
_pointer = ctypes.c_void_p
_int = ctypes.c_int
_library.lf_solve.restype = _int
_library.lf_solve.argtypes = [_pointer, _pointer, _pointer, _pointer,       # P, M, grid, coords
                              _int, _int, _int, _int, _int,                 # N, D, H, W, steps
                              ctypes.c_double,                              # dt
                              _pointer, _pointer]                           # final_grid, energy (outputs)


def solve(P, M, grid, coords, steps, dt):
    # The library reads the memory directly, so the arrays must have exactly these types and no gaps.
    P = np.ascontiguousarray(P, dtype=np.float64)
    M = np.ascontiguousarray(M, dtype=np.float64)
    grid = np.ascontiguousarray(grid, dtype=np.float64)
    coords = np.ascontiguousarray(coords, dtype=np.int64)
    N, D = P.shape
    H, W = grid.shape
    final_grid = np.empty((H, W), dtype=np.float64)
    energy = np.empty(N, dtype=np.float64)

    status = _library.lf_solve(P.ctypes.data, M.ctypes.data, grid.ctypes.data, coords.ctypes.data,
                               N, D, H, W, int(steps), float(dt),
                               final_grid.ctypes.data, energy.ctypes.data)
    if status != 0:
        raise RuntimeError("lf_solve failed, see the [legacyflow] message above")
    return final_grid, energy
