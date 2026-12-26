"""Passes the NumPy arrays to our CUDA library, which build.sh compiles. The work happens in kernel.cu."""
import ctypes
import os
import weakref

import numpy as np

_library = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "liblegacyflow.so"))
_pointer = ctypes.c_void_p
_int = ctypes.c_int
_library.lf_solve.restype = _int
_library.lf_solve.argtypes = [_pointer, _pointer, _pointer, _pointer,       # P, M, grid, coords
                              _int, _int, _int, _int, _int,                 # N, D, H, W, steps
                              ctypes.c_double,                              # dt
                              _pointer, _pointer]                           # final_grid, energy (outputs)
_library.lf_borrow_result.restype = _pointer
_library.lf_borrow_result.argtypes = [ctypes.c_size_t]
_library.lf_return_result.restype = None
_library.lf_return_result.argtypes = [_pointer]


def _result_array(H, W):
    """An array in memory that belongs to the library, which reuses it when nobody needs the array any more."""
    address = _library.lf_borrow_result(H * W)
    if not address:
        raise MemoryError("no memory for the result, see the [legacyflow] message above")
    memory = np.frombuffer((ctypes.c_double * (H * W)).from_address(address), dtype=np.float64)
    # Everything that is made from this array, like a slice, keeps `memory` alive. So this runs after the last use.
    weakref.finalize(memory, _library.lf_return_result, address).atexit = False
    return memory.reshape(H, W)


def solve(P, M, grid, coords, steps, dt):
    # The library reads the memory directly, so the arrays must have exactly these types and no gaps.
    P = np.ascontiguousarray(P, dtype=np.float64)
    M = np.ascontiguousarray(M, dtype=np.float64)
    grid = np.ascontiguousarray(grid, dtype=np.float64)
    coords = np.ascontiguousarray(coords, dtype=np.int64)
    N, D = P.shape
    H, W = grid.shape
    final_grid = _result_array(H, W)
    energy = np.empty(N, dtype=np.float64)

    status = _library.lf_solve(P.ctypes.data, M.ctypes.data, grid.ctypes.data, coords.ctypes.data,
                               N, D, H, W, int(steps), float(dt),
                               final_grid.ctypes.data, energy.ctypes.data)
    if status != 0:
        raise RuntimeError("lf_solve failed, see the [legacyflow] message above")
    return final_grid, energy
