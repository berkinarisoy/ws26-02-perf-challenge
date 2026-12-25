# berkinarisoy — LegacyFlow

- **Stack:** `python/3.12-sci` + `cuda/12.4`. `build.sh` compiles a CUDA library that `solution.py` calls through ctypes.
- **Approach:**
  - **Attention (`attention.cu`).** `Q = P M` is computed once, which reduces O(N²D²) to O(N²D). The score matrix is never stored: an online softmax walks over tiles of keys. Particles are first reordered to avoid shared-memory bank conflicts. Scores are FP64, weights FP32.
  - **Stencil (`stencil.cu`).** Overlapping 96 × 64 tiles are copied to shared memory and advanced 8 steps at a time, so global memory is read once per 8 steps. The neighbour sum is FP64. For |c| ≤ 2 the reaction term is an FP32 polynomial (error below 1e-8), otherwise `tanh` and `sin`. Deposits use `atomicAdd`.
  - **Transfers (`solver.cu`, `convert.cpp`).** The grid crosses PCIe as FP32 while attention is running. The CPU converts it in pieces with SSE2 streaming stores.
  - Inputs with |grid| > 4 or |P| > 16 use FP64 for the grid upload and the weights, because FP32 rounding could exceed the tolerance there.
- **Limit:** D ≤ 128.
- **Public results (`v100_pcie`, `eval.py --suite public --trials 5`):**
  - `smoke`, `public_small`, `public_medium`, `public_bench`: all PASS (max abs error 1.73e-05, max rel error 6.95e-04)
  - `public_bench` median wall time: 1.12 ms
- **Notes / AI usage:** Developed with Claude. Checked against an FP64 NumPy reference: `steps=0`, `dt=0`, N=1, 2 × 2 grids, all particles on one cell, duplicate particles, values up to 1e3, shapes that are not multiples of the tile sizes.
