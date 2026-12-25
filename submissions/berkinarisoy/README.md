# berkinarisoy — LegacyFlow

A CUDA library for one Tesla V100, called from `solution.py` through ctypes. It uses cuBLAS for the matrix products and OpenMP with AVX2 for the conversions on the CPU. Modules: `python/3.12-sci`, `cuda/12.4`.

| File | Content |
|---|---|
| `solution.py` | `solve`: converts the arrays to the right types and passes the pointers to the library |
| `solver.cu` | order of the work, transfers, result memory, choice of precision |
| `attention.cu` | scores, softmax, energies |
| `stencil.cu` | adding the energies to the grid, time steps |
| `convert.cpp`, `common.h` | transfer formats (CPU side), buffers, error handling |
| `validate.py` | compares the results with an FP64 NumPy version on 15 difficult inputs |

## Pipeline

```
default queue  decode P ─ attention ─────────────── decode grid ─ scatter ─ stencil ─ encode ─ download
copy queue     M, coords, P ─ grid ───────────────┘
CPU            encode P ─ encode grid ─────────────────────────────────────────────── decode result
```

The copy queue is a non-blocking CUDA stream, so the grid is uploaded while the GPU computes the energies. All uploads go through this one queue, in the order in which the GPU needs them. When we spread them over two queues, the small upload of `M` sometimes had to wait for the whole grid, which cost 4 ms.

## Attention (`attention.cu`)

```
S[i, j] = P[i] M P[j]^T / sqrt(D)      A = softmax(S)      U = A P      energy[i] = |U[i]|^2
```

Evaluating this for each pair costs O(N² D²). With `Q = P M / sqrt(D)`, the scores become `S = Q P^T`, and the total cost drops to O(N D² + N² D). `Q` and `S` are computed with `cublasDgemm`, and `U` with `cublasSgemm`.

**Softmax in chunks.** The keys `j` are processed in chunks of 512, so the memory grows with N and not with N². For every query we keep `m` (the largest score), `l` (the sum of the weights) and `U` (the weighted sum of the particles), where the weights are `2^(S - m)`. Two partial results, `a` and `b`, are merged exactly:

```
m = max(m_a, m_b)
l = l_a * 2^(m_a - m) + l_b * 2^(m_b - m)          U = U_a * 2^(m_a - m) + U_b * 2^(m_b - m)
```

The factor `log2(e)` is multiplied into `Q`, because the GPU computes `exp2` faster than `exp`.

**Kernels.** `k_weights` uses one warp per query. Each thread holds 16 scores in registers, because they are needed twice: for the maximum and for the weights. The threads combine their values with warp shuffles, so the kernel needs no shared memory and no barrier.

**Lanes.** Three chunks are in progress at the same time, each in its own stream with its own cuBLAS handle and running totals. This fills the gaps at the end of each kernel, when parts of the GPU are already idle. The three totals are merged at the end with the formula above.

## Stencil (`stencil.cu`)

```
next = c + dt * (0.2 * (up + down + left + right - 4c) - 0.1 tanh(c) + 0.05 sin(c))
```

One step does little arithmetic per cell, so a step-by-step version is limited by the memory bandwidth. We use overlapped tiling instead. Each block loads one tile, computes `k` steps in shared memory, and writes back only the inner `(96 - 2k) × (128 - 2k)` cells. After `k` steps, the outer `k` rings of the tile are wrong, because their neighbours outside the tile were not updated. Blocks never wait for each other.

| | |
|---|---|
| Tile | 96 × 128 cells in FP32. The old and the new copy fill the 96 KB of shared memory exactly |
| Threads | 1024 per block, each with 12 cells of one column |
| Registers | the 12 cells and their rounding errors. Only neighbours of other threads are read from shared memory |
| Synchronization | one `__syncthreads` per step |
| Boundary | row and column indices wrap around when the tile is loaded, so any grid size works |

**Steps per pass.** A larger `k` means fewer passes over the grid, but more cells are computed twice. We choose the `k` with the smallest estimated time, in units of one step of one tile:

```
time(k) = ceil(tiles(k) / 80) * (steps + 4 * passes(k))
```

80 is the number of processors (SMs) of the GPU, and loading and storing a tile takes as long as 4 steps. For 2048 × 2048 cells the result is `k = 7`: 450 tiles, and 32% more cells than the grid has.

**Reaction term.** `-0.1 tanh(c) + 0.05 sin(c)` is replaced by `c * p(c²)`. `p` has 6 terms if all cells of a warp satisfy |c| ≤ 1, and 10 terms up to |c| ≤ 2. The approximation error is at most 1e-7. Larger cells use the hardware instructions behind `__sinf` and `__expf`.

## Transfers (`solver.cu`, `convert.cpp`)

| Data | Format | Error |
|---|---|---|
| Particles | 32-bit integer, `x * 2^28` | at most 1.9e-9 |
| Grid | 24-bit integer, `x * 2^22` | at most 1.2e-7 |
| Result | 24-bit float (1 sign, 6 exponent, 17 mantissa bits) | at most 3.8e-6, relative |

- **Upload.** Four CPU threads encode pieces of 65,536 numbers into small pinned buffers, which are reused as soon as the GPU has fetched them. The buffers stay in the CPU cache, which avoids a detour through main memory.
- **Download.** Each piece is decoded as soon as it has arrived, and is written with non-temporal stores, so the CPU does not load the old contents of the result first.
- **Link speed.** The two PCIe cards of `slurm-cn01` have different links: we measured 3.3 GB/s and 13 GB/s. Above 8 GB/s, decoding costs more than it saves, and the GPU writes FP64 numbers directly into the result. The library measures the speed once, on the first grid of at least 1 MB.
- **Result memory.** The first write to new memory is slow, because the operating system has to provide every page. The library therefore owns the memory of the results, and reuses it once Python has dropped the array and all its slices. Only the memory is reused, and every result is computed from scratch.

## Precision

| Quantity | Type | Reason |
|---|---|---|
| Scores, and sums over several chunks | FP64 | the exponential magnifies errors in the scores |
| Softmax weights, `U` of one chunk | FP32, or FP64 for N ≤ 1024 | the error of an FP32 sum grows with its length, so it covers only one chunk |
| Adding the energies to the grid | FP64 | many particles can share a cell |
| Grid during the time steps | FP32 with compensated summation | the part lost in each addition is added back in the next step |

The fast version is used if all of these hold, where `|M|` is the Frobenius norm:

```
max|P| < 8     max|P| * |M| <= 512     N * D * max|P|^2 + 2 <= 2^31     max|grid| < 2     0 <= dt <= 1
```

Otherwise, the transfers and the softmax weights are FP64. The time steps are then also FP64 if `max|grid| > 16` or `dt` is outside [0, 1].

**Measured error**, in units of the allowed error `1e-6 + 1e-5 * |reference|`:

| Test | Runs | Largest error |
|---|---|---|
| Difficult inputs: unusual sizes, 0 to 1000 steps, equal particles, one cell for all particles, values up to 1000 | 101 | 0.40 |
| Official generator, N = 8192, D = 64, 96 and 128 | 360 | 0.44 |
| Inputs within `HACK_BOUNDS`, with the grid chosen so that nearly all final cells are close to 0 | 96 | 0.38 |

The first and the last row are compared with NumPy. The 360 runs are compared with an FP64 build of this library, whose code paths are covered by the first row. Up to 0.38 of the error comes from the 24-bit result format alone.

## Results

`eval.py --suite public --trials 5` on `v100_pcie`: all four cases pass. The median on `public_bench` is about 1.2 ms on the card with the slow link, and 0.85 ms on the other one.

The public cases are small, so we also measured three larger ones. We chose their sizes ourselves. Medians in ms, including all transfers:

| Workload | Slow link | Fast link |
|---|---|---|
| N = 8192, D = 128, 1024 × 1024 cells, 5 steps | 9.2 | 8.2 |
| N = 1024, D = 64, 2048 × 2048 cells, 160 steps | 13.7 | 10.7 |
| N = 8192, D = 64, 2048 × 2048 cells, 40 steps, few hot cells | 11.4 | 8.6 |

Where the time goes in the second workload with the slow link: 4.6 ms until the grid has arrived, 0.1 ms to decode it and add the energies, 4.8 ms for the time steps, and 4.2 ms for the result.

**Alternatives that we measured and rejected:**

| Alternative | Result |
|---|---|
| Our own kernel for scores, softmax and `U` instead of cuBLAS | 30–39% of the FP64 peak. 7–8 ms for N = 8192, D = 128, where the cuBLAS version needs 6–7 ms |
| Chunks of 1024 keys | same speed, but about 1.5 times the error in the energies |
| Chunks of 256 keys | 1.2 ms slower over the three workloads |
| FP64 softmax weights for all N | 2.5 to 4 ms slower over the three workloads |
| One polynomial for all \|c\| ≤ 2 | time steps up to 0.9 ms slower for 160 steps on 2048 × 2048 cells |

## Limitations

- The tile size, the number of processors and the cost model are tuned for the V100.
- The buffers are kept between calls, so `solve` must not be called from several threads at the same time.
- The first calls are slower, because they allocate memory.
- The inputs must be finite.

## Validation

On a GPU node, with the two modules loaded:

```bash
bash build.sh && python3 validate.py
```

## Use of AI

This solution was developed with Claude, which wrote the code and helped with testing.
