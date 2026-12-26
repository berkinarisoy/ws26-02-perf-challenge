# LegacyFlow: design and measurements

This file explains how the solver works and how we measured it. The [README](README.md) has the short version.

[Pipeline](#pipeline) · [Attention](#attention-kernelcu-streamcuh) · [Stencil](#stencil-kernelcu) · [Transfers](#transfers-transfercpp-kernelcu) · [Precision](#precision) · [Accuracy](#accuracy) · [Timings](#timings) · [Rejected alternatives](#rejected-alternatives) · [Limitations](#limitations)

## Pipeline

```
default queue  decode P ─ attention ─────────────── decode grid ─ scatter ─ stencil ─ encode ─ download
copy queue     M, coords, P ─ grid ───────────────┘
CPU            encode P ─ encode grid ─────────────────────────────────────────────── decode result
```

The copy queue is a non-blocking CUDA stream, so the grid is uploaded while the GPU computes the energies. All uploads go through this one queue, in the order in which the GPU needs them. When we spread them over two queues, the small upload of `M` sometimes had to wait for the whole grid, which cost 4 ms.

## Attention (`kernel.cu`, `stream.cuh`)

```
S[i, j] = P[i] M P[j]^T / sqrt(D)      A = softmax(S)      U = A P      energy[i] = |U[i]|^2
```

Evaluating this for each pair costs O(N² D²). With `Q = P M / sqrt(D)`, the scores become `S = Q P^T`, and the total cost drops to O(N D² + N² D). There are two versions:

| | `attention` in `stream.cuh` | `attention_tensor` in `kernel.cu` |
|---|---|---|
| Used for | N ≤ 1024, D > 256, or as a fallback | all other inputs |
| `Q` | `cublasDgemm` | `cublasDgemm` |
| `S` | `cublasDgemm` | `cublasGemmEx` with FP16 inputs, on the Tensor Cores |
| `U` | `cublasDgemm` | `cublasSgemm`, and FP64 for the dominant keys |
| Keys per chunk | 512 | up to 1024 |

### Scores on the Tensor Cores

The Tensor Cores of the V100 multiply FP16 matrices and add up the products in FP32, about 8 times faster than the FP32 units. FP16 has only 11 significant bits. Without a correction, the scores for D = 128 are off by 2.4e-3. Two corrections fix this.

**Correction products.** Every number is split into `x = high + low`, where `high` is `x` rounded to FP16 and `low` is the rest, also in FP16:

```
Q P^T  =  Q_high P_low^T + Q_low P_high^T + Q_high P_high^T        (Q_low P_low^T ~ 2^-24 Q P^T is dropped)

          | P_low  |
       =  | P_high |  times  | Q_high  Q_low  Q_high |             one product with rows of length 3 D
          | P_high |
```

The small corrections come first, because the FP32 sum is then still small and loses less. We measured the error of the scores for D = 128: 2.6e-6 in this order, and 7.1e-6 with the main product first.

**Dominant keys.** The exponential magnifies the errors of the scores, and a few keys have most of the weight. `k_tensor_weights` therefore gives a key the weight 0 if its score is above

```
best - 0.3 * (best - average)
```

and puts it on a list, about 100 of 10240 keys per query. At the end, `k_tensor_energy` computes the scores and weights of these keys in FP64 and adds them. The errors of the thousands of other keys are independent and mostly cancel out. The limit adapts to the size of `P` and `M`, and does not change if a constant is added to all scores. The keys are split evenly into chunks, so that every chunk has a useful average.

**Check.** The FP64 scores of the dominant keys also show how accurate the Tensor Cores were for this query. If the largest error times the largest possible weight of the other keys is above 1e-5, or if a list is full, the energy becomes NaN, and `solve_fast` starts again in FP64. Random particles stay below 3e-6. Scores that are small differences of large numbers are detected.

**Why `U` is not computed on the Tensor Cores.** This would save another 0.5 ms, but the sums of the Tensor Cores are slightly too small on average. In `U`, a sum over thousands of keys, this adds up. The errors for N = 8193, D = 2, in units of the allowed error:

| Scores | `U` | Error |
|---|---|---|
| Tensor Cores | Tensor Cores | 2.07 |
| FP32 | Tensor Cores | 2.08 |
| Tensor Cores | FP32 | 0.37 |

### Softmax in chunks

This is the FP64 version. The keys `j` are processed in chunks, so the memory grows with N and not with N². For every query we keep `m` (the largest score), `l` (the sum of the weights) and `U` (the weighted sum of the particles), where the weights are `2^(S - m)`. Two partial results, `a` and `b`, are merged exactly:

```
m = max(m_a, m_b)
l = l_a * 2^(m_a - m) + l_b * 2^(m_b - m)          U = U_a * 2^(m_a - m) + U_b * 2^(m_b - m)
```

The factor `log2(e)` is multiplied into `Q`, because the GPU computes `exp2` faster than `exp`. The Tensor Core version uses the largest score of a lane's first chunk instead of `m` for all its chunks. FP32 weights have a large enough range for this. If one still overflows, the energy becomes NaN, and `solve_fast` starts again in FP64.

**Kernels.** `k_weights` and `k_tensor_weights` use one warp per query. Each thread holds 16 or 32 scores in registers, because they are needed twice: for the maximum and for the weights. The threads combine their values with warp shuffles, so the kernels need no shared memory and no barrier.

**Lanes.** In both versions, three chunks are in progress at the same time, each in its own stream with its own cuBLAS handle and running totals. This fills the gaps at the end of each kernel, when parts of the GPU are already idle. The three totals are merged at the end with the formula above.

## Stencil (`kernel.cu`)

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

## Transfers (`transfer.cpp`, `kernel.cu`)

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
| Attention for N ≤ 1024 | FP64 | costs almost no time |
| Scores for N > 1024 | FP16 with correction products, about as accurate as FP32 | FP64 for the dominant keys, because the exponential magnifies errors |
| Softmax weights and `U` for N > 1024 | FP32 | the dominant keys are not included, so the sums and their errors are small |
| Adding the energies to the grid | FP64 | many particles can share a cell |
| Grid during the time steps | FP32 with compensated summation | the part lost in each addition is added back in the next step |

The fast version is used if all of these hold, where `|M|` is the Frobenius norm:

```
max|P| < 8     max|P| * |M| <= 512     N * D * max|P|^2 + 2 <= 2^31     max|grid| < 2     0 <= dt <= 1
```

Otherwise, or if the check of the Tensor Cores fails, the transfers and the attention are FP64. The time steps are then also FP64 if `max|grid| > 16` or `dt` is outside [0, 1].

## Accuracy

All errors are in units of the allowed error `1e-6 + 1e-5 * |reference|`.

| Test | Runs | Largest error |
|---|---|---|
| Difficult inputs: unusual sizes, 0 to 1000 steps, equal particles, one cell for all particles, values up to 1000 | 101 | 0.40 |
| Official generator, N = 8192, D = 64, 96 and 128 | 360 | 0.40 |
| Inputs within `HACK_BOUNDS`, with the grid chosen so that nearly all final cells are close to 0 | 96 | 0.38 |
| Difficult inputs for the Tensor Cores: many different N, D and sizes of `M`, duplicates, scores with equal signs, scores with a large constant part | 52 | 0.56 |

The first and the third row are compared with NumPy. The other two are compared with an FP64 build of this library, whose code paths are covered by the first row. Up to 0.38 of the error comes from the 24-bit result format alone.

## Timings

The public cases are small, so we also measured three larger ones. We chose their sizes ourselves. Medians in ms, including all transfers:

| Workload | Slow link | Fast link | Fast link, before the Tensor Cores |
|---|---|---|---|
| N = 8192, D = 128, 1024 × 1024 cells, 5 steps | 7.0 | 5.8 | 8.1 |
| N = 1024, D = 64, 2048 × 2048 cells, 160 steps | 13.7 | 10.7 | 11.1 |
| N = 8192, D = 64, 2048 × 2048 cells, 40 steps, few hot cells | 11.0 | 7.7 | 8.6 |

The second workload does not use the Tensor Cores, so its difference shows how much the timings vary between runs.

Where the time goes in the second workload with the slow link: 4.6 ms until the grid has arrived, 0.1 ms to decode it and add the energies, 4.8 ms for the time steps, and 4.2 ms for the result.

## Rejected alternatives

| Alternative | Result |
|---|---|
| FP64 scores with FP32 weights, our previous version | attention takes 8.1 ms instead of 5.8 ms for N = 8192, D = 128 |
| `U` on the Tensor Cores | 0.5 ms faster, but above the tolerance for small D, [see above](#scores-on-the-tensor-cores) |
| Main product before the corrections | 2.7 times the error in the scores |
| Dominant keys from the top 25% instead of 30% | 0.4 ms faster for N = 10240, D = 128, but the largest error in the energies grows from 3.1e-7 to 5.0e-7 |
| Chunks of 512 keys on the Tensor Cores | 0.2 ms slower for N = 10240, D = 128 and D = 64 |
| Chunks of 2048 keys on the Tensor Cores | total time equal within the noise, but twice the registers and memory |
| 2 or 4 lanes instead of 3 | not faster |
| One polynomial for all \|c\| ≤ 2 | time steps up to 0.9 ms slower for 160 steps on 2048 × 2048 cells |

## Limitations

- The tile size, the number of processors and the cost model are tuned for the V100.
- The buffers are kept between calls, so `solve` must not be called from several threads at the same time.
- The first calls are slower, because they allocate memory.
- The inputs must be finite.
