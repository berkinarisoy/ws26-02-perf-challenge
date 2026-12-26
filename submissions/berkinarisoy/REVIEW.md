# LegacyFlow: design and measurements

This file explains how the solver works and how we measured it. The [README](README.md) has the short version.

[Pipeline](#pipeline) · [Attention](#attention-kernelcu-streamcuh) · [Stencil](#stencil-kernelcu) · [Transfers](#transfers-transfercpp-kernelcu) · [Precision](#precision) · [Accuracy](#accuracy) · [Timings](#timings) · [Rejected alternatives](#rejected-alternatives) · [Limitations](#limitations)

## Pipeline

```
copy queue      M, coords ─ P ─ grid 0 ─ grid 1 ─ grid 2 ...
default queue               energies ───┐
band queues                             stencil 0 ─ stencil 1 ─ stencil 2 ...
down queue                                          result 0 ─ result 1 ─ result 2 ...
check queue                                                                 FP64 check
```

The queues are CUDA streams. All uploads go through one queue, in the order in which the GPU needs them. When we spread them over two queues, the small upload of `M` sometimes had to wait for the whole grid, which cost 4 ms.

A large grid is divided into horizontal bands. Each band is uploaded, computed and downloaded on its own, so the three steps overlap. (On a slow link, the result is packed and sent at the end.) The CPU threads encode one band while one of them starts the kernels for the band before it.

**Few hot cells.** If the energies go to at most 16 cells, the grid does not have to wait for them. A change travels one cell per step, so the energies only affect a window around each hot cell. We compute the whole grid without the energies, and then repeat the windows with them. Three bands go ahead of the particles, so that the GPU and the download start early.

## Attention (`kernel.cu`, `stream.cuh`)

```
S[i, j] = P[i] M P[j]^T / sqrt(D)      A = softmax(S)      U = A P      energy[i] = |U[i]|^2
```

Evaluating this for each pair costs O(N² D²). With `Q = P M / sqrt(D)`, the scores become `S = Q P^T`, and the total cost drops to O(N D² + N² D). There are two versions:

| | `attention` in `stream.cuh` | `attention_tensor` in `kernel.cu` |
|---|---|---|
| Used for | N ≤ 1024, D > 128, or as a fallback | all other inputs |
| `Q` | `cublasDgemm` | `cublasDgemm` |
| `S`, softmax and `U` | `cublasDgemm`, own kernel, `cublasDgemm` | one kernel, `k_tensor_attention` |
| Scores and weights | FP64, in GPU memory | FP32 and FP16, only in shared memory |

### One kernel on the Tensor Cores

The Tensor Cores of the V100 multiply FP16 matrices and add up the products in FP32, about 8 times faster than the FP32 units. With one kernel per step, they mostly wait for the GPU memory, which has to hold N × N scores and weights. `k_tensor_attention` therefore does everything for 64 queries × 64 keys in one block:

| Step, for each tile of 64 keys | Work of a warp (8 per block) |
|---|---|
| `scores = Q K^T` | 16 × 32 scores |
| `weights = 2^(scores - limit)` | the softmax of 8 queries |
| `U += weights K` | 32 × 32 numbers |

The next tile of keys is loaded while the block works on the current one. The queries stay in registers. For N = 10240, D = 128 the kernel takes 3.5 ms.

FP16 has only 11 significant bits, so four things keep the result accurate.

**1. Correction products.** Every number is split into `x = high + low`, two FP16 numbers:

```
A B  =  A_high B_high + A_high B_low + A_low B_high        (A_low B_low ~ 2^-24 A B is dropped)
```

**2. Exact main products.** The Tensor Cores do not round their sums, they cut off the digits that do not fit. We tested this with single products. All errors then have the same direction and add up over thousands of keys. So the high parts are multiples of a common step: 1/2048 of the largest possible weight, 1/2048 of max|P| and 1/4096 of the largest number in a row of `Q`, where the last two are rounded up to a power of 2. Sums of such numbers are exact as long as they stay below 2^24 steps.

**3. Dominant keys.** The exponential magnifies the errors of the scores, and a few keys have most of the weight. `k_tensor_limits` takes a sample of 384 keys and sets a limit for each query:

```
limit = min(average + 2.7 * standard deviation, largest sampled score + 1)
```

Keys above the limit are left out and put on a list. `k_tensor_energy` adds them in FP64. The errors of the thousands of other keys are independent and mostly cancel out. The second term matters if there are many equal particles. Without it, all weights can be tiny compared with their step.

**4. Checks.** The errors of equal particles do not cancel out, and there may be other inputs that we did not think of. So the solver does not trust the result:

- In every call, `k_exact_energy` computes 80 energies again in FP64. It runs when the stencil is finished, during the last download, so it costs nothing that we can measure, except 0.1 to 0.2 ms with few hot cells. The difference must be below 15% of the tolerance of the energy, and below 50% of the tolerance of the smallest grid cell that this energy can produce.
- For every query, the FP64 scores of the dominant keys show how large the errors are. The largest error times the largest possible weight of the other keys must be below 2e-5, and the list must not be full.

If a check fails, everything is solved again in FP64. This takes about 13 ms for N = 10240, D = 128. In 1500 runs with particles from the official generator and N from 2048 to 10240, it happened once, for N = 4096. For N just above 1024 it is more common, but there it costs less than 1 ms.

### Softmax in chunks

This is the FP64 version. The keys `j` are processed in chunks, so the memory grows with N and not with N². For every query we keep `m` (the largest score), `l` (the sum of the weights) and `U` (the weighted sum of the particles), where the weights are `2^(S - m)`. Two partial results, `a` and `b`, are merged exactly:

```
m = max(m_a, m_b)
l = l_a * 2^(m_a - m) + l_b * 2^(m_b - m)          U = U_a * 2^(m_a - m) + U_b * 2^(m_b - m)
```

The factor `log2(e)` is multiplied into `Q`, because the GPU computes `exp2` faster than `exp`. The Tensor Core version needs no `m`, because it uses the limit from the sample for all keys.

**Kernels.** `k_weights` uses one warp per query. Each thread holds 16 scores in registers, because they are needed twice: for the maximum and for the weights. The threads combine their values with warp shuffles, so the kernel needs no shared memory and no barrier.

**Lanes.** Three chunks are in progress at the same time, each in its own stream with its own cuBLAS handle and running totals. This fills the gaps at the end of each kernel, when parts of the GPU are already idle. The three totals are merged at the end with the formula above.

## Stencil (`kernel.cu`)

```
next = c + dt * (0.2 * (up + down + left + right - 4c) - 0.1 tanh(c) + 0.05 sin(c))
```

One step does little arithmetic per cell, so a step-by-step version is limited by the memory bandwidth. We use overlapped tiling instead. Each block loads one tile, computes `k` steps in shared memory, and writes back only the inner `(96 - 2k) × (128 - 2k)` cells. After `k` steps, the outer `k` rings of the tile are wrong, because their neighbours outside the tile were not updated. Blocks never wait for each other.

| | |
|---|---|
| Tile | 96 × 128 cells in FP32. The old and the new copy fill the 96 KB of shared memory exactly |
| Threads | 1024 per block, each with 12 cells of one column |
| Registers | the 12 cells, and their rounding errors if needed. Only neighbours of other threads are read from shared memory |
| Synchronization | one `__syncthreads` per step |
| Boundary | row and column indices wrap around when the tile is loaded, so any grid size works |

**Steps per pass.** A larger `k` means fewer passes over the grid, but more cells are computed twice. We choose the `k` with the smallest estimated time, where loading and storing a tile takes as long as 4 steps. For 2048 × 2048 cells the result is `k = 10`.

**Bands.** To compute `k` steps for some rows, a pass needs the `k` rows above and below them. When a band arrives, the rows below it are not there yet. So the band moves up by `k` rows in every pass, and the next band computes the rows that it left out:

```
pass 1    | band 0      | band 1       | band 2       |
pass 2    | band 0    | band 1       | band 2       |       ->  rows
pass 3    | band 0  | band 1       | band 2       |
```

No row is computed twice for this. The first rows need the last ones, because the grid is periodic, so the last band goes on past the end of the grid and computes them. For 2048 × 2048 cells and 160 steps there are 16 bands with 38 tiles per launch. Five bands are in progress at the same time and share the 80 processors (SMs) of the GPU.

**Reaction term.** The change of a cell only depends on the sum of its neighbours and on `c`:

```
next = c + 0.2 dt * (up + down + left + right + c * q(c²))        q(c²) = (0.05 sin(c) - 0.1 tanh(c)) / (0.2 c) - 4
```

`q` is replaced by a polynomial with 3 terms for |c| ≤ 0.29, and up to 10 terms for |c| ≤ 2.02. The largest cell of a tile decides, because the cells never grow. The error is at most `1.5e-7 * |c| * dt` per step. Larger cells use the hardware instructions behind `__sinf` and `__expf`.

**Compensated summation.** In FP32, adding a small change to a large cell loses digits. With compensated summation, the lost part is added back in the next step. This is only needed for more than 256 steps, for `dt < 0.01`, or for large cells, so other runs save the time.

## Transfers (`transfer.cpp`, `kernel.cu`)

| Data | Format | Error |
|---|---|---|
| Particles | 32-bit integer, `x * 2^28` | at most 1.9e-9 |
| Grid | 24-bit integer, `x * 2^22` | at most 1.2e-7 |
| Result | 24-bit float (1 sign, 6 exponent, 17 mantissa bits) | at most 3.8e-6, relative |

- **Upload.** Four CPU threads encode pieces of 65,536 numbers into small pinned buffers, which are reused as soon as the GPU has fetched them. The buffers stay in the CPU cache, which avoids a detour through main memory.
- **Download.** Each piece is decoded as soon as it has arrived, and is written with non-temporal stores, so the CPU does not load the old contents of the result first.
- **Memory nodes.** `slurm-cn01` has two memory nodes, each with its own connection. Linux puts the input arrays on the node of the program. If the upload buffers and the results are there too, reading and writing compete for one connection. `allocate_pinned` asks Linux for the other node. This reduces the time for sending a 2048 × 2048 grid to the GPU and back from 4.6 to 3.0 ms.
- **Busy memory nodes.** `slurm-cn01` and `slurm-cn02` are the same computer, and jobs on `slurm-cn02` use the other memory node. If they are busy there, results on that node arrive at 3 to 4 GB/s instead of 13 GB/s. So the library measures the speed of its downloads. After a slow one, the next 20 results go to the node of the program, and then it tries the other node again.
- **Link speed.** The two PCIe cards of `slurm-cn01` have different links: we measured 3.3 GB/s and 13 GB/s. Above 8 GB/s, decoding costs more than it saves, and the GPU writes FP64 numbers directly into the result. The library measures the speed once, on the first grid of at least 1 MB.
- **Result memory.** The first write to new memory is slow, because the operating system has to provide every page. The library therefore owns the memory of the results, and reuses it once Python has dropped the array and all its slices. Only the memory is reused, and every result is computed from scratch.

## Precision

| Quantity | Type | Reason |
|---|---|---|
| Attention for N ≤ 1024 | FP64 | costs almost no time |
| Attention for N > 1024 | FP16 with correction products, FP64 for the dominant keys | fast, and checked in every call |
| Adding the energies to the grid | FP64 | many particles can share a cell |
| Grid during the time steps | FP32, with compensated summation if needed | the changes per step are small |

The fast version is used if all of these hold, where `|M|` is the Frobenius norm:

```
max|P| < 8     max|P| * |M| <= 512     N * D * max|P|^2 + 2 <= 2^31     max|grid| < 2     0 <= dt <= 1
```

Otherwise, or if a check of the Tensor Cores fails, the transfers and the attention are FP64. The time steps are then also FP64 if `max|grid| > 16` or `dt` is outside [0, 1].

## Accuracy

All errors are in units of the allowed error `1e-6 + 1e-5 * |reference|`.

| Test | Runs | Largest error |
|---|---|---|
| Difficult inputs: unusual sizes, 0 to 1000 steps, equal particles, one cell for all particles, values up to 1000 | 101 | 0.57 |
| Official generator, N = 8192, D = 64, 96 and 128 | 360 | 0.52 |
| Inputs within `HACK_BOUNDS`, with the grid chosen so that nearly all final cells are close to 0 | 96 | 0.40 |
| Difficult inputs for the Tensor Cores: many different N, D and sizes of `M`, scores with equal signs, scores with a large constant part | 52 | 0.58 |
| 2 to 400 different particles, exactly or nearly repeated up to N = 10240 | 864 | 0.46 (energies) |

The first and the third row are compared with NumPy. The others are compared with an FP64 build of this library, whose code paths are covered by the first row. Up to 0.38 of the error comes from the 24-bit result format alone.

## Timings

The public cases are small, so we also measured three larger ones. We chose their sizes ourselves. Medians in ms, including all transfers:

| Workload | Slow link | Fast link | Fast link, commit `e044c3a` |
|---|---|---|---|
| N = 8192, D = 128, 1024 × 1024 cells, 5 steps | 6.0 | 4.6 | 8.0 |
| N = 1024, D = 64, 2048 × 2048 cells, 160 steps | 11.9 | 5.6 | 10.7 |
| N = 8192, D = 64, 2048 × 2048 cells, 40 steps, few hot cells | 10.4 | 4.7 | 8.5 |
| Total | 28.2 | 14.9 | 27.2 |

The last column was measured in the same run. With N = 10240 in the first workload, it takes 5.5 to 6.0 ms, and the total is 15.2 to 16.5 ms.

Other jobs on the computer matter too. The totals with N = 10240, while two jobs with 4 threads each went through large NumPy arrays on `slurm-cn02`:

| Version | Quiet computer | Busy computer |
|---|---|---|
| Fast link | 16.3 | 20.5 |
| Fast link, results always on the other memory node | 16.3 | 53 |
| Fast link, everything on the memory node of the program | 18.7 | 19.1 |
| Fast link, commit `e044c3a` | 30.7 | 31.1 |
| Slow link | 29.8 | 30.7 |


GPU time of the attention for N = 10240, D = 128:

| Kernel | Time |
|---|---|
| `k_tensor_limits` | 0.10 ms |
| `k_tensor_attention` | 3.52 ms |
| `k_tensor_energy` | 0.31 ms |
| `k_exact_energy`, during the last download | 0.29 ms |

## Rejected alternatives

**Attention.** Errors are in units of the allowed error in the grid, for the official generator with N = 8192, D = 128, unless noted. The current version has 0.40.

| Alternative | Result |
|---|---|
| Separate kernels for scores, softmax and `U`, with cuBLAS, our previous version | 5.9 ms instead of 4.6 ms for the first workload, partly because of the transfers |
| High parts rounded to FP16, without a common step | error 1.6, because the sums are cut off |
| Limit without `largest sampled score + 1` | same speed, but completely wrong energies for many copies of 2 to 10 particles |
| `A_low B_low` as a fourth product of the scores | 0.2 ms slower for N = 10240, and no smaller error in the grid |
| Limit at 3.0 or 3.2 standard deviations, with this fourth product | 0.1 to 0.2 ms faster than 2.7, but error 0.57 or 1.35 |
| `U` from a single FP16 product | error above 0.8 |
| 16 warps per block instead of 8 | not faster |
| Starting with the first half of the particles while the rest is uploaded | not faster |

**Stencil and transfers.**

| Alternative | Result |
|---|---|
| Whole grid at once instead of bands, our previous version | 10.7 ms instead of 5.6 ms for the second workload, partly because of the memory nodes |
| 192 × 128 tiles, updated in place | not faster |
| Pinned memory always on one of the two nodes | slower, or much slower on a busy computer, [see above](#timings) |
| Download in FP32, converted by the CPU | faster in a separate test, but not in the solver |
| Pieces of 131,072 numbers | slower |

## Limitations

- The tile size, the number of processors, the cost model and the Tensor Core kernels are tuned for the V100.
- With more than 128 features, the attention is computed in FP64, which is much slower: 23 ms for N = 9000 and D = 255, and 4.4 ms for D = 128.
- The check compares 80 energies. An error that only affects a few other queries is not detected by it, only by the check of the dominant keys.
- The buffers are kept between calls, so `solve` must not be called from several threads at the same time.
- The first calls are slower, because they allocate memory.
- The inputs must be finite.
