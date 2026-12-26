# berkinarisoy — LegacyFlow

**31.30 ms on the official suite** (attention 11.04, diffusion 11.05, hotspot 9.32), measured by the LegacyFlow Judge for commit `e044c3a`. Since then, the scores are computed on the Tensor Cores. This is not in the official result yet. On three [test workloads of our own](REVIEW.md#timings), it reduces the total from 27.8 to 24.3 ms, and attention from 8.1 to 5.8 ms. [Design, measurements and rejected alternatives](REVIEW.md)

## How the solver works

A CUDA library for one Tesla V100, called from `solution.py` through ctypes. It uses cuBLAS for the matrix products and OpenMP with AVX2 for the conversions on the CPU. Modules: `python/3.12-sci`, `cuda/12.4`.

- **Attention.** `Q = P M / sqrt(D)` is computed once, so the scores are one matrix product `Q P^T`. For N > 1024, the Tensor Cores compute it from FP16 numbers, with correction products for the rounding errors. The few keys that dominate the softmax are added in FP64. [Details](REVIEW.md#attention-kernelcu-streamcuh)
- **Stencil.** Each block copies a 96 × 128 tile into shared memory, computes several steps there, and writes back only the cells that are still correct. The time steps use FP32 with compensated summation. [Details](REVIEW.md#stencil-kernelcu)
- **Transfers.** Four CPU threads pack the inputs into 24-bit and 32-bit numbers, and the grid is uploaded while the GPU computes the energies. On a fast link, the result comes back directly as FP64. [Details](REVIEW.md#transfers-transfercpp-kernelcu)
- **Precision checks.** Inputs that are too large for the compact formats, or for which the Tensor Cores are not accurate enough, are solved again in FP64 from the original arrays. [Details](REVIEW.md#precision)

| File | Content |
|---|---|
| `solution.py` | `solve`: converts the arrays to the right types and passes the pointers to the library |
| `kernel.cu` | attention on the Tensor Cores, stencil kernels, GPU side of the transfers, choice of precision, order of the work |
| `stream.cuh` | attention in FP64, for few particles and as a fallback. Included by `kernel.cu` |
| `transfer.h`, `transfer.cpp` | transfer formats and their CPU side, buffers, error handling |
| `REVIEW.md` | design, accuracy, timings, rejected alternatives, limitations |
| `validate.py` | compares the results with an FP64 NumPy version on 19 difficult inputs |

## Public results

`eval.py --suite public --trials 5` on `v100_pcie`. `slurm-cn01` has two of these cards with different links, so we ran it on both:

| | Slow link (3.3 GB/s) | Fast link (13 GB/s) |
|---|---|---|
| `smoke`, `public_small`, `public_medium`, `public_bench` | all PASS | all PASS |
| Largest absolute / relative error | 9.29e-4 / 1.09e-2 | 9.29e-4 / 1.09e-2 |
| Median of `public_bench` | 1.29 ms | 0.84 ms |

The relative error is large only for cells close to 0, where the absolute tolerance of 1e-6 applies. The hotspot counterexample from `make_hack_example.py` passes too. The public cases have at most 1024 particles and therefore do not use the Tensor Cores. `validate.py` covers them.

## Reproduce

On a GPU node, from the root of the repository:

```bash
module load python/3.12-sci cuda/12.4
python3 eval.py --solution submissions/berkinarisoy/solution.py --suite public --trials 5
python3 submissions/berkinarisoy/validate.py
```

`eval.py` runs `build.sh` first, which compiles the library.

## Use of AI

This solution was developed with Claude, which wrote the code and helped with testing.

The file layout follows the [submission of Benson-mk](https://github.com/hkust-asc/ws26-02-perf-challenge/tree/3643fff7da638c633a0413d08d7ef7f49643c59e/submissions/Benson-mk). The idea to compute the attention on the Tensor Cores with a correction also came from its notes. The implementation is our own.
