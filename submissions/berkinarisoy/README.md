# berkinarisoy — LegacyFlow

This solution runs the whole simulation on the GPU. It is written in CUDA, and `solution.py` calls the compiled library through ctypes. It needs the modules `python/3.12-sci` and `cuda/12.4`.

## Computing the energies

The original code compares every pair of particles with a double loop over their features. Most of that work is repeated: the product of a particle's features with `M` does not depend on the other particle. We compute it once for each particle, and after that every comparison is a single dot product.

This still leaves N × N scores. Instead of storing them, we go through the particles in small tiles and keep only running sums. A softmax normally needs the largest score before it can start, and we only know that at the end. We therefore use the largest score found so far, and rescale the running sums whenever a much larger one appears. The result is the same as if we had known it from the start.

This part is in `attention.cu`.

## Updating the grid

Updating the grid one step at a time means reading all of it from the GPU's main memory in every step, which is slow. We split the grid into tiles of 96 × 64 cells, copy each one into fast on-chip memory, and compute 8 steps there before writing it back.

The cells at the border of a tile become wrong during these steps, because their neighbours belong to other tiles. We let the tiles overlap and keep only the inner cells, which are still correct after 8 steps. This repeats some work, but the tiles do not have to wait for each other, and it works for any grid size.

The `tanh` and `sin` terms are replaced by a polynomial for values between -2 and 2, which covers most cells. Its error is about 1e-8.

This part is in `stencil.cu`.

## Precision and data transfer

For large grids, a good part of the time goes into copying data to and from the GPU. We send the grid in single precision, which halves the amount of data, and upload it while the GPU is already computing the energies. The scores and the grid itself are computed in double precision, because errors there would grow. If the input contains large values (above 4 in the grid or above 16 in `P`), single precision is no longer safe, and we use double precision for the upload and the softmax weights as well.

This part is in `solver.cu` and `convert.cpp`.

## Results

Measured on a `v100_pcie` with `eval.py --suite public --trials 5`. All four public cases pass, with a largest absolute error of 1.73e-05 and a largest relative error of 6.95e-04. The median time on `public_bench` is 1.12 ms.

We also compared the solution with a double precision NumPy version. On the V100 we used larger inputs than the public cases. Unusual inputs, such as zero steps, a single particle, all particles in one cell, and values up to 1000, were checked with the same kernels running in a CPU emulator. One limitation remains: it supports at most 128 features per particle.

## Use of AI

This solution was developed with Claude, which wrote the code and helped with testing.
