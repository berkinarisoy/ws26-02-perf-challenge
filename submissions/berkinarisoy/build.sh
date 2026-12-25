#!/usr/bin/env bash
# Compiles the CUDA library that solution.py loads. This needs the cuda/12.4 module.
set -euo pipefail
cd "$(dirname "$0")"
nvcc -O3 -arch=sm_70 -std=c++17 -shared -Xcompiler -fPIC,-O3,-mavx2,-fopenmp -o liblegacyflow.so \
    attention.cu stencil.cu solver.cu convert.cpp -lcublas -lgomp
