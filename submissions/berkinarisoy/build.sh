#!/usr/bin/env bash
# Builds the CUDA library loaded by solution.py. Needs the cuda/12.4 module.
set -euo pipefail
cd "$(dirname "$0")"
nvcc -O3 -arch=sm_70 -std=c++17 -shared -Xcompiler -fPIC,-O3 -o liblegacyflow.so attention.cu stencil.cu solver.cu convert.cpp
