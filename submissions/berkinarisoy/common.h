#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include <stdexcept>
#include <string>

inline void check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
}

// Allocating memory takes longer than some of our kernels, so every buffer is kept and reused by the next call.
// Pinned buffers live on the CPU side. The GPU can copy to and from them by itself while the CPU does something else.
enum MemoryKind { GPU, PINNED };
struct Buffer {
    MemoryKind kind;
    void* ptr = nullptr;
    size_t bytes = 0;

    template <class T> T* get(size_t count) {
        const size_t need = count * sizeof(T);
        if (need > bytes) {
            if (ptr) kind == GPU ? cudaFree(ptr) : cudaFreeHost(ptr);
            ptr = nullptr;
            bytes = 0;
            check(kind == GPU ? cudaMalloc(&ptr, need) : cudaMallocHost(&ptr, need), "allocate memory");
            bytes = need;
        }
        return (T*)ptr;
    }
};

// convert.cpp. These run on the CPU, and copy_and_max returns the largest absolute value it has seen.
double copy_and_max(double* out, const double* in, size_t n);
double copy_and_max(float* out, const double* in, size_t n);
void widen(double* out, const float* in, size_t n);

// attention.cu and stencil.cu. These start work on the GPU, and all their pointers refer to GPU memory.
void attention(const double* P, const double* M, int N, int D, bool precise, double* energy);
void scatter(double* grid, const int* cell, const double* energy, int N);
void stencil(double* grid, int H, int W, int steps, double dt);
