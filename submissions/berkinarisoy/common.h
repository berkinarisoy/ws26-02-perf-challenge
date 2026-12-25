// GPU basics used in this project
//   kernel          a function that thousands of threads run at once; k_xxx here
//   block           a group of threads that can cooperate; blockIdx says which block, threadIdx which thread
//   warp            32 threads of a block that execute in lockstep
//   registers       private to a thread, fastest (ordinary local variables)
//   shared memory   small and fast, shared by one block
//   global memory   32 GB but slow; the only memory the CPU can copy to and from
//   __syncthreads   wait until every thread of the block gets here
//   shuffle         read a register of another thread in the same warp
//   stream          a queue of GPU work; two streams can run at the same time
//   k<<<B, T, S>>>  run kernel k with B blocks of T threads and S bytes of shared memory per block
#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include <stdexcept>
#include <string>

inline void check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
}

// Memory that is kept between calls, because allocating is slow.
// Pinned = CPU memory that the GPU can copy from and to on its own while the CPU keeps working.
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

// convert.cpp -- CPU side. Both return the largest |value|.
double copy_and_max(double* out, const double* in, size_t n);
double copy_and_max(float* out, const double* in, size_t n);
void widen(double* out, const float* in, size_t n);

// All pointers below are GPU memory.
void attention(const double* P, const double* M, int N, int D, bool precise, double* energy);   // attention.cu
void scatter(double* grid, const int* cell, const double* energy, int N);                       // stencil.cu
void stencil(double* grid, int H, int W, int steps, double dt);                                 // stencil.cu
