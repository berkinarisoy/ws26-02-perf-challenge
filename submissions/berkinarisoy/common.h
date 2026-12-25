#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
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

// Numbers cross the slow link between CPU and GPU in compact formats, in pieces of PIECE numbers. The CPU side of the
// formats is in convert.cpp and the GPU side in solver.cu.
//
//   particles  32-bit integer, x * 2^28            for |x| < 8, error at most 2^-29 = 1.9e-9
//   grid       24-bit integer, x * 2^22            for |x| < 2, error at most 2^-23 = 1.2e-7
//   result     24-bit float (1 sign, 6 exponent, 17 mantissa bits), relative error at most 2^-18 = 3.8e-6
//
// A 24-bit number is stored as its low 16 bits and its high 8 bits. A piece holds all low parts, then all high parts.
constexpr size_t PIECE = 64 * 1024;
constexpr size_t PIECE_BYTES_24 = 3 * PIECE, PIECE_BYTES_32 = 4 * PIECE;
constexpr double P_SCALE = 268435456.0;     // 2^28
constexpr double GRID_SCALE = 4194304.0;    // 2^22
// The limits are one unit below 8 and 2. A number closer to them would be rounded up and no longer fit into its integer.
constexpr double P_LIMIT = 8.0 - 1.0 / P_SCALE;
constexpr double GRID_LIMIT = 2.0 - 1.0 / GRID_SCALE;

// The result format is an FP32 number without its 6 lowest mantissa bits, and with the exponent range cut to
// 2^-32 ... 2^32. FLOAT24_BIAS is the FP32 bit pattern of 2^-32, the smallest number that it can represent.
constexpr uint32_t FLOAT24_BIAS = 95u << 23;
constexpr int FLOAT24_DROPPED_BITS = 6;
constexpr double FLOAT24_LIMIT = 2147483648.0;   // 2^31

// Most of our simple kernels handle one number per thread, in blocks of 256 threads.
inline unsigned blocks_of_256(size_t n) { return (unsigned)((n + 255) / 256); }

// convert.cpp. These run on the CPU. The encoders return the largest absolute value that they have seen.
double encode_particles(void* piece, const double* in, size_t n);
double encode_grid(void* piece, const double* in, size_t n);
void decode_result(double* out, const void* piece, size_t n);

// attention.cu and stencil.cu. These start work on the GPU, and all their pointers refer to GPU memory. Real is the type
// of the softmax weights, float or double.
template <class Real> void attention(const double* P, const double* M, int N, int D, double* energy);
void scatter(double* grid, const int* cell, const double* energy, int N);
const float* stencil_fast(const double* grid, int H, int W, int steps, double dt);
void stencil_precise(double* grid, int H, int W, int steps, double dt);
