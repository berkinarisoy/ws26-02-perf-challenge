// Called by solution.py: upload the inputs, run the three stages, download the results.
//
// A kernel launch or an "Async" copy only joins a queue (a stream) and returns at once, so the CPU can go on. The grid is
// uploaded through a second stream, while attention is running:
//
//   default stream   upload P -> attention ------------> scatter -> stencil -> download
//   copy stream                  upload grid ----------^
//
// For large grids the copies cost most, so the grid travels as FP32, which halves its size.
#include "common.h"
#include <malloc.h>
#include <algorithm>
#include <cstdio>

// FP32 keeps 7 digits. That is accurate enough for these sizes; larger inputs use FP64 for the grid and the weights.
constexpr double LARGE_GRID = 4.0, LARGE_P = 16.0;

constexpr size_t PIECE = 64 * 1024;    // numbers per copy

// Uploads in pieces, so that the GPU copies one piece while the CPU prepares the next. Returns the largest |value|.
template <class T>
static double upload(T* gpu, T* pinned, const double* cpu, size_t n, cudaStream_t stream) {
    double largest = 0.0;
    for (size_t begin = 0; begin < n; begin += PIECE) {
        const size_t count = std::min(PIECE, n - begin);
        largest = std::max(largest, copy_and_max(pinned + begin, cpu + begin, count));
        check(cudaMemcpyAsync(gpu + begin, pinned + begin, count * sizeof(T), cudaMemcpyHostToDevice, stream), "upload");
    }
    return largest;
}

// Downloads in up to 16 pieces and converts each one as soon as it has arrived. An event marks a point in a stream.
static void download(double* cpu, float* pinned, const float* gpu, size_t n) {
    static cudaEvent_t arrived[16] = {};
    const size_t piece = std::max(PIECE, (n / 16 + 64) / 64 * 64);    // a multiple of 64 keeps the pieces aligned
    for (size_t begin = 0, k = 0; begin < n; begin += piece, ++k) {
        const size_t count = std::min(piece, n - begin);
        if (!arrived[k]) check(cudaEventCreate(&arrived[k]), "create event");
        check(cudaMemcpyAsync(pinned + begin, gpu + begin, count * sizeof(float), cudaMemcpyDeviceToHost), "download");
        check(cudaEventRecord(arrived[k]), "record event");
    }
    for (size_t begin = 0, k = 0; begin < n; begin += piece, ++k) {
        check(cudaEventSynchronize(arrived[k]), "wait for download");
        widen(cpu + begin, pinned + begin, std::min(piece, n - begin));
    }
}

template <class From, class To>
__global__ void k_convert(const From* in, To* out, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = (To)in[i];
}

static void solve(const double* P_cpu, const double* M_cpu, const double* grid_cpu, const long long* coords, int N, int D,
                  int H, int W, int steps, double dt, double* out_grid, double* out_energy) {
    static Buffer P_buf{GPU}, M_buf{GPU}, grid_buf{GPU}, small_buf{GPU}, cell_buf{GPU}, energy_buf{GPU};
    static Buffer P_pin{PINNED}, grid_pin{PINNED}, cell_pin{PINNED};
    static cudaStream_t copy = nullptr;
    static cudaEvent_t grid_ready = nullptr;
    if (!copy) {
        check(cudaStreamCreateWithFlags(&copy, cudaStreamNonBlocking), "create stream");
        check(cudaEventCreate(&grid_ready), "create event");
    }

    // Particles. (row, column) becomes one cell number.
    double* P = P_buf.get<double>((size_t)N * D);
    double* M = M_buf.get<double>((size_t)D * D);
    int* cell = cell_buf.get<int>(N);
    int* cell_cpu = cell_pin.get<int>(N);
    double* energy = energy_buf.get<double>(N);
    for (int i = 0; i < N; ++i) cell_cpu[i] = (int)(coords[2 * i] * W + coords[2 * i + 1]);
    check(cudaMemcpyAsync(M, M_cpu, sizeof(double) * D * D, cudaMemcpyHostToDevice), "upload M");
    check(cudaMemcpyAsync(cell, cell_cpu, sizeof(int) * N, cudaMemcpyHostToDevice), "upload cells");
    const bool large_P = upload(P, P_pin.get<double>((size_t)N * D), P_cpu, (size_t)N * D, 0) > LARGE_P;

    // Stage 1, while the grid is uploaded.
    attention(P, M, N, D, large_P, energy);
    const size_t cells = (size_t)H * W;
    double* grid = grid_buf.get<double>(cells);
    float* small_grid = small_buf.get<float>(cells);
    double* pinned = grid_pin.get<double>(cells);
    const bool large_grid = upload(small_grid, (float*)pinned, grid_cpu, cells, copy) > LARGE_GRID;
    if (large_grid) {
        check(cudaStreamSynchronize(copy), "finish upload");    // `pinned` is about to be reused
        upload(grid, pinned, grid_cpu, cells, copy);
        if (!large_P) attention(P, M, N, D, true, energy);      // again, with FP64 weights
    }
    check(cudaEventRecord(grid_ready, copy), "record event");
    check(cudaStreamWaitEvent(0, grid_ready, 0), "wait for grid");

    // Stages 2 and 3, in FP64.
    const int blocks = (int)((cells + 255) / 256);
    if (!large_grid) k_convert<<<blocks, 256>>>(small_grid, grid, cells);
    scatter(grid, cell, energy, N);
    stencil(grid, H, W, steps, dt);

    // Results.
    k_convert<<<blocks, 256>>>(grid, small_grid, cells);
    check(cudaGetLastError(), "launch k_convert");
    download(out_grid, (float*)pinned, small_grid, cells);
    check(cudaMemcpy(out_energy, energy, sizeof(double) * N, cudaMemcpyDeviceToHost), "download energy");
}

// C entry point for ctypes. Returns 0 on success.
extern "C" int lf_solve(const double* P, const double* M, const double* grid, const long long* coords, int N, int D, int H,
                        int W, int steps, double dt, double* out_grid, double* out_energy) {
    // Let the C library keep freed memory: getting a fresh 8 MB output array from the system costs about 1 ms.
    static const bool once = mallopt(M_MMAP_THRESHOLD, 32 << 20) && mallopt(M_TRIM_THRESHOLD, 0x7fffffff);
    (void)once;
    try {
        solve(P, M, grid, coords, N, D, H, W, steps, dt, out_grid, out_energy);
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "[legacyflow] %s\n", e.what());
        return 1;
    }
}
