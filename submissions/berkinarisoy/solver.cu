// This is the part that Python calls. It sends the inputs to the GPU, starts the computation and collects the results.
//
// For large grids, a good part of the time goes into copying data between the CPU and the GPU, so we try to keep both sides
// busy. Starting a kernel or an asynchronous copy only puts it in a queue, and the CPU continues immediately. We use
// this to upload the grid while the GPU is already computing the energies. We also send the grid in single precision,
// which halves the amount of data.

#include "common.h"
#include <malloc.h>
#include <algorithm>
#include <cstdio>

// Single precision has about 7 digits. For values up to these limits the rounding error stays well below the tolerance. If
// the input contains larger values, we fall back to double precision for the grid upload and the attention weights.
constexpr double LARGE_GRID = 4.0, LARGE_P = 16.0;

constexpr size_t PIECE = 64 * 1024;

// The CPU has to prepare the data before the GPU can copy it. By working in pieces, the GPU can already copy the first
// piece while the CPU prepares the second. The function returns the largest absolute value, from which we later decide
// whether single precision is enough.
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

// This is the same idea in the other direction. The events tell us when a piece has arrived, so that we can convert it
// while the next one is still on its way.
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

    // Upload the particles first, because the energies can be computed without the grid.
    double* P = P_buf.get<double>((size_t)N * D);
    double* M = M_buf.get<double>((size_t)D * D);
    int* cell = cell_buf.get<int>(N);
    int* cell_cpu = cell_pin.get<int>(N);
    double* energy = energy_buf.get<double>(N);
    for (int i = 0; i < N; ++i) cell_cpu[i] = (int)(coords[2 * i] * W + coords[2 * i + 1]);
    check(cudaMemcpyAsync(M, M_cpu, sizeof(double) * D * D, cudaMemcpyHostToDevice), "upload M");
    check(cudaMemcpyAsync(cell, cell_cpu, sizeof(int) * N, cudaMemcpyHostToDevice), "upload cells");
    const bool large_P = upload(P, P_pin.get<double>((size_t)N * D), P_cpu, (size_t)N * D, 0) > LARGE_P;

    // Start computing the energies, and upload the grid through a second queue in the meantime.
    attention(P, M, N, D, large_P, energy);
    const size_t cells = (size_t)H * W;
    double* grid = grid_buf.get<double>(cells);
    float* small_grid = small_buf.get<float>(cells);
    double* pinned = grid_pin.get<double>(cells);
    const bool large_grid = upload(small_grid, (float*)pinned, grid_cpu, cells, copy) > LARGE_GRID;
    if (large_grid) {
        // We only notice this after the upload, so the grid has to be sent again in double precision. The energies were
        // computed with float weights, and next to such large values their error could matter, so we repeat them too.
        check(cudaStreamSynchronize(copy), "finish upload");
        upload(grid, pinned, grid_cpu, cells, copy);
        if (!large_P) attention(P, M, N, D, true, energy);
    }
    check(cudaEventRecord(grid_ready, copy), "record event");
    check(cudaStreamWaitEvent(0, grid_ready, 0), "wait for grid");

    // The grid has arrived, so we can add the energies to it and run the time steps.
    const int blocks = (int)((cells + 255) / 256);
    if (!large_grid) k_convert<<<blocks, 256>>>(small_grid, grid, cells);
    scatter(grid, cell, energy, N);
    stencil(grid, H, W, steps, dt);

    k_convert<<<blocks, 256>>>(grid, small_grid, cells);
    check(cudaGetLastError(), "launch k_convert");
    download(out_grid, (float*)pinned, small_grid, cells);
    check(cudaMemcpy(out_energy, energy, sizeof(double) * N, cudaMemcpyDeviceToHost), "download energy");
}

// Python calls this function through ctypes. It returns 0 if everything went well.
extern "C" int lf_solve(const double* P, const double* M, const double* grid, const long long* coords, int N, int D, int H,
                        int W, int steps, double dt, double* out_grid, double* out_energy) {
    // By default, the C library returns large freed arrays to the operating system. Python allocates a new output array for
    // every call, and getting that memory back can cost around 1 ms for a large grid, so we ask the library to keep it.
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
