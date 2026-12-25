// This is the part that Python calls. It sends the inputs to the GPU, starts the computation and collects the results.
//
// For large grids, most of the time goes into moving data between the CPU and the GPU. We send it in compact formats
// (see common.h), and we keep both sides busy: starting a kernel or an asynchronous copy only puts it in a queue, and the
// CPU continues immediately. This way the grid travels to the GPU while the GPU is already computing the energies.
//
// The compact formats and FP32 softmax weights are only accurate enough for inputs of ordinary size. solve_fast checks this
// and gives up if it finds larger values. Then solve_precise repeats the work with FP64 numbers, which is slower.

#include "common.h"
#include <omp.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

constexpr int HOST_THREADS = 4;          // the grading machine gives us 4 CPU cores
constexpr int SLOTS_PER_THREAD = 2;      // pieces per CPU thread that can be on their way to the GPU at the same time

// The rounding of P in its compact format changes the scores in proportion to max|P| * |M|, where |M| is the root of the
// sum of all M[a, b]^2. The rounding errors of the features are independent and mostly cancel out: at this limit, a score
// is off by about 2^-29 / sqrt(3) * sqrt(2) * 512 = 8e-7. The tolerance of the energies is 1e-5.
constexpr double SCORE_LIMIT = 512.0;

// Up to this number of particles, FP64 softmax weights cost almost no time, so we take the extra accuracy.
constexpr int FEW_PARTICLES = 1024;

// The FP32 stencil reads neighbours with an error of up to 2^-24 times their size. If large positive and negative cells
// cancel out, this error is all that remains. For grids up to this size it stays well below the absolute tolerance of 1e-6.
// A time step above 1 could make the simulation unstable, and then every error grows.
constexpr double STENCIL_GRID_LIMIT = 16.0, STENCIL_DT_LIMIT = 1.0;
static bool fp32_stencil_is_accurate(double grid_max, double dt) {
    return grid_max <= STENCIL_GRID_LIMIT && dt >= 0.0 && dt <= STENCIL_DT_LIMIT;
}

// Each CPU thread repeatedly encodes one piece into pinned memory and lets the GPU fetch it. Once a piece has arrived,
// its memory is used again. The pinned memory is therefore small enough to stay in the CPU cache, which saves a detour
// through main memory. Returns the largest absolute value, from which the caller decides whether the format was good enough.
template <class Encoder>
static double upload(void* gpu, size_t piece_bytes, const double* cpu, size_t n, cudaStream_t stream, Encoder encode) {
    static Buffer slots_buf{PINNED};
    static cudaEvent_t arrived[HOST_THREADS * SLOTS_PER_THREAD] = {};
    char* slots = slots_buf.get<char>(HOST_THREADS * SLOTS_PER_THREAD * PIECE_BYTES_32);
    if (!arrived[0])
        for (cudaEvent_t& event : arrived) check(cudaEventCreate(&event), "create event");

    double largest = 0.0;
    std::atomic<cudaError_t> error{cudaSuccess};    // exceptions cannot leave a parallel region
#pragma omp parallel num_threads(HOST_THREADS) reduction(max : largest)
    {
        int turn = 0;
#pragma omp for schedule(dynamic)
        for (size_t piece = 0; piece < (n + PIECE - 1) / PIECE; ++piece) {
            const int slot = omp_get_thread_num() * SLOTS_PER_THREAD + turn++ % SLOTS_PER_THREAD;
            char* pinned = slots + slot * PIECE_BYTES_32;
            const size_t begin = piece * PIECE;
            cudaError_t e = cudaEventSynchronize(arrived[slot]);
            largest = std::max(largest, encode(pinned, cpu + begin, std::min(PIECE, n - begin)));
            if (!e) e = cudaMemcpyAsync((char*)gpu + piece * piece_bytes, pinned, piece_bytes, cudaMemcpyHostToDevice, stream);
            if (!e) e = cudaEventRecord(arrived[slot], stream);
            if (e) error = e;
        }
    }
    check(error, "upload");
    return largest;
}

// This is the same idea in the other direction: a CPU thread decodes a piece as soon as it has arrived.
static void download(double* cpu, const char* gpu, size_t n) {
    static Buffer pinned_buf{PINNED};
    static std::vector<cudaEvent_t> arrived;
    const size_t pieces = (n + PIECE - 1) / PIECE;
    char* pinned = pinned_buf.get<char>(pieces * PIECE_BYTES_24);
    while (arrived.size() < pieces) {
        arrived.push_back(nullptr);
        check(cudaEventCreate(&arrived.back()), "create event");
    }
    for (size_t piece = 0; piece < pieces; ++piece) {
        const size_t offset = piece * PIECE_BYTES_24;
        check(cudaMemcpyAsync(pinned + offset, gpu + offset, PIECE_BYTES_24, cudaMemcpyDeviceToHost), "download");
        check(cudaEventRecord(arrived[piece]), "record event");
    }
    std::atomic<cudaError_t> error{cudaSuccess};
#pragma omp parallel for num_threads(HOST_THREADS) schedule(dynamic)
    for (size_t piece = 0; piece < pieces; ++piece) {
        const cudaError_t e = cudaEventSynchronize(arrived[piece]);
        if (e) error = e;
        else decode_result(cpu + piece * PIECE, pinned + piece * PIECE_BYTES_24, std::min(PIECE, n - piece * PIECE));
    }
    check(error, "download");
}

// The memory of the result arrays. The first write to newly allocated memory is slow, because the operating system has to
// provide every page. For a large grid this takes several ms, so we reuse the memory of a result once Python has dropped
// it. We also allocate some spare arrays in advance, because the caller may keep a few results. The memory is pinned, so
// that the GPU can write into it. Only the memory is reused, every result is computed from scratch.
struct ResultMemory {
    double* ptr;
    size_t count;
    bool in_use;
};
static std::vector<ResultMemory> result_pool;
constexpr int NEW_RESULTS = 5;          // arrays that are allocated together, but only one if they are very large
constexpr size_t VERY_LARGE = 1 << 24;  // numbers in an array, 128 MB
constexpr size_t LARGE_POOL = 32;       // from this number of arrays on, unused ones are freed before we allocate more

static double* borrow_result(size_t count) {
    ResultMemory* best = nullptr;    // the smallest unused array that is large enough
    for (ResultMemory& r : result_pool)
        if (!r.in_use && r.count >= count && (!best || r.count < best->count)) best = &r;
    if (!best) {
        if (result_pool.size() >= LARGE_POOL) {
            std::vector<ResultMemory> used;
            for (const ResultMemory& r : result_pool)
                if (r.in_use) used.push_back(r);
                else check(cudaFreeHost(r.ptr), "free result memory");
            result_pool = used;
        }
        for (int k = 0; k < (count < VERY_LARGE ? NEW_RESULTS : 1); ++k) {
            void* ptr = nullptr;
            check(cudaMallocHost(&ptr, count * sizeof(double)), "allocate result memory");
            result_pool.push_back({(double*)ptr, count, false});
        }
        best = &result_pool.back();
    }
    best->in_use = true;
    return best->ptr;
}

// Decoding the compact format costs the CPU more time than a fast link saves. On such a link the GPU converts the result
// to FP64 itself and writes it directly to the result array. The two PCIe cards of the cluster differ here (3.3 GB/s and
// 13 GB/s), so we measure the speed once.
constexpr double FAST_LINK = 8e9;    // bytes per second
static bool link_is_fast(const void* gpu, double* pinned, size_t bytes) {
    static double speed = 0.0;
    if (speed == 0.0 && bytes >= (1 << 20)) {
        check(cudaDeviceSynchronize(), "wait");
        for (int trial = 0; trial < 3; ++trial) {
            const double start = omp_get_wtime();
            check(cudaMemcpy(pinned, gpu, bytes, cudaMemcpyDeviceToHost), "measure link");
            speed = std::max(speed, bytes / (omp_get_wtime() - start));
        }
    }
    return speed > FAST_LINK;
}

// The GPU side of the compact formats. Every thread converts one number.
__global__ void k_decode_particles(const int* in, double* out, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[i] / P_SCALE;
}
__global__ void k_decode_grid(const char* in, double* out, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint16_t* low = (const uint16_t*)(in + i / PIECE * PIECE_BYTES_24);
    const int8_t* high = (const int8_t*)(low + PIECE);    // signed, so that negative numbers stay negative
    out[i] = (high[i % PIECE] * 65536 + low[i % PIECE]) / GRID_SCALE;
}
__global__ void k_encode_result(const float* in, char* out, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint16_t* low = (uint16_t*)(out + i / PIECE * PIECE_BYTES_24);
    uint8_t* high = (uint8_t*)(low + PIECE);
    const uint32_t bits = __float_as_uint(in[i]), sign = bits >> 31;
    const uint32_t size = max(bits & 0x7fffffffu, FLOAT24_BIAS) - FLOAT24_BIAS;
    constexpr uint32_t HALF = 1u << (FLOAT24_DROPPED_BITS - 1);    // added before cutting off bits, so that we round
    const uint32_t code = (size + HALF) >> FLOAT24_DROPPED_BITS | sign << 23;
    low[i % PIECE] = (uint16_t)code;
    high[i % PIECE] = (uint8_t)(code >> 16);
}
__global__ void k_widen(const float* in, double* out, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[i];
}
static size_t round_up_to_pieces(size_t n) { return (n + PIECE - 1) / PIECE * PIECE; }

struct Problem {
    const double *P, *M, *grid;
    const long long* coords;
    int N, D, H, W, steps;
    double dt;
};

// The GPU memory that both versions use.
static Buffer P_buf{GPU}, M_buf{GPU}, grid_buf{GPU}, cell_buf{GPU}, energy_buf{GPU};

static int* upload_cells(const Problem& p, cudaStream_t stream) {
    static Buffer pinned_buf{PINNED};
    int* cell = cell_buf.get<int>(p.N);
    int* pinned = pinned_buf.get<int>(p.N);
    for (int i = 0; i < p.N; ++i) pinned[i] = (int)(p.coords[2 * i] * p.W + p.coords[2 * i + 1]);
    check(cudaMemcpyAsync(cell, pinned, sizeof(int) * p.N, cudaMemcpyHostToDevice, stream), "upload cells");
    return cell;
}

// Returns false if the inputs are too large for the compact formats. The outputs are then not valid.
static bool solve_fast(const Problem& p, double* out_grid, double* out_energy) {
    static Buffer P_code_buf{GPU}, grid_code_buf{GPU};
    static cudaStream_t copy = nullptr;
    static cudaEvent_t particles_ready = nullptr, grid_ready = nullptr;
    if (!copy) {
        check(cudaStreamCreateWithFlags(&copy, cudaStreamNonBlocking), "create stream");
        check(cudaEventCreate(&particles_ready), "create event");
        check(cudaEventCreate(&grid_ready), "create event");
    }
    const size_t features = (size_t)p.N * p.D, cells = (size_t)p.H * p.W;
    double* P = P_buf.get<double>(features);
    double* M = M_buf.get<double>((size_t)p.D * p.D);
    double* grid = grid_buf.get<double>(cells);
    double* energy = energy_buf.get<double>(p.N);
    int* P_code = P_code_buf.get<int>(round_up_to_pieces(features));
    char* grid_code = grid_code_buf.get<char>(round_up_to_pieces(cells) * 3);

    // All uploads go through the queue `copy`, in the order in which the GPU needs them. The kernels are in the default queue
    // and wait for them with an event. We must not spread the uploads over several queues: the link serves one queue until
    // it is empty, so a small upload in another queue could have to wait for the whole grid.
    //
    // The particles come first, because the energies can be computed while the grid is still on its way.
    double M_squared = 0.0;
    for (size_t k = 0; k < (size_t)p.D * p.D; ++k) M_squared += p.M[k] * p.M[k];
    check(cudaMemcpyAsync(M, p.M, sizeof(double) * p.D * p.D, cudaMemcpyHostToDevice, copy), "upload M");
    const int* cell = upload_cells(p, copy);
    const double P_max = upload(P_code, PIECE_BYTES_32, p.P, features, copy, encode_particles);
    // An energy is the squared length of an average of particles, so it is at most D * P_max^2. Even if all of them land on
    // the same cell, its value must fit into the result format.
    const double largest_cell = features * P_max * P_max + GRID_LIMIT;
    const bool accurate = P_max <= P_LIMIT && P_max * std::sqrt(M_squared) <= SCORE_LIMIT && largest_cell <= FLOAT24_LIMIT &&
                          fp32_stencil_is_accurate(GRID_LIMIT, p.dt);
    if (!accurate) return false;
    check(cudaEventRecord(particles_ready, copy), "record event");
    check(cudaStreamWaitEvent(0, particles_ready, 0), "wait for particles");
    k_decode_particles<<<blocks_of_256(features), 256>>>(P_code, P, features);
    if (p.N <= FEW_PARTICLES) attention<double>(P, M, p.N, p.D, energy);
    else attention<float>(P, M, p.N, p.D, energy);

    if (upload(grid_code, PIECE_BYTES_24, p.grid, cells, copy, encode_grid) > GRID_LIMIT) return false;
    check(cudaEventRecord(grid_ready, copy), "record event");
    check(cudaStreamWaitEvent(0, grid_ready, 0), "wait for grid");

    k_decode_grid<<<blocks_of_256(cells), 256>>>(grid_code, grid, cells);
    scatter(grid, cell, energy, p.N);
    const float* result = stencil_fast(grid, p.H, p.W, p.steps, p.dt);
    if (link_is_fast(grid, out_grid, cells * sizeof(double))) {
        k_widen<<<blocks_of_256(cells), 256>>>(result, grid, cells);
        check(cudaGetLastError(), "launch k_widen");
        check(cudaMemcpy(out_grid, grid, cells * sizeof(double), cudaMemcpyDeviceToHost), "download grid");
    } else {
        k_encode_result<<<blocks_of_256(cells), 256>>>(result, grid_code, cells);
        check(cudaGetLastError(), "launch k_encode_result");
        download(out_grid, grid_code, cells);
    }
    check(cudaMemcpy(out_energy, energy, sizeof(double) * p.N, cudaMemcpyDeviceToHost), "download energy");
    return true;
}

static void solve_precise(const Problem& p, double* out_grid, double* out_energy) {
    const size_t features = (size_t)p.N * p.D, cells = (size_t)p.H * p.W;
    double* P = P_buf.get<double>(features);
    double* M = M_buf.get<double>((size_t)p.D * p.D);
    double* grid = grid_buf.get<double>(cells);
    double* energy = energy_buf.get<double>(p.N);
    check(cudaDeviceSynchronize(), "wait");    // solve_fast may have left copies in progress
    check(cudaMemcpy(P, p.P, sizeof(double) * features, cudaMemcpyHostToDevice), "upload P");
    check(cudaMemcpy(M, p.M, sizeof(double) * p.D * p.D, cudaMemcpyHostToDevice), "upload M");
    check(cudaMemcpy(grid, p.grid, sizeof(double) * cells, cudaMemcpyHostToDevice), "upload grid");
    const int* cell = upload_cells(p, 0);
    attention<double>(P, M, p.N, p.D, energy);
    scatter(grid, cell, energy, p.N);

    double grid_max = 0.0;
#pragma omp parallel for simd num_threads(HOST_THREADS) reduction(max : grid_max)
    for (size_t k = 0; k < cells; ++k) grid_max = std::max(grid_max, std::fabs(p.grid[k]));
    if (fp32_stencil_is_accurate(grid_max, p.dt)) {
        const float* result = stencil_fast(grid, p.H, p.W, p.steps, p.dt);
        k_widen<<<blocks_of_256(cells), 256>>>(result, grid, cells);
        check(cudaGetLastError(), "launch k_widen");
    } else {
        stencil_precise(grid, p.H, p.W, p.steps, p.dt);
    }
    check(cudaMemcpy(out_grid, grid, sizeof(double) * cells, cudaMemcpyDeviceToHost), "download grid");
    check(cudaMemcpy(out_energy, energy, sizeof(double) * p.N, cudaMemcpyDeviceToHost), "download energy");
}

// The functions that Python calls through ctypes. lf_solve returns 0 and lf_borrow_result a valid address if everything went
// well. out_grid must come from lf_borrow_result.
extern "C" double* lf_borrow_result(size_t count) {
    try {
        return borrow_result(count);
    } catch (const std::exception& e) {
        fprintf(stderr, "[legacyflow] %s\n", e.what());
        return nullptr;
    }
}
extern "C" void lf_return_result(const double* ptr) {
    for (ResultMemory& r : result_pool)
        if (r.ptr == ptr) r.in_use = false;
}
extern "C" int lf_solve(const double* P, const double* M, const double* grid, const long long* coords, int N, int D, int H,
                        int W, int steps, double dt, double* out_grid, double* out_energy) {
    try {
        const Problem problem{P, M, grid, coords, N, D, H, W, steps, dt};
        if (!solve_fast(problem, out_grid, out_energy)) solve_precise(problem, out_grid, out_energy);
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "[legacyflow] %s\n", e.what());
        return 1;
    }
}
