// This is the part that Python calls. It sends the inputs to the GPU, starts the computation and collects the results.
//
// For large grids, most of the time goes into moving data between the CPU and the GPU. We send it in compact formats
// (see transfer.h), and we keep both sides busy: starting a kernel or an asynchronous copy only puts it in a queue, and the
// CPU continues immediately. This way the grid travels to the GPU while the GPU is already computing the energies.
//
// The compact formats and the Tensor Cores are only accurate enough for inputs of ordinary size. solve_fast checks this and
// gives up if it finds larger values. Then solve_precise repeats the work with FP64 numbers, which is slower.

#include "stream.cuh"
#include "transfer.h"
#include <cuda_fp16.h>
#include <omp.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

// ---------------------------------------------------------------------------------------------------------------------
// The energies of many particles, with scores from the Tensor Cores. The plan is the same as in stream.cuh:
//
//   Q = P M log2(e) / sqrt(D),   scores = Q P^T,   weights = 2^(score - level),   U = weights P,   energy[i] = |U[i] / l[i]|^2
//
// where l is the sum of the weights, and level can be any number that is close to the largest score of the query.
//
// Tensor Cores are units of the V100 that only multiply small matrices. They read FP16 numbers and add up the products in
// FP32, about 8 times faster than the FP32 units and 16 times faster than the FP64 units. But an FP16 number has only 11
// significant bits, which is far too few for the scores. We therefore need two corrections:
//
// 1. Correction products. Every number is split into two FP16 numbers: x = high + low, where high is x rounded to FP16 and
//    low is the part that the rounding lost. The scores then become
//
//      Q P^T  =  Q_high P_low^T + Q_low P_high^T  +  Q_high P_high^T      (Q_low P_low^T is about 2^-24 Q P^T, so we drop it)
//                '-------- corrections --------'     '---- main ----'
//
//    which is about as accurate as FP32. We get this sum from a single product: every row of Q is stored three times as
//    (high, low, high), and every row of P as (low, high, high).
//
// 2. Dominant keys. A score is now off by about 3e-6, which is still too much for the few keys that have most of the weight.
//    So the fast product leaves these keys out (their weight is 0), and k_tensor_energy adds them at the end in FP64.
//    The errors of the many other keys are independent and mostly cancel out.
//
// The product for U uses the normal FP32 units. The Tensor Cores would save another 0.5 ms, but we measured that their sums
// are slightly too small on average. This does not matter for a score, but U is a sum over thousands of keys, often with
// equal signs, and there the errors add up: for particles with 2 features, the result was off by 2 times the tolerance.

constexpr int TENSOR_SCORES_PER_THREAD = 32;
constexpr int TENSOR_CHUNK = WARP * TENSOR_SCORES_PER_THREAD;
constexpr int FEATURES_PER_THREAD = 8;
constexpr int MAX_FEATURES = WARP * FEATURES_PER_THREAD;    // attention_tensor cannot handle more features per particle

// A key is dominant if its score lies in the top 30% of the range between the average score and the best one. This adapts to
// any size of P and M, and only a few keys qualify: for 10240 random particles about 100 per query. More keys are slower but more
// accurate.
constexpr float DOMINANT = 0.3f;
constexpr int MAX_DOMINANT = 512;     // per query and lane. The longest list was 130 for N = 10240 and 240 for N = 40000
// An error e in a score changes the weight of its key by the factor 2^e. For the keys that are not dominant, we therefore limit
// e times the largest weight that such a key can have, compared with the best key. Random particles stay below 3e-6. It gets
// larger if the scores are small differences of large numbers, because the errors grow with the large ones.
constexpr double MAX_WEIGHT_ERROR = 1e-5;

struct Dominant {
    int key;
    float score;    // the result of the Tensor Cores
};
// What a lane remembers about a query.
struct Totals {
    double l;       // sum of the weights
    float level;    // largest score in the first chunk of the lane
    float best;     // largest score so far
    float limit;    // all keys with a larger score are in the list of dominant keys
    int listed;     // number of dominant keys
};

// Splits every row of in[N][D] into its high and low parts. In out[N][3][D] the low part comes first for the keys and second
// for the queries, so that the corrections are added up before the main product. This order matters: the corrections are
// small, so the running sum is still small and little is rounded away. With the main product first, the error of the scores
// was 2.7 times as large. Every thread splits one number.
__global__ void k_split(const double* in, __half* out, int D, size_t n, bool is_key) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const __half high = __float2half_rn((float)in[i]);
    const __half low = __float2half_rn((float)(in[i] - __half2float(high)));
    __half* row = out + i / D * 3 * D + i % D;
    row[0] = is_key ? low : high;
    row[D] = is_key ? high : low;
    row[2 * D] = high;
}

// Turns the scores of one chunk into weights 2^(score - level), and makes a list of the dominant keys.
//
//   Input          scores[N][keys] with keys <= TENSOR_CHUNK
//   Output         the weights, in place of the scores. The weight of a dominant key is 0
//                  totals[N] and dominant[N][MAX_DOMINANT], updated in place
//   Launch         N blocks of one warp. Block i handles query i, and thread t the keys t, t + 32, t + 64, ...
//   Shared memory  None. The threads agree on their places in the list with a ballot: every thread sees which of the 32
//                  have found a dominant key, and counts those before itself.
//   Precision      FP32, and FP64 for the sum. If a later chunk has scores far above the level, a weight can become infinite.
//                  Then the energy is NaN, see k_tensor_energy.
__global__ void k_tensor_weights(float* scores, int keys, int first_key, bool first_chunk, Totals* totals, Dominant* dominant) {
    const int query = blockIdx.x, me = threadIdx.x;
    float* row = scores + (size_t)query * keys;
    const Totals old = totals[query];
    float s[TENSOR_SCORES_PER_THREAD], best = first_chunk ? -INFINITY : old.best, sum = 0.0f;
#pragma unroll
    for (int b = 0; b < TENSOR_SCORES_PER_THREAD; ++b) {
        const int key = b * WARP + me;
        s[b] = key < keys ? row[key] : -INFINITY;
        best = fmaxf(best, s[b]);
        if (key < keys) sum += s[b];
    }
    best = warp_max(best);
    const float average = warp_sum(sum) / keys;
    const float limit = fmaxf(best - DOMINANT * (best - average), first_chunk ? -INFINITY : old.limit);
    const float level = first_chunk ? best : old.level;
    int listed = first_chunk ? 0 : old.listed;
    double l = 0.0;
#pragma unroll
    for (int b = 0; b < TENSOR_SCORES_PER_THREAD; ++b) {
        const int key = b * WARP + me;
        const bool is_dominant = s[b] > limit;    // never true if all scores are equal
        const float w = is_dominant ? 0.0f : exp2f(s[b] - level);
        if (key < keys) row[key] = w;
        l += w;
        const unsigned finders = __ballot_sync(~0u, is_dominant);
        const int place = listed + __popc(finders & ((1u << me) - 1));
        if (is_dominant && place < MAX_DOMINANT) dominant[(size_t)query * MAX_DOMINANT + place] = {first_key + key, s[b]};
        listed += __popc(finders);
    }
    l = warp_sum(l);
    __syncwarp();    // all threads must have read the old totals
    if (me == 0) totals[query] = {first_chunk ? l : old.l + l, level, best, limit, listed};
}

// Adds up the lanes and the dominant keys, and computes energy[i] = |U[i] / l[i]|^2.
//
//   Input          Q[N][D], P_code[N][D], and from each lane U[N][D], totals[N] and dominant[N][MAX_DOMINANT]. P_code is P in
//                  the format of the upload. It has the same values in half the space, so more of it fits into the L2 cache
//   Output         energy[N]. It is NaN if a list was too short, if a weight was infinite, or if the scores of the Tensor
//                  Cores were not accurate enough, which we can tell from those of the dominant keys. Then solve_fast gives up.
//   Launch         N blocks of one warp. Block i handles query i, and thread t the features t, t + 32, ...
//   Registers      Every thread keeps its features of U and of the current key, up to 8 each. So a key is read only once,
//                  although we need it for the score and then for U.
//   Shared memory  None
//   Precision      FP64
__global__ void k_tensor_energy(const double* Q, const int* P_code, int N, int D, int lanes, const float* U, const Totals* totals,
                                const Dominant* dominant, double* energy) {
    const int i = blockIdx.x, me = threadIdx.x;
    float best = -INFINITY, limit = -INFINITY;
    for (int lane = 0; lane < lanes; ++lane) {
        best = fmaxf(best, totals[(size_t)lane * N + i].best);
        limit = fmaxf(limit, totals[(size_t)lane * N + i].limit);
    }

    double q[FEATURES_PER_THREAD], u[FEATURES_PER_THREAD], l = 0.0;
#pragma unroll
    for (int b = 0; b < FEATURES_PER_THREAD; ++b) {
        const int d = b * WARP + me;
        q[b] = d < D ? Q[(size_t)i * D + d] : 0.0;
        u[b] = 0.0;
    }
    double worst_error = 0.0;
    bool failed = false;
    for (int lane = 0; lane < lanes; ++lane) {
        const size_t row = (size_t)lane * N + i;
        const Totals total = totals[row];
        const double factor = exp2((double)total.level - best);
        l += total.l * factor;
#pragma unroll
        for (int b = 0; b < FEATURES_PER_THREAD; ++b)
            if (b * WARP + me < D) u[b] += U[row * D + b * WARP + me] * factor;

        failed |= total.listed > MAX_DOMINANT;
        for (int k = 0; k < min(total.listed, MAX_DOMINANT); ++k) {
            const Dominant x = dominant[row * MAX_DOMINANT + k];
            double p[FEATURES_PER_THREAD], score = 0.0;
#pragma unroll
            for (int b = 0; b < FEATURES_PER_THREAD; ++b) {
                const int d = b * WARP + me;
                p[b] = d < D ? P_code[(size_t)x.key * D + d] / P_SCALE : 0.0;
            }
#pragma unroll
            for (int b = 0; b < FEATURES_PER_THREAD; ++b) score += q[b] * p[b];
            score = warp_sum(score);
            worst_error = fmax(worst_error, fabs(score - x.score));
            const double w = exp2(score - best);
            l += w;
#pragma unroll
            for (int b = 0; b < FEATURES_PER_THREAD; ++b) u[b] += w * p[b];
        }
    }
    failed |= worst_error * exp2f(limit - best) > MAX_WEIGHT_ERROR;

    double sum = 0.0;
#pragma unroll
    for (int b = 0; b < FEATURES_PER_THREAD; ++b) sum += u[b] * u[b];
    sum = warp_sum(sum);
    if (me == 0) energy[i] = failed ? NAN : sum / (l * l);
}

void attention_tensor(const double* P, const int* P_code, const double* M, int N, int D, double* energy) {
    static Buffer P_float_buf{GPU}, P_split_buf{GPU}, Q_split_buf{GPU}, U_buf{GPU}, totals_buf{GPU}, dominant_buf{GPU};
    const size_t features = (size_t)N * D;
    const double* Q = multiply_by_M(P, M, N, D);
    float* P_float = P_float_buf.get<float>(features);
    __half *P_split = P_split_buf.get<__half>(3 * features), *Q_split = Q_split_buf.get<__half>(3 * features);
    k_convert<<<blocks_of_256(features), 256>>>(P, P_float, features);
    k_split<<<blocks_of_256(features), 256>>>(P, P_split, D, features, true);
    k_split<<<blocks_of_256(features), 256>>>(Q, Q_split, D, features, false);

    // These have one part for each lane.
    float* U = U_buf.get<float>(LANES * features);
    Totals* totals = totals_buf.get<Totals>((size_t)LANES * N);
    Dominant* dominant = dominant_buf.get<Dominant>((size_t)LANES * N * MAX_DOMINANT);
    const int chunks = (N + TENSOR_CHUNK - 1) / TENSOR_CHUNK;
    // The chunks have nearly the same size. A last chunk with only a few keys would not have a useful average score, which
    // k_tensor_weights needs to find the dominant keys. cuBLAS is faster if the sizes are multiples of 32.
    auto chunk_begin = [&](int chunk) { return std::min(N, (int)(((long long)N * chunk / chunks + 31) / 32 * 32)); };
    const float zero = 0.0f, one = 1.0f;
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int k = chunk % LANES, first_key = chunk_begin(chunk), keys = chunk_begin(chunk + 1) - first_key;
        const bool first = chunk < LANES;
        Lane& lane = open_lane(k);
        float* scores = lane.scores_buf.get<float>((size_t)N * TENSOR_CHUNK);
        // With FP16 inputs and an FP32 result, cuBLAS uses the Tensor Cores.
        check_blas(cublasGemmEx(lane.blas, CUBLAS_OP_T, CUBLAS_OP_N, keys, N, 3 * D, &one, P_split + 3 * D * (size_t)first_key,
                                CUDA_R_16F, 3 * D, Q_split, CUDA_R_16F, 3 * D, &zero, scores, CUDA_R_32F, keys,
                                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        k_tensor_weights<<<N, WARP, 0, lane.stream>>>(scores, keys, first_key, first, totals + (size_t)k * N,
                                                      dominant + (size_t)k * N * MAX_DOMINANT);
        // U = weights P in the first chunk of the lane, and U += weights P afterwards.
        check_blas(cublasSgemm(lane.blas, CUBLAS_OP_N, CUBLAS_OP_N, D, N, keys, &one, P_float + (size_t)first_key * D, D, scores,
                               keys, first ? &zero : &one, U + k * features, D));
    }
    k_tensor_energy<<<N, WARP>>>(Q, P_code, N, D, std::min(LANES, chunks), U, totals, dominant, energy);
    check(cudaGetLastError(), "launch attention kernels");
}

// ---------------------------------------------------------------------------------------------------------------------
// The stencil: adds the energies to the grid and then runs the time steps.
//
// In every step a cell is updated from its own value and its four neighbours:
//
//   next = c + dt * (0.2 * (up + down + left + right - 4c) - 0.1 tanh(c) + 0.05 sin(c))
//
// The obvious approach reads the whole grid from the GPU's main memory in every step. To avoid that, each block copies
// one tile of the grid into its fast shared memory and computes several steps there before writing anything back.
//
// This has a price. The cells at the border of a tile have neighbours outside the tile, whose new values we do not know.
// After the first step the outermost ring of cells is therefore wrong, after the second step the outermost two rings,
// and so on. After k steps we keep only the cells that are at least k away from the border. We let the tiles overlap so
// that these inner parts cover the whole grid.

constexpr int ROWS = 96, COLS = 128;    // the old and the new tile together exactly fill the shared memory
constexpr int MY_ROWS = 12;             // each thread updates 12 cells that lie below each other
constexpr int THREADS = COLS * ROWS / MY_ROWS;
constexpr int SHARED_BYTES = 2 * ROWS * COLS * sizeof(float);
constexpr int MAX_STEPS = 16;           // steps per pass, must stay below ROWS / 2

// Adds energy[i] to the cell with the index cell[i] = row * W + column, with one thread per particle. Several particles
// can share a cell. With a normal += two threads could overwrite each other's result, so we use atomicAdd, which makes
// them take turns.
__global__ void k_scatter(double* grid, const int* cell, const double* energy, int N) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) atomicAdd(&grid[cell[i]], energy[i]);
}

void scatter(double* grid, const int* cell, const double* energy, int N) {
    k_scatter<<<blocks_of_256(N), 256>>>(grid, cell, energy, N);
    check(cudaGetLastError(), "launch k_scatter");
}

// The part of the change that comes from the cell itself: dt * (-0.1 tanh(c) + 0.05 sin(c)).
//
// This runs for every cell in every step, and tanh and sin are expensive. For values between -2 and 2 we use
// c * polynomial(c^2) instead. Most cells become smaller than 1 after a few steps, and there 6 terms are enough instead of
// 10. Both polynomials are off by at most 1e-7. An error e in them changes a cell by about e * dt * steps relative to its
// value, which stays far below the tolerance of 1e-5. The coefficients come from NumPy:
//   f = lambda u: (0.05 * np.sin(np.sqrt(u)) - 0.1 * np.tanh(np.sqrt(u))) / np.sqrt(u)          # u = c^2
//   np.polynomial.Chebyshev.interpolate(f, terms - 1, domain=[0, limit**2]).convert(kind=np.polynomial.Polynomial)
constexpr float SMALL = 1.0f, LARGE = 2.0f;    // the limits of |c|
constexpr int SMALL_TERMS = 6, LARGE_TERMS = 10;
constexpr double SMALL_REACTION[SMALL_TERMS] = {
    -4.999993948e-02, 2.499561804e-02, -1.286405398e-02, 5.148678219e-03, -1.671947758e-03,
    3.058216750e-04};
constexpr double LARGE_REACTION[LARGE_TERMS] = {
    -4.999991183e-02, 2.499555562e-02, -1.287849410e-02, 5.255045743e-03, -1.944239699e-03,
    6.114896360e-04, -1.475306122e-04, 2.452271197e-05, -2.443981179e-06, 1.087789865e-07};

// The factors of the update, already multiplied by dt.
struct Factors {
    float dt, spread, small[SMALL_TERMS], large[LARGE_TERMS];
};

template <int TERMS>
__device__ float react(float c, const float (&factor)[TERMS], float dt) {
    if (TERMS == LARGE_TERMS && fabsf(c) > LARGE) {
        // __sinf and __expf are single hardware instructions with an error of about 4e-7. That is harmless here: the terms are
        // multiplied by at most 0.1 dt, and for |c| > 2 the tolerance is above 2e-5. The formula is tanh |c| written with exp.
        const float tanh_size = 1.0f - 2.0f / (__expf(2.0f * fabsf(c)) + 1.0f);
        return dt * (0.05f * __sinf(c) - 0.1f * copysignf(tanh_size, c));
    }
    const float u = c * c;
    float sum = factor[TERMS - 1];
#pragma unroll
    for (int k = TERMS - 2; k >= 0; --k) sum = sum * u + factor[k];
    return c * sum;
}

__device__ int wrap(int x, int n) { return (x % n + n) % n; }

// One step for the MY_ROWS cells of a thread. now and next are the old and the new tile in shared memory, and `mine` is the
// position of the first cell. value holds the same cells in registers, so only the neighbours that belong to other threads
// come from shared memory. Returns the largest absolute value.
//
// The cells are FP32. Adding a small change to a much larger cell rounds away the last digits of the change, and over
// hundreds of steps these errors could add up. We therefore compute what was lost in each addition, keep it in a register
// and add it to the next change (compensated summation).
struct Neighbours {
    int above_first, below_last, left, right;    // the first two are positions, the others are distances
};
template <int TERMS>
__device__ float advance(const float* now, float* next, int mine, Neighbours at, const float (&factor)[TERMS],
                         const Factors& factors, float (&value)[MY_ROWS], float (&lost)[MY_ROWS]) {
    float up = now[at.above_first], center = value[0], largest = 0.0f;
#pragma unroll
    for (int i = 0; i < MY_ROWS; ++i) {
        const int cell = mine + i * COLS;
        const float down = i < MY_ROWS - 1 ? value[i + 1] : now[at.below_last];
        const float sum = (up + down) + (now[cell + at.left] + now[cell + at.right]);
        const float change = react(center, factor, factors.dt) + (factors.spread * (sum - 4.0f * center) + lost[i]);
        const float updated = center + change;
        lost[i] = change - (updated - center);
        next[cell] = value[i] = updated;
        largest = fmaxf(largest, fabsf(updated));
        up = center;
        center = down;
    }
    return largest;
}

// Advances the grid by `steps` steps, as explained at the top.
//
//   Input          grid[H][W], FP64 in the first pass (straight after the energies were added) and FP32 afterwards
//   Output         result[H][W]
//   Launch         One block per tile, with 1024 threads. Block (x, y) computes the inner cells that start at row
//                  y * (ROWS - 2 * steps) and column x * (COLS - 2 * steps). A thread handles 12 cells of one column.
//   Shared memory  float now[ROWS][COLS], next[ROWS][COLS]. They swap roles after every step.
//   Registers      Every thread keeps its 12 cells and their rounding errors, which saves about half of the reads from
//                  shared memory. With 1024 threads per block, only 64 registers are left for each thread.
//                  __launch_bounds__ tells this to the compiler.
//   Synchronizing  __syncthreads after every step, because the next one reads cells of the neighbouring threads. Blocks
//                  never wait for each other, since each one recomputes the border cells that it needs.
//   Boundary       The grid is periodic: a tile that sticks out on one side continues on the other. This also works if
//                  the grid is smaller than a tile. Then some cells are computed several times, but written only once.
//   Precision      FP32 with compensated summation, see advance(). The caller checks that the inputs are small enough.
template <class In>
__global__ __launch_bounds__(THREADS) void k_stencil(const In* grid, float* result, int H, int W, int steps, Factors factors) {
    extern __shared__ float shared_mem[];
    float* now = shared_mem;
    float* next = shared_mem + ROWS * COLS;
    const int col = threadIdx.x % COLS, first_row = threadIdx.x / COLS * MY_ROWS;
    const int mine = first_row * COLS + col;    // the first of my cells
    const int tile_row = (int)blockIdx.y * (ROWS - 2 * steps) - steps, tile_col = (int)blockIdx.x * (COLS - 2 * steps) - steps;

    // Copy my cells of the tile.
    float value[MY_ROWS], lost[MY_ROWS], largest = 0.0f;
    const int grid_col = wrap(tile_col + col, W);
    int grid_row = wrap(tile_row + first_row, H);
#pragma unroll
    for (int i = 0; i < MY_ROWS; ++i) {
        const In x = grid[(size_t)grid_row * W + grid_col];
        value[i] = (float)x;
        lost[i] = (float)(x - value[i]);
        now[mine + i * COLS] = value[i];
        largest = fmaxf(largest, fabsf(value[i]));
        if (++grid_row == H) grid_row = 0;
    }
    __syncthreads();

    // At the border of the tile we simply use the cell itself in place of its missing neighbour. The result is wrong, but
    // these are exactly the cells that we throw away at the end.
    Neighbours at;
    at.above_first = first_row > 0 ? mine - COLS : mine;
    at.below_last = first_row + MY_ROWS < ROWS ? mine + MY_ROWS * COLS : mine + (MY_ROWS - 1) * COLS;
    at.left = col > 0 ? -1 : 0;
    at.right = col < COLS - 1 ? 1 : 0;
    for (int step = 0; step < steps; ++step) {
        // The 32 threads of a warp execute the same instructions, so they only use the short polynomial if it is good enough
        // for the cells of all of them.
        if (__all_sync(~0u, largest <= SMALL)) largest = advance(now, next, mine, at, factors.small, factors, value, lost);
        else largest = advance(now, next, mine, at, factors.large, factors, value, lost);
        __syncthreads();
        float* swap = now;
        now = next;
        next = swap;
    }

    // Only the inner cells are correct, so only those go back to the grid.
    if (col < steps || col >= COLS - steps || tile_col + col >= W) return;
#pragma unroll
    for (int i = 0; i < MY_ROWS; ++i) {
        const int r = first_row + i;
        if (r >= steps && r < ROWS - steps && tile_row + r < H) result[(size_t)(tile_row + r) * W + tile_col + col] = value[i];
    }
}

static dim3 tiles(int H, int W, int steps) {
    const int inner_rows = ROWS - 2 * steps, inner_cols = COLS - 2 * steps;
    return dim3((W + inner_cols - 1) / inner_cols, (H + inner_rows - 1) / inner_rows);
}

// With more steps per pass we load the grid less often, but more cells are computed in vain. The best choice also depends
// on how well the tiles fill the GPU, because each of its processors (SMs) holds one tile at a time. We estimate the time
// for every choice, in units of one step of one tile, and take the best.
static int choose_steps_per_pass(int H, int W, int steps) {
    constexpr int PROCESSORS = 80;
    constexpr double LOAD_AND_STORE = 4.0;    // measured: loading and storing a tile takes as long as 4 steps
    int best = 1;
    double best_time = INFINITY;
    for (int k = 1; k <= std::min(MAX_STEPS, steps); ++k) {
        const dim3 t = tiles(H, W, k);
        const int passes = (steps + k - 1) / k, rounds = (t.x * t.y + PROCESSORS - 1) / PROCESSORS;
        const double time = rounds * (steps + passes * LOAD_AND_STORE);
        if (time < best_time) best = k, best_time = time;
    }
    return best;
}

// Returns the final grid. It is the caller's `grid` rounded to FP32 if there are no steps.
const float* stencil_fast(const double* grid, int H, int W, int steps, double dt) {
    static Buffer first_buf{GPU}, second_buf{GPU};
    float* now = first_buf.get<float>((size_t)H * W);
    float* next = second_buf.get<float>((size_t)H * W);
    check(cudaFuncSetAttribute(k_stencil<double>, cudaFuncAttributeMaxDynamicSharedMemorySize, SHARED_BYTES), "shared memory");
    check(cudaFuncSetAttribute(k_stencil<float>, cudaFuncAttributeMaxDynamicSharedMemorySize, SHARED_BYTES), "shared memory");
    Factors factors;
    factors.dt = (float)dt;
    factors.spread = (float)(0.2 * dt);
    for (int k = 0; k < SMALL_TERMS; ++k) factors.small[k] = (float)(dt * SMALL_REACTION[k]);
    for (int k = 0; k < LARGE_TERMS; ++k) factors.large[k] = (float)(dt * LARGE_REACTION[k]);

    const int per_pass = choose_steps_per_pass(H, W, steps);
    int todo = std::min(per_pass, steps);    // with zero steps, this first pass only copies the grid
    k_stencil<double><<<tiles(H, W, todo), THREADS, SHARED_BYTES>>>(grid, now, H, W, todo, factors);
    for (int done = todo; done < steps; done += todo) {
        todo = std::min(per_pass, steps - done);
        k_stencil<float><<<tiles(H, W, todo), THREADS, SHARED_BYTES>>>(now, next, H, W, todo, factors);
        std::swap(now, next);
    }
    check(cudaGetLastError(), "launch k_stencil");
    return now;
}

// The plain FP64 version for unusually large inputs: one step per launch, one thread per cell.
__global__ void k_stencil_precise(const double* grid, double* result, int H, int W, double dt) {
    const size_t cell = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= (size_t)H * W) return;
    const int r = (int)(cell / W), c = (int)(cell % W);
    const double center = grid[cell];
    const double up = grid[(size_t)wrap(r - 1, H) * W + c], down = grid[(size_t)wrap(r + 1, H) * W + c];
    const double left = grid[(size_t)r * W + wrap(c - 1, W)], right = grid[(size_t)r * W + wrap(c + 1, W)];
    const double lap = up + down + left + right - 4.0 * center;
    result[cell] = center + dt * (0.2 * lap - 0.1 * tanh(center) + 0.05 * sin(center));
}

void stencil_precise(double* grid, int H, int W, int steps, double dt) {
    static Buffer other_buf{GPU};
    const size_t cells = (size_t)H * W;
    double *now = grid, *next = other_buf.get<double>(cells);
    for (int step = 0; step < steps; ++step) {
        k_stencil_precise<<<blocks_of_256(cells), 256>>>(now, next, H, W, dt);
        std::swap(now, next);
    }
    check(cudaGetLastError(), "launch k_stencil_precise");
    if (now != grid) check(cudaMemcpyAsync(grid, now, cells * sizeof(double), cudaMemcpyDeviceToDevice), "copy grid");
}

// ---------------------------------------------------------------------------------------------------------------------
// Transfers, choice of precision, and the order of the work.

constexpr int HOST_THREADS = 4;          // the grading machine gives us 4 CPU cores
constexpr int SLOTS_PER_THREAD = 2;      // pieces per CPU thread that can be on their way to the GPU at the same time

// The rounding of P in its compact format changes the scores in proportion to max|P| * |M|, where |M| is the root of the
// sum of all M[a, b]^2. The rounding errors of the features are independent and mostly cancel out: at this limit, a score
// is off by about 2^-29 / sqrt(3) * sqrt(2) * 512 = 8e-7. The tolerance of the energies is 1e-5.
constexpr double SCORE_LIMIT = 512.0;

// Up to this number of particles, the FP64 version costs almost no time, so we take the extra accuracy.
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

// Returns false if the inputs are too large for the compact formats, or if attention_tensor was not accurate enough. The
// outputs are then not valid.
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
    if (p.N <= FEW_PARTICLES || p.D > MAX_FEATURES) attention(P, M, p.N, p.D, energy);
    else attention_tensor(P, P_code, M, p.N, p.D, energy);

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
    return std::none_of(out_energy, out_energy + p.N, [](double e) { return std::isnan(e); });    // see k_tensor_energy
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
    attention(P, M, p.N, p.D, energy);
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
