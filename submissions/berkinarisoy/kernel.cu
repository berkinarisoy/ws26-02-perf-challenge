// This is the part that Python calls. It sends the inputs to the GPU, starts the computation and collects the results.
//
// For large grids, most of the time goes into moving data between the CPU and the GPU. We send it in compact formats
// (see transfer.h), and we keep both sides busy: starting a kernel or an asynchronous copy only puts it in a queue, and the
// CPU continues immediately. This way the grid travels to the GPU while the GPU is already computing the energies.
//
// The compact formats and the Tensor Cores are only accurate enough for inputs of ordinary size. solve_fast checks this and
// gives up if it finds a problem. Then solve_precise repeats the work with FP64 numbers, which is slower.

#include "stream.cuh"
#include "transfer.h"
#include <cuda_fp16.h>
#include <mma.h>
#include <omp.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <functional>
#include <utility>
#include <vector>

// ---------------------------------------------------------------------------------------------------------------------
// The energies of many particles, on the Tensor Cores. The plan is the same as in stream.cuh:
//
//   Q = P M log2(e) / sqrt(D),   scores = Q P^T,   weights = 2^(score - limit),   U = weights P,   energy[i] = |U[i] / l[i]|^2
//
// where l is the sum of the weights, and limit can be any number that is close to the largest score of the query.
//
// Tensor Cores are units of the V100 that only multiply small matrices. They read FP16 numbers and add up the products in
// FP32, about 8 times faster than the FP32 units and 16 times faster than the FP64 units. But an FP16 number has only 11
// significant bits, which is far too few for us. Four things correct this:
//
// 1. Correction products. Every number is split into two FP16 numbers: x = high + low, where high is x rounded to FP16 and
//    low is the part that the rounding lost. Both products of the attention then become three products:
//
//      A B  =  A_high B_high  +  A_high B_low + A_low B_high         (A_low B_low is about 2^-24 A B, so we drop it)
//              '--- main ---'    '------- corrections ------'
//
// 2. Exact main products. Tensor Cores do not round their sums, they cut off the digits that do not fit. All errors then
//    point in the same direction and add up over thousands of keys. We avoid this by choosing the high parts as multiples of
//    a common step, like integers. Sums of integers are exact in FP32 up to 2^24.
//
// 3. Dominant keys. A score is still off by about 3e-6. This is too much for the few keys that have most of the weight. So the
//    fast kernel leaves out all keys whose score is above the limit, and k_tensor_energy adds them in FP64. The errors of the
//    many other keys are independent and mostly cancel out.
//
// 4. A check. The errors of equal particles do not cancel out, and there may be other inputs that we did not think of. So
//    k_exact_energy computes a few of the energies again in FP64. If one of them differs, solve_fast gives up.

constexpr int FRAGMENT = 16;                 // the Tensor Cores multiply matrices of 16 x 16 numbers
constexpr int TILE = 64;                     // queries per block, and keys that a block handles at a time
constexpr int MAX_FEATURES = 128;            // with more, the tiles do not fit into the shared memory
constexpr int PARTS = MAX_FEATURES / FRAGMENT;
constexpr int TENSOR_WARPS = 8, TENSOR_THREADS = TENSOR_WARPS * WARP;
constexpr int ROWS_PER_WARP = TILE / TENSOR_WARPS;    // the queries whose softmax a warp computes
constexpr int FEATURES_PER_THREAD = MAX_FEATURES / WARP;    // in the kernels with one warp per query

constexpr float STEPS = 2048.0f;             // the high parts of particles and weights are integers up to 2^11
constexpr double QUERY_STEPS = 4096.0;       // the high parts of a query are multiples of (its largest number) / 2^12
constexpr int SAMPLE_TILES = 6;              // tiles of keys from which we estimate the limit
constexpr float DOMINANT = 2.7f;             // the limit is this many standard deviations above the average score
constexpr int MAX_DOMINANT = 1024;           // places in the list of a query
constexpr double MAX_WEIGHT_ERROR = 2e-5;
constexpr int CHECKED = 80, CHECK_WARPS = 32;    // energies that are computed again: one for each processor of the GPU
constexpr double ENERGY_CHECK = 0.15, CELL_CHECK = 0.5;    // allowed differences, as parts of the tolerance

struct Dominant {
    int key;
    float score;    // the result of the Tensor Cores
};
struct Limit {
    float score;    // all keys with a larger score are in the list of dominant keys
    int listed;     // number of dominant keys
};
struct SplitMatrices {
    const __half *Q, *P;    // [padded N][2 * D + PAD]: the high parts of a row, its low parts, and unused numbers
    int N, D;               // D is a multiple of FRAGMENT
    float p_step;           // P is stored in units of p_step
};

// Shared memory has 32 banks of 4 bytes. If the length of a row were a multiple of 128 bytes, the 16 rows of a fragment would
// all be in the same banks, and the threads would have to take turns. So we make the rows a little longer.
constexpr int PAD = 16;
constexpr int WEIGHT_STRIDE = 2 * TILE + PAD, SCORE_STRIDE = WEIGHT_STRIDE / 2;    // the same number of bytes

static int round_up(int n, int multiple) { return (n + multiple - 1) / multiple * multiple; }

__device__ float fast_exp2(float x) {    // one hardware instruction, relative error 2^-22
    float result;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(result) : "f"(x));
    return result;
}

// Splits the rows of scale * in[N][D] into high parts, which are multiples of `step`, and low parts. With step = 0, every row
// gets its own step. Rows after the last one and features after the last one are filled with zeros. One warp per row.
__global__ void k_split(const double* in, double scale, double step, int N, int D, int padded_D, __half* out) {
    const int i = blockIdx.x, me = threadIdx.x;
    auto read = [&](int d) { return i < N && d < D ? scale * in[(size_t)i * D + d] : 0.0; };
    if (step == 0.0) {
        double largest = 1e-30;
        for (int d = me; d < D; d += WARP) largest = fmax(largest, fabs(read(d)));
        step = exp2(ceil(log2(warp_max(largest)))) / QUERY_STEPS;
    }
    __half* row = out + (size_t)i * (2 * padded_D + PAD);
    for (int d = me; d < padded_D; d += WARP) {
        const double x = read(d);
        const __half high = __float2half_rn((float)(rint(x / step) * step));
        row[d] = high;
        row[padded_D + d] = __float2half_rn((float)(x - __half2float(high)));
    }
}

// The building blocks of the next two kernels. WMMA is the CUDA interface to the Tensor Cores: a warp loads 16 x 16 numbers into
// a "fragment", which is spread over the registers of its threads, and mma_sync(sum, a, b, sum) computes sum += a * b.
using namespace nvcuda::wmma;
using Left = fragment<matrix_a, 16, 16, 16, __half, row_major>;
using Right = fragment<matrix_b, 16, 16, 16, __half, row_major>;
using RightTransposed = fragment<matrix_b, 16, 16, 16, __half, col_major>;
using Sum = fragment<accumulator, 16, 16, 16, float>;

// A tile of Q or P moves from GPU memory to shared memory in two steps, with registers in between. This way the next tile of
// keys is already on its way while the block still works on the current one. Each thread copies pieces of 16 bytes.
constexpr int PIECES = ((2 * MAX_FEATURES + PAD) * TILE / 8 + TENSOR_THREADS - 1) / TENSOR_THREADS;
__device__ void read_tile(const __half* tile, int size, uint4 (&piece)[PIECES]) {
#pragma unroll
    for (int c = 0; c < PIECES; ++c) {
        const int n = c * TENSOR_THREADS + threadIdx.x;
        if (n < size / 8) piece[c] = ((const uint4*)tile)[n];
    }
}
__device__ void write_tile(__half* tile, int size, const uint4 (&piece)[PIECES]) {
#pragma unroll
    for (int c = 0; c < PIECES; ++c) {
        const int n = c * TENSOR_THREADS + threadIdx.x;
        if (n < size / 8) ((uint4*)tile)[n] = piece[c];
    }
}

// scores[64][64] = Q K^T for one tile of keys, in units of p_step. Every warp computes 16 x 32 of them. The high parts of its
// queries are needed twice for every tile, so they stay in registers.
__device__ void load_queries(const __half* Q, int D, Left (&q_high)[PARTS]) {
    const int query = threadIdx.x / WARP % 4 * FRAGMENT, stride = 2 * D + PAD;
#pragma unroll
    for (int part = 0; part < PARTS; ++part)
        if (part * FRAGMENT < D) load_matrix_sync(q_high[part], Q + query * stride + part * FRAGMENT, stride);
}
__device__ void multiply_scores(const Left (&q_high)[PARTS], const __half* Q, const __half* K, int D, float* scores) {
    const int warp = threadIdx.x / WARP, query = warp % 4 * FRAGMENT, key = warp / 4 * 2 * FRAGMENT, stride = 2 * D + PAD;
    Sum main[2], correction[2];
#pragma unroll
    for (int a = 0; a < 2; ++a) {
        fill_fragment(main[a], 0.0f);
        fill_fragment(correction[a], 0.0f);
    }
#pragma unroll
    for (int part = 0; part < PARTS; ++part) {
        const int d = part * FRAGMENT;
        if (d >= D) break;
        Left q_low;
        load_matrix_sync(q_low, Q + query * stride + D + d, stride);
#pragma unroll
        for (int a = 0; a < 2; ++a) {
            RightTransposed k_high, k_low;
            load_matrix_sync(k_high, K + (key + a * FRAGMENT) * stride + d, stride);
            load_matrix_sync(k_low, K + (key + a * FRAGMENT) * stride + D + d, stride);
            mma_sync(main[a], q_high[part], k_high, main[a]);
            mma_sync(correction[a], q_low, k_high, correction[a]);
            mma_sync(correction[a], q_high[part], k_low, correction[a]);
        }
    }
#pragma unroll
    for (int a = 0; a < 2; ++a) {
#pragma unroll
        for (int e = 0; e < Sum::num_elements; ++e) main[a].x[e] += correction[a].x[e];
        store_matrix_sync(scores + query * SCORE_STRIDE + key + a * FRAGMENT, main[a], SCORE_STRIDE, mem_row_major);
    }
}

// Estimates from a sample of the keys which scores of a query are large.
//
//   Output         limits[N]: the average score plus DOMINANT standard deviations, but at most 1 more than the largest score of
//                  the sample. So there is always a key with a weight of at least 1/2, and the weights are never all tiny.
//   Launch         One block per tile of 64 queries, with 8 warps. Each warp computes the limits of 8 queries.
//   Shared memory  As in k_tensor_attention
__global__ void k_tensor_limits(SplitMatrices in, Limit* limits) {
    extern __shared__ float shared_mem[];
    const int D = in.D, tile_size = TILE * (2 * D + PAD), tiles = (in.N + TILE - 1) / TILE;
    __half *Q = (__half*)shared_mem, *K = Q + tile_size;
    float* scores = (float*)(K + tile_size);
    const int warp = threadIdx.x / WARP, lane = threadIdx.x % WARP, my_row = warp * ROWS_PER_WARP;

    uint4 piece[PIECES];
    read_tile(in.Q + (size_t)blockIdx.x * tile_size, tile_size, piece);
    write_tile(Q, tile_size, piece);
    __syncthreads();
    Left q_high[PARTS];
    load_queries(Q, D, q_high);

    float sum[ROWS_PER_WARP], squares[ROWS_PER_WARP], largest[ROWS_PER_WARP];
#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) sum[r] = squares[r] = 0.0f, largest[r] = -INFINITY;
    const int samples = min(SAMPLE_TILES, tiles);
    int sampled_keys = 0;
    for (int n = 0; n < samples; ++n) {
        const int tile = (long long)tiles * n / samples, keys = min(TILE, in.N - tile * TILE);
        read_tile(in.P + (size_t)tile * tile_size, tile_size, piece);
        __syncthreads();    // the scores of the previous tile must be finished
        write_tile(K, tile_size, piece);
        __syncthreads();
        multiply_scores(q_high, Q, K, D, scores);
        __syncthreads();
        sampled_keys += keys;
#pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r)
#pragma unroll
            for (int key = lane; key < TILE; key += WARP)
                if (key < keys) {
                    const float s = scores[(my_row + r) * SCORE_STRIDE + key] * in.p_step;
                    sum[r] += s;
                    squares[r] += s * s;
                    largest[r] = fmaxf(largest[r], s);
                }
    }
#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        const float average = warp_sum(sum[r]) / sampled_keys, best = warp_max(largest[r]);
        const float variance = fmaxf(warp_sum(squares[r]) / sampled_keys - average * average, 0.0f);
        const int query = blockIdx.x * TILE + my_row + r;
        if (lane == 0 && query < in.N) limits[query] = {fminf(average + DOMINANT * sqrtf(variance), best + 1.0f), 0};
    }
}

// Computes scores, weights and U for all keys that are not dominant, and lists the dominant ones.
//
// The usual way is one kernel for each of these steps, with the N x N scores and weights in GPU memory. The Tensor Cores
// would then mostly wait for this memory. Here, a block does all steps for 64 queries, one tile of 64 keys after the other,
// and the scores and weights never leave its shared memory.
//
//   Input          the split matrices, and limits[N].score
//   Output         U[part][padded N][D] and l[part][padded N] for a part of the keys, where U is in units of p_step / STEPS.
//                  dominant[N][MAX_DOMINANT] and limits[N].listed
//   Launch         Block (x, y) handles the queries of tile x and the keys of the tiles y * key_tiles, y * key_tiles + 1, ...
//                  It has 8 warps. A warp computes 16 x 32 scores, then the softmax of 8 queries, then 32 x 32 numbers of U.
//   Shared memory  Q[64][2 D + PAD], K[64][2 D + PAD], and scores[64][64] in FP32, which are then overwritten by
//                  weights[64][2][64] in FP16 (high and low parts). 82 KB for D = 128
//   Registers      Up to 250 of the possible 255 per thread: the high parts of the queries, U and l, and the next tile of keys
//   Boundary       Q and P are filled up with zeros to multiples of 64 rows and 16 features. The missing keys get the weight 0.
__global__ void k_tensor_attention(SplitMatrices in, int key_tiles, Limit* limits, Dominant* dominant, float* U, float* l_out) {
    extern __shared__ float shared_mem[];
    const int D = in.D, N = in.N, stride = 2 * D + PAD, tile_size = TILE * stride;
    __half *Q = (__half*)shared_mem, *K = Q + tile_size;
    float* scores = (float*)(K + tile_size);
    __half* weights = (__half*)scores;
    const int warp = threadIdx.x / WARP, lane = threadIdx.x % WARP, my_row = warp * ROWS_PER_WARP;
    const int first_query = blockIdx.x * TILE, my_query = first_query + my_row;
    const int begin_tile = blockIdx.y * key_tiles, end_tile = min(begin_tile + key_tiles, (N + TILE - 1) / TILE);

    uint4 piece[PIECES];
    read_tile(in.Q + (size_t)blockIdx.x * tile_size, tile_size, piece);
    write_tile(Q, tile_size, piece);
    __syncthreads();
    Left q_high[PARTS];
    load_queries(Q, D, q_high);
    float limit[ROWS_PER_WARP], l[ROWS_PER_WARP] = {};
#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) limit[r] = my_query + r < N ? limits[my_query + r].score : 0.0f;
    // My part of U: 2 x 2 fragments. Fragment a has the queries my_u_row + a % 2 * 16 and the features u_column(a).
    Sum u[4];
    const int my_u_row = warp % 2 * 2 * FRAGMENT;
    auto u_column = [&](int a) { return (warp / 2 + a / 2 * 4) * FRAGMENT; };
#pragma unroll
    for (int a = 0; a < 4; ++a) fill_fragment(u[a], 0.0f);

    read_tile(in.P + (size_t)begin_tile * tile_size, tile_size, piece);
    for (int tile = begin_tile; tile < end_tile; ++tile) {
        __syncthreads();    // the weights and keys of the previous tile must not be needed any more
        write_tile(K, tile_size, piece);
        __syncthreads();
        multiply_scores(q_high, Q, K, D, scores);
        __syncthreads();
        if (tile + 1 < end_tile) read_tile(in.P + (size_t)(tile + 1) * tile_size, tile_size, piece);

        // Softmax. Each thread handles the keys 2 * lane and 2 * lane + 1 of 8 queries, and stores both weights at once.
        float s[ROWS_PER_WARP][2];
#pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r)
#pragma unroll
            for (int k = 0; k < 2; ++k) s[r][k] = scores[(my_row + r) * SCORE_STRIDE + 2 * lane + k] * in.p_step;
        __syncwarp();    // the weights overwrite the scores of the same rows
        unsigned found = 0;    // two bits per query
#pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            float high[2], low[2];
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int key = tile * TILE + 2 * lane + k;
                // A particle often has a large score with itself, which the sample of the keys cannot tell.
                const bool is_dominant = key < N && (s[r][k] > limit[r] || key == my_query + r);
                const float w = is_dominant || key >= N ? 0.0f : fast_exp2(s[r][k] - limit[r]);
                constexpr float ROUND_TO_INTEGER = 12582912.0f;    // 1.5 * 2^23: the sum has no digits after the point
                high[k] = (STEPS * w + ROUND_TO_INTEGER) - ROUND_TO_INTEGER;
                low[k] = STEPS * w - high[k];
                l[r] += w;
                found |= is_dominant << (2 * r + k);
            }
            half2* row = (half2*)(weights + (my_row + r) * WEIGHT_STRIDE);
            row[lane] = __floats2half2_rn(high[0], high[1]);
            row[TILE / 2 + lane] = __floats2half2_rn(low[0], low[1]);
        }
        // Reserve places in the lists. The answer of atomicAdd takes long, so a thread first computes the next product and
        // stores its key after that. It rarely has a second one, and then it does have to wait.
        Dominant mine;
        Dominant* list = nullptr;
        int place = MAX_DOMINANT;
        while (found) {
            const int bit = __ffs(found) - 1, query = my_query + bit / 2;
            found &= found - 1;
            if (query >= N) continue;
            if (list && place < MAX_DOMINANT) list[place] = mine;
            place = atomicAdd(&limits[query].listed, 1);
            list = dominant + (size_t)query * MAX_DOMINANT;
            mine = {tile * TILE + 2 * lane + bit % 2, s[bit / 2][bit % 2]};
        }
        __syncthreads();

        // U += weights K. Each tile has its own sum, which stays small and therefore exact.
        Sum tile_u[4];
#pragma unroll
        for (int a = 0; a < 4; ++a) fill_fragment(tile_u[a], 0.0f);
#pragma unroll
        for (int k = 0; k < TILE; k += FRAGMENT) {
            Left w_high[2], w_low[2];
#pragma unroll
            for (int a = 0; a < 2; ++a) {
                const __half* from = weights + (my_u_row + a * FRAGMENT) * WEIGHT_STRIDE + k;
                load_matrix_sync(w_high[a], from, WEIGHT_STRIDE);
                load_matrix_sync(w_low[a], from + TILE, WEIGHT_STRIDE);
            }
#pragma unroll
            for (int a = 0; a < 4; a += 2) {
                if (u_column(a) >= D) continue;
                Right k_high, k_low;
                load_matrix_sync(k_high, K + k * stride + u_column(a), stride);
                load_matrix_sync(k_low, K + k * stride + D + u_column(a), stride);
#pragma unroll
                for (int b = 0; b < 2; ++b) {
                    mma_sync(tile_u[a + b], w_high[b], k_low, tile_u[a + b]);
                    mma_sync(tile_u[a + b], w_low[b], k_high, tile_u[a + b]);
                    mma_sync(tile_u[a + b], w_high[b], k_high, tile_u[a + b]);
                }
            }
        }
#pragma unroll
        for (int a = 0; a < 4; ++a)
#pragma unroll
            for (int e = 0; e < Sum::num_elements; ++e) u[a].x[e] += tile_u[a].x[e];
        if (list && place < MAX_DOMINANT) list[place] = mine;
    }
    __syncthreads();

    // Fragments can only be stored to shared memory in the right order, so U takes the place of the last keys.
    float* shared_u = (float*)K;    // [64][D]
#pragma unroll
    for (int a = 0; a < 4; ++a)
        if (u_column(a) < D) store_matrix_sync(shared_u + (my_u_row + a % 2 * FRAGMENT) * D + u_column(a), u[a], D, mem_row_major);
    __syncthreads();
    const size_t out_row = (size_t)blockIdx.y * gridDim.x * TILE + first_query;
    for (int n = threadIdx.x; n < TILE * D; n += TENSOR_THREADS) U[out_row * D + n] = shared_u[n];
#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        const float total = warp_sum(l[r]);
        if (lane == 0) l_out[out_row + my_row + r] = total;
    }
}

// Adds the dominant keys in FP64 and computes the energies.
//
//   Input          Q[N][D], P_code[N][D], and the results of k_tensor_attention. P_code is P in the transfer format, which is
//                  exact and has only half the size of FP64
//   Output         energy[N]. It is NaN if the list was too short, or if the scores were not accurate enough. The FP64 scores
//                  of the dominant keys show how large the errors are. They matter in proportion to the largest possible weight
//                  of the other keys, relative to the best key.
//   Launch         N blocks of one warp. Block i handles query i, and thread t the features t, t + 32, ...
__global__ void k_tensor_energy(const double* Q, const int* P_code, int N, int D, int padded_N, int padded_D, int parts,
                                double u_unit, const Limit* limits, const Dominant* dominant, const float* U,
                                const float* l_in, double* energy) {
    const int i = blockIdx.x, me = threadIdx.x;
    const Limit limit = limits[i];
    double q[FEATURES_PER_THREAD], u[FEATURES_PER_THREAD] = {}, l = 0.0;
#pragma unroll
    for (int b = 0; b < FEATURES_PER_THREAD; ++b) q[b] = b * WARP + me < D ? Q[(size_t)i * D + b * WARP + me] : 0.0;
    for (int part = 0; part < parts; ++part) {
        const size_t row = (size_t)part * padded_N + i;
        l += l_in[row];
#pragma unroll
        for (int b = 0; b < FEATURES_PER_THREAD; ++b)
            if (b * WARP + me < D) u[b] += U[row * padded_D + b * WARP + me] * u_unit;
    }
    double worst_error = 0.0, best = limit.score;
    for (int k = 0; k < min(limit.listed, MAX_DOMINANT); ++k) {
        const Dominant x = dominant[(size_t)i * MAX_DOMINANT + k];
        double p[FEATURES_PER_THREAD], score = 0.0;
#pragma unroll
        for (int b = 0; b < FEATURES_PER_THREAD; ++b) {
            const int d = b * WARP + me;
            p[b] = d < D ? P_code[(size_t)x.key * D + d] / P_SCALE : 0.0;
            score += q[b] * p[b];
        }
        score = warp_sum(score);
        worst_error = fmax(worst_error, fabs(score - x.score));
        best = fmax(best, score);
        const double w = exp2(score - limit.score);
        l += w;
#pragma unroll
        for (int b = 0; b < FEATURES_PER_THREAD; ++b) u[b] += w * p[b];
    }
    const bool failed = limit.listed > MAX_DOMINANT || worst_error * exp2(limit.score - best) > MAX_WEIGHT_ERROR;

    double sum = 0.0;
#pragma unroll
    for (int b = 0; b < FEATURES_PER_THREAD; ++b) sum += u[b] * u[b];
    sum = warp_sum(sum);
    if (me == 0) energy[i] = failed ? NAN : sum / (l * l);
}

__host__ __device__ int checked_query(int k, int N) { return (long long)k * N / CHECKED; }

// Computes the energy of one query with all keys in FP64, except for 2^x, where the error of FP32 is harmless.
//
//   Input          Q[N][D], P_code[N][D], limits[N]
//   Output         exact[CHECKED], in pinned memory
//   Launch         CHECKED blocks of 32 warps. A warp handles every 32nd key, and its threads the features t, t + 32, ...
//   Shared memory  The sums of all warps
__global__ void k_exact_energy(const double* Q, const int* P_code, int N, int D, const Limit* limits, double* exact) {
    __shared__ double warp_u[FEATURES_PER_THREAD][CHECK_WARPS][WARP], warp_l[CHECK_WARPS];
    const int i = checked_query(blockIdx.x, N), warp = threadIdx.x / WARP, lane = threadIdx.x % WARP;
    const double limit = limits[i].score;
    double q[FEATURES_PER_THREAD], u[FEATURES_PER_THREAD] = {}, l = 0.0;
#pragma unroll
    for (int b = 0; b < FEATURES_PER_THREAD; ++b)
        q[b] = b * WARP + lane < D ? Q[(size_t)i * D + b * WARP + lane] / P_SCALE : 0.0;
    for (int key = warp; key < N; key += CHECK_WARPS) {
        double p[FEATURES_PER_THREAD], score = 0.0;
#pragma unroll
        for (int b = 0; b < FEATURES_PER_THREAD; ++b) {
            p[b] = b * WARP + lane < D ? P_code[(size_t)key * D + b * WARP + lane] : 0;
            score += q[b] * p[b];
        }
        const double w = exp2f((float)(warp_sum(score) - limit));
        l += w;
#pragma unroll
        for (int b = 0; b < FEATURES_PER_THREAD; ++b) u[b] += w * p[b];
    }
#pragma unroll
    for (int b = 0; b < FEATURES_PER_THREAD; ++b) warp_u[b][warp][lane] = u[b];
    if (lane == 0) warp_l[warp] = l;
    __syncthreads();
    if (warp > 0) return;
    double sum = 0.0;
#pragma unroll
    for (int b = 0; b < FEATURES_PER_THREAD; ++b) {
        double total = 0.0;
        for (int w = 0; w < CHECK_WARPS; ++w) total += warp_u[b][w][lane];
        sum += total * total;
    }
    sum = warp_sum(sum) / (P_SCALE * P_SCALE);
    l = warp_sum(warp_l[lane]);
    if (lane == 0) exact[blockIdx.x] = sum / (l * l);
}

// What the check needs from attention_tensor.
struct CheckInput {
    const double* Q = nullptr;
    const Limit* limits;
};

// Blocks with fewer key_tiles finish sooner, so that more urgent work of other queues can start.
static CheckInput attention_tensor(const double* P, const int* P_code, const double* M, int N, int D, double P_max,
                                   int key_tiles, double* energy) {
    static Buffer P_split_buf{GPU}, Q_split_buf{GPU}, U_buf{GPU}, l_buf{GPU}, limits_buf{GPU}, dominant_buf{GPU};
    const double* Q = multiply_by_M(P, M, N, D);
    const int padded_D = round_up(D, FRAGMENT), padded_N = round_up(N, TILE);
    const size_t padded = (size_t)padded_N * padded_D, split = (size_t)padded_N * (2 * padded_D + PAD);
    __half *P_split = P_split_buf.get<__half>(split), *Q_split = Q_split_buf.get<__half>(split);
    const double p_step = std::exp2(std::ceil(std::log2(std::max(P_max, 1e-6)))) / STEPS;
    k_split<<<padded_N, WARP>>>(P, 1.0 / p_step, 1.0, N, D, padded_D, P_split);
    k_split<<<padded_N, WARP>>>(Q, 1.0, 0.0, N, D, padded_D, Q_split);

    const SplitMatrices in{Q_split, P_split, N, padded_D, (float)p_step};
    const int query_tiles = padded_N / TILE, parts = (query_tiles + key_tiles - 1) / key_tiles;
    float *U = U_buf.get<float>(parts * padded), *l = l_buf.get<float>((size_t)parts * padded_N);
    Limit* limits = limits_buf.get<Limit>(N);
    Dominant* dominant = dominant_buf.get<Dominant>((size_t)N * MAX_DOMINANT);
    const int shared_bytes = (2 * (2 * padded_D + PAD) + WEIGHT_STRIDE) * TILE * sizeof(__half);
    check(cudaFuncSetAttribute(k_tensor_limits, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes), "shared memory");
    check(cudaFuncSetAttribute(k_tensor_attention, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes), "shared memory");
    k_tensor_limits<<<query_tiles, TENSOR_THREADS, shared_bytes>>>(in, limits);
    k_tensor_attention<<<dim3(query_tiles, parts), TENSOR_THREADS, shared_bytes>>>(in, key_tiles, limits, dominant, U, l);
    k_tensor_energy<<<N, WARP>>>(Q, P_code, N, D, padded_N, padded_D, parts, p_step / STEPS, limits, dominant, U, l, energy);
    check(cudaGetLastError(), "launch attention kernels");
    return {Q, limits};
}

static const double* start_check(CheckInput in, const int* P_code, int N, int D, cudaStream_t stream) {
    static Buffer exact_buf{PINNED};
    double* exact = exact_buf.get<double>(CHECKED);
    k_exact_energy<<<CHECKED, CHECK_WARPS * WARP, 0, stream>>>(in.Q, P_code, N, D, in.limits, exact);
    check(cudaGetLastError(), "launch k_exact_energy");
    return exact;
}

// Compares the exact energies with those of the Tensor Cores. If a few of them are clearly less accurate than usual, others
// could be above the tolerance.
//
// An energy also has to be accurate enough for the grid cell to which it is added. The cell can have a value down to
// -GRID_LIMIT before that, so the sum can be this much smaller than the energy, and with it the allowed error.
static bool check_passed(const double* exact, const double* energy, int N) {
    auto tolerance = [](double x) { return 1e-6 + 1e-5 * x; };
    for (int k = 0; k < CHECKED; ++k) {
        const double smallest_cell = std::max(0.0, exact[k] - GRID_LIMIT);
        const double limit = std::min(ENERGY_CHECK * tolerance(exact[k]), CELL_CHECK * tolerance(smallest_cell));
        if (!(std::fabs(energy[checked_query(k, N)] - exact[k]) <= limit)) return false;
    }
    return true;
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
//
// For a large grid, we also do not want to wait until the last cell has arrived. So the grid is divided into horizontal bands,
// and each band is computed and sent back as soon as its rows are there. See StencilPlan::rows.

constexpr int ROWS = 96, COLS = 128;    // the old and the new tile together exactly fill the shared memory
constexpr int MY_ROWS = 12;             // each thread updates 12 cells that lie below each other
constexpr int THREADS = COLS * ROWS / MY_ROWS;
constexpr int SHARED_BYTES = 2 * ROWS * COLS * sizeof(float);
constexpr int MAX_STEPS = 16;           // steps per pass, must stay below ROWS / 2

struct Rows { int first, count; };      // can go past the last row of the grid, and then continues at the top
struct StencilPlan {
    int H, W, steps, per_pass, bands, band_rows;
    int end_row(int band) const;            // the band needs the input up to this row
    Rows rows(int band, int done) const;    // the rows that the band computes in the pass after which `done` steps are done
};

// Adds energy[i] to the cell with the index cell[i] = row * W + column, with one thread per particle. Several particles
// can share a cell. With a normal += two threads could overwrite each other's result, so we use atomicAdd, which makes
// them take turns.
__global__ void k_scatter(double* grid, const int* cell, const double* energy, int N, size_t begin, size_t end) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N && cell[i] >= begin && cell[i] < end) atomicAdd(&grid[cell[i]], energy[i]);
}

static void scatter(double* grid, const int* cell, const double* energy, int N, size_t begin, size_t end, cudaStream_t stream) {
    k_scatter<<<blocks_of_256(N), 256, 0, stream>>>(grid, cell, energy, N, begin, end);
    check(cudaGetLastError(), "launch k_scatter");
}

// The change of a cell in one step is
//
//   dt * (0.2 * (sum of the neighbours - 4c) - 0.1 tanh(c) + 0.05 sin(c))  =  spread * (sum of the neighbours + c * q(c^2))
//
// with spread = 0.2 dt and q(c^2) = (0.05 sin(c) - 0.1 tanh(c)) / (0.2 c) - 4, which does not depend on dt. This runs for every
// cell in every step, so we replace q by a polynomial. The smaller the cells are, the fewer terms it needs. The values never
// grow: the diffusion averages them, and the reaction makes them smaller. So the largest cell of a tile at the beginning
// tells which polynomial is good enough for all steps of the pass.
//
// In terms of the original formula, the errors are at most 1.5e-7 * |c| * dt per step. The coefficients come from NumPy:
//   np.polynomial.Chebyshev.interpolate(q, terms - 1, domain=[0, limit**2]).convert(kind=np.polynomial.Polynomial)
constexpr int MIN_TERMS = 3, MAX_TERMS = 10;
constexpr float CELL_LIMIT[] = {0.29f, 0.54f, 0.79f, 1.05f, 1.29f, 1.54f, 1.78f, 2.02f};    // for 3, 4, ... 10 terms
constexpr float REACTION[][MAX_TERMS] = {
    {-4.249999524e+00f, 1.248979332e-01f, -6.131166027e-02f},
    {-4.249999508e+00f, 1.249457623e-01f, -6.363477151e-02f, 2.146595536e-02f},
    {-4.249999541e+00f, 1.249630386e-01f, -6.409694957e-02f, 2.462246513e-02f, -6.124127192e-03f},
    {-4.249999506e+00f, 1.249675312e-01f, -6.422870792e-02f, 2.546932759e-02f, -8.028621065e-03f, 1.390349552e-03f},
    {-4.249999540e+00f, 1.249727047e-01f, -6.431162616e-02f, 2.588463645e-02f, -8.895035354e-03f, 2.183143193e-03f, -2.632909918e-04f},
    {-4.249999514e+00f, 1.249735742e-01f, -6.434037248e-02f, 2.605261521e-02f, -9.278857141e-03f, 2.593393840e-03f, -4.693268784e-04f, 3.926171189e-05f},
    {-4.249999513e+00f, 1.249748787e-01f, -6.436338234e-02f, 2.616565765e-02f, -9.519137873e-03f, 2.852191333e-03f, -6.171565462e-04f, 8.194077703e-05f, -4.899239689e-06f},
    {-4.249999502e+00f, 1.249753721e-01f, -6.437580847e-02f, 2.623073347e-02f, -9.661675469e-03f, 3.012754543e-03f, -7.179634849e-04f, 1.175651322e-04f, -1.152289141e-05f, 5.038562695e-07f}};

// Evaluates term K and all higher terms.
template <int TERMS, int K = 0>
__device__ float polynomial(float u) {
    constexpr float term = REACTION[TERMS - MIN_TERMS][K];
    if constexpr (K == TERMS - 1) return term;
    else return polynomial<TERMS, K + 1>(u) * u + term;
}

// c * q(c^2). With EXACT, cells above the limit of the polynomials are allowed.
template <int TERMS, bool EXACT>
__device__ float react(float c) {
    constexpr float limit = CELL_LIMIT[TERMS - MIN_TERMS];
    if (EXACT && fabsf(c) > limit) {
        // __sinf and __expf are single hardware instructions with an error of about 4e-7. That is harmless here: the terms are
        // multiplied by at most 0.1 dt, and for |c| > 2 the tolerance is above 2e-5. The formula is tanh |c| written with exp.
        const float tanh_size = 1.0f - 2.0f / (__expf(2.0f * fabsf(c)) + 1.0f);
        return 5.0f * (0.05f * __sinf(c) - 0.1f * copysignf(tanh_size, c)) - 4.0f * c;
    }
    return c * polynomial<TERMS>(c * c);
}

__device__ int wrap(int x, int n) { return (x % n + n) % n; }

struct Neighbours {
    int above_first, below_last, left, right;    // the first two are positions, the others are distances
};
// All steps of a pass for the MY_ROWS cells of a thread. now and next are the old and the new tile in shared memory, and
// `mine` is the position of the first cell. value holds the same cells in registers, so only the neighbours that belong to
// other threads come from shared memory.
//
// The cells are FP32. Every addition of a small change to a much larger cell loses the last digits of the change. With
// COMPENSATE, we compute what was lost, keep it in a register and add it to the next change (compensated summation).
template <int TERMS, bool EXACT, bool COMPENSATE>
__device__ void run_steps(int steps, float* now, float* next, int mine, Neighbours at, float spread, float (&value)[MY_ROWS],
                          float (&lost)[MY_ROWS]) {
    for (int step = 0; step < steps; ++step) {
        float up = now[at.above_first], center = value[0];
#pragma unroll
        for (int i = 0; i < MY_ROWS; ++i) {
            const int cell = mine + i * COLS;
            const float down = i < MY_ROWS - 1 ? value[i + 1] : now[at.below_last];
            const float sum = (up + down) + (now[cell + at.left] + now[cell + at.right]) + react<TERMS, EXACT>(center);
            if (COMPENSATE) {
                const float change = spread * sum + lost[i], updated = center + change;
                lost[i] = change - (updated - center);
                value[i] = updated;
            } else {
                value[i] = spread * sum + center;
            }
            next[cell] = value[i];
            up = center;
            center = down;
        }
        __syncthreads();
        float* swap = now;
        now = next;
        next = swap;
    }
}

// Picks the polynomial for the largest cell of the tile.
template <bool COMPENSATE, int TERMS = MIN_TERMS, class... Rest>
__device__ void run_steps_for(float largest, Rest&&... rest) {
    constexpr float limit = CELL_LIMIT[TERMS - MIN_TERMS];
    if (largest <= limit) run_steps<TERMS, false, COMPENSATE>(rest...);
    else if constexpr (TERMS < MAX_TERMS) run_steps_for<COMPENSATE, TERMS + 1>(largest, rest...);
    else run_steps<TERMS, true, COMPENSATE>(rest...);
}

// Advances some rows of the grid by `steps` steps, as explained at the top.
//
//   Input          grid[H][W], FP64 in the first pass (straight after the energies were added) and FP32 afterwards
//   Output         result[H][W], or wide[H][W] in FP64 if it is not null
//   Launch         One block per tile, with 1024 threads. Block (x, y) computes the inner cells that start at row
//                  rows.first + y * (ROWS - 2 * steps) and column x * (COLS - 2 * steps). A thread handles 12 cells of one column.
//   Shared memory  float now[ROWS][COLS], next[ROWS][COLS]. They swap roles after every step.
//   Registers      Every thread keeps its 12 cells, which saves about half of the reads from shared memory. With 1024 threads
//                  per block, only 64 registers are left for each thread. __launch_bounds__ tells this to the compiler.
//   Synchronizing  __syncthreads after every step, because the next one reads cells of the neighbouring threads. Blocks
//                  never wait for each other, since each one recomputes the border cells that it needs.
//   Boundary       The grid is periodic: a tile that sticks out on one side continues on the other. This also works if
//                  the grid is smaller than a tile. Then some cells are computed several times, but written only once.
template <class In, bool COMPENSATE>
__global__ __launch_bounds__(THREADS) void k_stencil(const In* grid, float* result, double* wide, int H, int W, Rows rows,
                                                     int steps, float spread) {
    extern __shared__ float shared_mem[];
    float* now = shared_mem;
    float* next = shared_mem + ROWS * COLS;
    const int col = threadIdx.x % COLS, first_row = threadIdx.x / COLS * MY_ROWS;
    const int mine = first_row * COLS + col;    // the first of my cells
    const int tile_row = rows.first + (int)blockIdx.y * (ROWS - 2 * steps) - steps;
    const int tile_col = (int)blockIdx.x * (COLS - 2 * steps) - steps;

    // Copy my cells of the tile.
    float value[MY_ROWS], lost[MY_ROWS], largest = 0.0f;
    const int grid_col = wrap(tile_col + col, W);
    int grid_row = wrap(tile_row + first_row, H);
#pragma unroll
    for (int i = 0; i < MY_ROWS; ++i) {
        const In x = grid[(size_t)grid_row * W + grid_col];
        value[i] = (float)x;
        if (COMPENSATE) lost[i] = (float)(x - value[i]);
        now[mine + i * COLS] = value[i];
        largest = fmaxf(largest, fabsf(value[i]));
        if (++grid_row == H) grid_row = 0;
    }
    // Every warp writes its largest cell into the part of the shared memory that is not used yet, and then reads the others.
    largest = warp_max(largest);
    const int warp = threadIdx.x / WARP, lane = threadIdx.x % WARP;
    if (lane == 0) next[warp] = largest;
    __syncthreads();
    largest = warp_max(lane < THREADS / WARP ? next[lane] : 0.0f);
    __syncthreads();

    // At the border of the tile we simply use the cell itself in place of its missing neighbour. The result is wrong, but
    // these are exactly the cells that we throw away at the end.
    Neighbours at;
    at.above_first = first_row > 0 ? mine - COLS : mine;
    at.below_last = first_row + MY_ROWS < ROWS ? mine + MY_ROWS * COLS : mine + (MY_ROWS - 1) * COLS;
    at.left = col > 0 ? -1 : 0;
    at.right = col < COLS - 1 ? 1 : 0;
    run_steps_for<COMPENSATE>(largest, steps, now, next, mine, at, spread, value, lost);

    // Only the inner cells are correct, so only those go back to the grid.
    if (col < steps || col >= COLS - steps || tile_col + col >= W) return;
#pragma unroll
    for (int i = 0; i < MY_ROWS; ++i) {
        const int r = first_row + i;
        if (r < steps || r >= ROWS - steps || tile_row + r >= rows.first + rows.count) continue;
        const size_t cell = (size_t)wrap(tile_row + r, H) * W + tile_col + col;
        if (wide) wide[cell] = value[i];
        else result[cell] = value[i];
    }
}

static dim3 tiles(int rows, int W, int steps) {
    const int inner_rows = ROWS - 2 * steps, inner_cols = COLS - 2 * steps;
    return dim3((W + inner_cols - 1) / inner_cols, (rows + inner_rows - 1) / inner_rows);
}

// Finds the fastest number of steps per pass. More steps mean fewer passes, but also more cells that are computed twice.
//
// If the grid is high enough, we use bands. Each launch is then too small to fill the GPU, but several bands are in progress
// at the same time, and the transfers overlap with the computation.
constexpr int PROCESSORS = 80;            // each of them holds one tile at a time
constexpr double LOAD_AND_STORE = 4.0;    // measured: loading and storing a tile takes as long as 4 steps
constexpr int BAND_TILES = PROCESSORS / 2;

static StencilPlan plan_stencil(int H, int W, int steps, bool allow_bands) {
    StencilPlan best{H, W, steps, 1, 1, H};
    double best_time = INFINITY;
    for (int k = 1; k <= std::min(MAX_STEPS, std::max(steps, 1)); ++k) {
        const int passes = (steps + k - 1) / k;
        const dim3 all = tiles(H, W, k);
        const int band_rows = std::max(1, BAND_TILES / (int)all.x) * (ROWS - 2 * k);
        const bool in_bands = allow_bands && H >= 2 * band_rows + 2 * steps;
        if (best.bands > 1 && !in_bands) continue;
        const int bands = in_bands ? (H + 2 * steps + band_rows - 1) / band_rows : 1;    // they continue past the last row
        const double launches = in_bands ? (double)H / band_rows : (all.x * all.y + PROCESSORS - 1) / PROCESSORS;
        const double time = passes * launches * (k + LOAD_AND_STORE);
        if (time >= best_time && (!in_bands || best.bands > 1)) continue;
        best = {H, W, steps, k, bands, in_bands ? band_rows : H};
        best_time = time;
    }
    return best;
}

int StencilPlan::end_row(int band) const { return std::min(H, (band + 1) * band_rows); }

// To compute k steps for some rows, a pass needs the k rows above and below them. When a band arrives, the rows below it are
// not there yet. So the band moves up by k rows in every pass, and the next band later computes the rows that it left out:
//
//   pass 1    | band 0      | band 1       | band 2       |
//   pass 2    | band 0    | band 1       | band 2       |       ->  rows
//   pass 3    | band 0  | band 1       | band 2       |
//
// The first rows of the grid need the last ones, because the grid is periodic. So the first band starts below them, and the
// last band goes on past the end of the grid and computes them.
Rows StencilPlan::rows(int band, int done) const {
    if (bands == 1) return {0, H};
    const int begin = std::max(band * band_rows - done, done), end = std::min((band + 1) * band_rows - done, H + done);
    return {begin, std::max(0, end - begin)};
}

// Several bands are in progress at the same time, each in its own queue. This event tells that a band has finished a pass.
constexpr int BAND_QUEUES = 5;
static cudaEvent_t pass_done(int band, int pass) {
    static std::vector<std::vector<cudaEvent_t>> events;
    if ((int)events.size() <= band) events.resize(band + 1);
    while ((int)events[band].size() <= pass) {
        cudaEvent_t event;
        check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming), "create event");
        events[band].push_back(event);
    }
    return events[band][pass];
}

// Starts all passes of one band, as soon as `ready` has happened. Returns the array with the FP32 result, which is the same for
// all bands. If `wide` is not null, the result goes there instead, in FP64. *queue receives the queue in which the work runs.
static const float* stencil_band(const StencilPlan& plan, int band, const double* grid, double dt, bool compensate,
                                 cudaEvent_t ready, Buffer (&work)[2], double* wide, cudaStream_t* queue) {
    static cudaStream_t queues[BAND_QUEUES] = {};
    if (!queues[0])    // priority -1: these kernels go before those of the attention
        for (cudaStream_t& q : queues) check(cudaStreamCreateWithPriority(&q, cudaStreamNonBlocking, -1), "create stream");
    const cudaStream_t stream = *queue = queues[band % BAND_QUEUES];
    check(cudaStreamWaitEvent(stream, ready, 0), "wait for band");
    const int H = plan.H, W = plan.W, steps = plan.steps;
    float* now = work[0].get<float>((size_t)H * W);
    float* next = work[1].get<float>((size_t)H * W);
    const float spread = (float)(0.2 * dt);
    // The first pass takes the odd steps, so that no pass is longer than the one after it.
    int done = 0, todo = steps % plan.per_pass ? steps % plan.per_pass : std::min(plan.per_pass, steps);
    auto run = [&](auto kernel, auto* in, float* out, Rows rows, int todo) {
        check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SHARED_BYTES), "shared memory");
        double* wide_out = done + todo == steps ? wide : nullptr;    // in the last pass
        if (rows.count)
            kernel<<<tiles(rows.count, W, todo), THREADS, SHARED_BYTES, stream>>>(in, out, wide_out, H, W, rows, todo, spread);
    };
    int pass = 0;
    do {
        // The pass reads rows that the band above has written in its previous pass.
        if (band > 0 && pass > 0) check(cudaStreamWaitEvent(stream, pass_done(band - 1, pass - 1), 0), "wait for pass");
        const Rows rows = plan.rows(band, done + todo);
        // The rows past the end of the grid are followed by [done, done + 2 * todo), which belong to the bands at the top.
        if (plan.bands > 1 && rows.count && rows.first + rows.count == H + done + todo && pass > 0)
            for (int top = 0; top < band - 1; ++top) {
                const Rows there = plan.rows(top, done);
                if (there.count && there.first < done + 2 * todo)
                    check(cudaStreamWaitEvent(stream, pass_done(top, pass - 1), 0), "wait for pass");
            }
        if (done == 0) run(compensate ? k_stencil<double, true> : k_stencil<double, false>, grid, now, rows, todo);
        else {
            run(compensate ? k_stencil<float, true> : k_stencil<float, false>, now, next, rows, todo);
            std::swap(now, next);
        }
        if (plan.bands > 1) check(cudaEventRecord(pass_done(band, pass), stream), "record event");
        ++pass;
        done += todo;
        todo = plan.per_pass;
    } while (done < steps);
    check(cudaGetLastError(), "launch k_stencil");
    return now;
}

// If all energies go to a few cells, they only change the grid near these cells: a change travels one cell per step. We then
// compute the whole grid without the energies, so that it does not have to wait for them. Afterwards we repeat only a window
// around each hot cell with them.
//
// The windows are computed like one small periodic grid. That is wrong at their borders, and this error also travels one
// cell per step. With 2 * steps cells on each side of the hot cell, the inner part that the energies can reach is correct.
constexpr int MAX_WINDOWS = 16;
struct HotCells { int count, row[MAX_WINDOWS], col[MAX_WINDOWS]; };

// windows[count][4 * steps + 1][4 * steps + 1] = the grid around each hot cell, with the energies added[count]. A window can
// contain other hot cells too. One thread per cell.
__global__ void k_copy_windows(const double* grid, int H, int W, int steps, HotCells hot, const double* added, double* windows) {
    const int side = 4 * steps + 1, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hot.count * side * side) return;
    const int window = i / (side * side);
    const int row = wrap(hot.row[window] - 2 * steps + i / side % side, H);
    const int col = wrap(hot.col[window] - 2 * steps + i % side, W);
    double value = grid[(size_t)row * W + col];
    for (int k = 0; k < hot.count; ++k)
        if (hot.row[k] == row && hot.col[k] == col) value += added[k];
    windows[i] = value;
}

static void copy_windows(const double* grid, int H, int W, int steps, const HotCells& hot, const double* added, double* windows) {
    const int side = 4 * steps + 1;
    k_copy_windows<<<blocks_of_256((size_t)hot.count * side * side), 256>>>(grid, H, W, steps, hot, added, windows);
}

// inner[count][2 * steps + 1][2 * steps + 1] = the inner part of the windows
__global__ void k_cut_windows(const float* windows, int steps, int count, double* inner) {
    const int side = 4 * steps + 1, small = 2 * steps + 1, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count * small * small) return;
    const int window = i / (small * small), row = steps + i / small % small, col = steps + i % small;
    inner[i] = windows[(window * side + row) * side + col];
}

static void cut_windows(const float* windows, int steps, int count, double* inner) {
    k_cut_windows<<<blocks_of_256((size_t)count * (2 * steps + 1) * (2 * steps + 1)), 256>>>(windows, steps, count, inner);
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

static void stencil_precise(double* grid, int H, int W, int steps, double dt) {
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

// Up to this number of particles, FP64 softmax weights cost almost no time, so we take the extra accuracy.
constexpr int FEW_PARTICLES = 1024;

// The FP32 stencil reads neighbours with an error of up to 2^-24 times their size. If large positive and negative cells
// cancel out, this error is all that remains. For grids up to this size it stays well below the absolute tolerance of 1e-6.
// A time step above 1 could make the simulation unstable, and then every error grows.
constexpr double STENCIL_GRID_LIMIT = 16.0, STENCIL_DT_LIMIT = 1.0;
static bool fp32_stencil_is_accurate(double grid_max, double dt) {
    return grid_max <= STENCIL_GRID_LIMIT && dt >= 0.0 && dt <= STENCIL_DT_LIMIT;
}
// Compensated summation makes every step slower. Small cells do not need it, unless there are many steps, or unless the
// changes are so small that they mostly disappear in the rounding.
constexpr int PLAIN_STEPS = 256;
constexpr double PLAIN_DT = 0.01;
static bool needs_compensation(int steps, double dt) { return steps > PLAIN_STEPS || dt < PLAIN_DT; }

// Each CPU thread repeatedly encodes one piece into pinned memory and lets the GPU fetch it. Once a piece has arrived,
// its memory is used again. The pinned memory is therefore small enough to stay in the CPU cache, which saves a detour
// through main memory. Returns the largest absolute value, from which the caller decides whether the format was good enough.
//
// Only the pieces from first_piece to end_piece are sent. In the meantime, one of the threads first calls `meanwhile`, which
// starts GPU work. Starting a kernel takes about 5 us, and there are hundreds of them.
template <class Encoder>
static double upload(void* gpu, size_t piece_bytes, const double* cpu, size_t n, cudaStream_t stream, Encoder encode,
                     size_t first_piece, size_t end_piece, const std::function<void()>& meanwhile) {
    static Buffer slots_buf{PINNED_FAR};
    static cudaEvent_t arrived[HOST_THREADS * SLOTS_PER_THREAD] = {};
    char* slots = slots_buf.get<char>(HOST_THREADS * SLOTS_PER_THREAD * PIECE_BYTES_32);
    if (!arrived[0])
        for (cudaEvent_t& event : arrived) check(cudaEventCreate(&event), "create event");

    double largest = 0.0;
    std::atomic<cudaError_t> error{cudaSuccess};    // exceptions cannot leave a parallel region
    std::exception_ptr failure;
#pragma omp parallel num_threads(HOST_THREADS) reduction(max : largest)
    {
#pragma omp master
        if (meanwhile) try {
            meanwhile();
        } catch (...) {
            failure = std::current_exception();
        }
        int turn = 0;
#pragma omp for schedule(dynamic)
        for (size_t piece = first_piece; piece < std::min(end_piece, (n + PIECE - 1) / PIECE); ++piece) {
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
    if (failure) std::rethrow_exception(failure);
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
//
// On a fast link, results on the far memory node (see allocate_pinned) are faster, but only if no other program is busy there.
// Otherwise they can be several times slower. So solve_fast measures the speed of its downloads, and if it is low, the next
// calls use the near node. After NEAR_CALLS calls we try the far node again. On a slow link, we stay on the near node.
struct ResultMemory {
    double* ptr;
    size_t count;
    bool far, in_use;
};
static std::vector<ResultMemory> result_pool;
constexpr int NEW_RESULTS = 5;          // arrays that are allocated together on each node, but only one if they are very large
constexpr size_t VERY_LARGE = 1 << 24;  // numbers in an array, 128 MB
constexpr size_t LARGE_POOL = 32;       // from this number of arrays on, unused ones are freed before we allocate more
constexpr int NEAR_CALLS = 20;
static int near_calls = 0;              // calls that still have to use the near node

static double* borrow_result(size_t count) {
    const bool far = near_calls == 0;
    if (!far) --near_calls;
    auto find = [&] {
        ResultMemory* best = nullptr;    // the smallest unused array that is large enough
        for (ResultMemory& r : result_pool)
            if (!r.in_use && r.far == far && r.count >= count && (!best || r.count < best->count)) best = &r;
        return best;
    };
    ResultMemory* best = find();
    if (!best) {
        if (result_pool.size() >= LARGE_POOL) {
            std::vector<ResultMemory> used;
            for (const ResultMemory& r : result_pool)
                if (r.in_use) used.push_back(r);
                else check(cudaFreeHost(r.ptr), "free result memory");
            result_pool = used;
        }
        for (int k = 0; k < (count < VERY_LARGE ? NEW_RESULTS : 1); ++k)
            for (bool node : {true, false})
                result_pool.push_back({(double*)allocate_pinned(count * sizeof(double), node), count, node, false});
        best = find();
    }
    best->in_use = true;
    return best->ptr;
}

// Decoding the compact format costs the CPU more time than a fast link saves. On such a link the GPU converts the result
// to FP64 itself and writes it directly to the result array. The two PCIe cards of the cluster differ here (3.3 GB/s and
// 13 GB/s), so we measure the speed once, with an unused result array on the near node.
constexpr double FAST_LINK = 8e9;            // bytes per second
constexpr size_t MEASURED_BYTES = 1 << 20;   // the time for less than this says little about the speed
static bool link_is_fast(const void* gpu, double* out_grid, size_t bytes) {
    static double speed = 0.0;
    if (speed == 0.0 && bytes >= MEASURED_BYTES) {
        double* pinned = out_grid;
        for (const ResultMemory& r : result_pool)
            if (!r.far && !r.in_use && r.count * sizeof(double) >= bytes) pinned = r.ptr;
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
__global__ void k_decode_grid(const char* in, double* out, size_t begin, size_t n) {
    const size_t i = begin + (size_t)blockIdx.x * blockDim.x + threadIdx.x;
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

// Finds the distinct cells that receive energies, and replaces every entry of `index` by the position in this list. Returns
// count = 0 if there are too many of them.
static HotCells find_hot_cells(const Problem& p, int* index) {
    HotCells hot{0, {}, {}};
    const size_t side = 4 * (size_t)p.steps + 1;
    if (p.steps == 0 || side > (size_t)std::min(p.H, p.W)) return hot;
    for (int i = 0; i < p.N; ++i) {
        const int row = (int)p.coords[2 * i], col = (int)p.coords[2 * i + 1];
        int k = 0;
        while (k < hot.count && (hot.row[k] != row || hot.col[k] != col)) ++k;
        if (k == hot.count) {
            if (k == MAX_WINDOWS || (k + 1) * side * side > (size_t)p.H * p.W / 8) return hot.count = 0, hot;
            hot.row[k] = row, hot.col[k] = col, ++hot.count;
        }
        index[i] = k;
    }
    return hot;
}

// The order of the work:
//
//   copy queue     M, coordinates ─ particles ─ grid 0 ─ grid 1 ─ grid 2 ...
//   default queue                               energies
//   band queues                                            stencil 0 ─ stencil 1 ─ stencil 2 ...
//   down queue                                                         result 0 ─ result 1 ─ result 2 ...
//
// All uploads go through the copy queue, in the order in which the GPU needs them. We must not spread them over several queues:
// the link serves one queue until it is empty, so a small upload in another queue could have to wait for the whole grid.
//
// Normally the particles come first, because the grid needs the energies. With a few hot cells it does not need them. Then some
// bands go ahead, so that the GPU and the download have something to do from the beginning.
constexpr int BANDS_BEFORE_PARTICLES = 3;
// Kernels of the attention cannot be interrupted, so in this case they are cut into shorter blocks.
constexpr int KEY_TILES = 32, SHORT_KEY_TILES = 8;

// Returns false if the inputs are too large for the compact formats, or if the energies are not accurate enough. The outputs are
// then not valid, and some work may still be in progress.
static bool solve_fast(const Problem& p, double* out_grid, double* out_energy) {
    static Buffer P_code_buf{GPU}, grid_code_buf{GPU}, wide_buf{GPU}, work[2] = {{GPU}, {GPU}};
    static Buffer index_buf{GPU}, added_buf{GPU}, windows_buf{GPU}, inner_buf{GPU}, window_work[2] = {{GPU}, {GPU}};
    static Buffer index_pinned_buf{PINNED}, inner_pinned_buf{PINNED};
    static cudaStream_t copy = nullptr, prepare = nullptr, down = nullptr, checking = nullptr;
    static cudaEvent_t particles_ready = nullptr, energies_ready = nullptr, grid_ready = nullptr;
    static cudaEvent_t band_ready = nullptr, band_done = nullptr, download_begin = nullptr, download_end = nullptr;
    if (!copy) {
        for (cudaStream_t* stream : {&copy, &down, &checking})
            check(cudaStreamCreateWithFlags(stream, cudaStreamNonBlocking), "create stream");
        check(cudaStreamCreateWithPriority(&prepare, cudaStreamNonBlocking, -1), "create stream");
        for (cudaEvent_t* event : {&particles_ready, &energies_ready, &grid_ready, &band_ready, &band_done, &download_begin,
                                   &download_end})
            check(cudaEventCreate(event), "create event");
    }
    const size_t features = (size_t)p.N * p.D, cells = (size_t)p.H * p.W;
    double* P = P_buf.get<double>(features);
    double* M = M_buf.get<double>((size_t)p.D * p.D);
    double* grid = grid_buf.get<double>(cells);
    double* energy = energy_buf.get<double>(p.N);
    int* P_code = P_code_buf.get<int>(round_up_to_pieces(features));
    char* grid_code = grid_code_buf.get<char>(round_up_to_pieces(cells) * 3);
    double* wide = wide_buf.get<double>(cells);

    double M_squared = 0.0;
    for (size_t k = 0; k < (size_t)p.D * p.D; ++k) M_squared += p.M[k] * p.M[k];
    check(cudaMemcpyAsync(M, p.M, sizeof(double) * p.D * p.D, cudaMemcpyHostToDevice, copy), "upload M");
    const int* cell = upload_cells(p, copy);
    int *index = index_pinned_buf.get<int>(p.N), *gpu_index = index_buf.get<int>(p.N);
    const HotCells hot = find_hot_cells(p, index);
    if (hot.count) check(cudaMemcpyAsync(gpu_index, index, sizeof(int) * p.N, cudaMemcpyHostToDevice, copy), "upload index");

    const StencilPlan plan = plan_stencil(p.H, p.W, p.steps, true);
    const bool fast_link = link_is_fast(grid, out_grid, cells * sizeof(double)), compensate = needs_compensation(p.steps, p.dt);
    cudaStream_t queue = nullptr;    // of the last band
    const float* result = nullptr;
    size_t measured_bytes = 0;       // of the last large download
    CheckInput to_check;

    // While the CPU threads encode and send one part of the input, one of them starts the GPU work for the part before it.
    std::function<void()> next_work;
    auto upload_particles = [&] {
        const double P_max = upload(P_code, PIECE_BYTES_32, p.P, features, copy, encode_particles, 0, SIZE_MAX,
                                    std::exchange(next_work, nullptr));
        // An energy is the squared length of an average of particles, so it is at most D * P_max^2. Even if all of them land on
        // the same cell, its value must fit into the result format.
        const double largest_cell = features * P_max * P_max + GRID_LIMIT;
        const bool accurate = P_max <= P_LIMIT && P_max * std::sqrt(M_squared) <= SCORE_LIMIT && largest_cell <= FLOAT24_LIMIT &&
                              fp32_stencil_is_accurate(GRID_LIMIT, p.dt);
        check(cudaEventRecord(particles_ready, copy), "record event");
        next_work = [&, P_max] {
            check(cudaStreamWaitEvent(0, particles_ready, 0), "wait for particles");
            k_decode_particles<<<blocks_of_256(features), 256>>>(P_code, P, features);
            if (p.N <= FEW_PARTICLES || p.D > MAX_FEATURES) attention(P, M, p.N, p.D, energy);
            else to_check = attention_tensor(P, P_code, M, p.N, p.D, P_max, hot.count ? SHORT_KEY_TILES : KEY_TILES, energy);
            check(cudaEventRecord(energies_ready), "record event");
            if (!hot.count) check(cudaStreamWaitEvent(prepare, energies_ready, 0), "wait for energies");
        };
        return accurate;
    };
    // Starts the stencil for a band, whose pieces of the grid are already on their way to the GPU, and sends the result back.
    auto start_band = [&](int band, size_t first_piece, size_t end_piece) {
        const size_t begin = first_piece * PIECE, end = std::min(cells, end_piece * PIECE);
        if (end > begin) {
            k_decode_grid<<<blocks_of_256(end - begin), 256, 0, prepare>>>(grid_code, grid, begin, end);
            if (!hot.count) scatter(grid, cell, energy, p.N, begin, end, prepare);
        }
        check(cudaEventRecord(band_ready, prepare), "record event");
        result = stencil_band(plan, band, grid, p.dt, compensate, band_ready, work, fast_link ? wide : nullptr, &queue);
        check(cudaEventRecord(band_done, queue), "record event");
        if (!fast_link) {
            check(cudaStreamWaitEvent(0, band_done, 0), "wait for band");
            return;
        }
        check(cudaStreamWaitEvent(down, band_done, 0), "wait for band");
        for (Rows rows = plan.rows(band, p.steps); rows.count > 0;) {    // two parts if the band goes past the end of the grid
            const int first = rows.first % p.H, count = std::min(rows.count, p.H - first);
            const size_t offset = (size_t)first * p.W;
            const size_t bytes = (size_t)count * p.W * sizeof(double);
            if (bytes >= MEASURED_BYTES) {
                measured_bytes = bytes;
                check(cudaEventRecord(download_begin, down), "record event");
            }
            check(cudaMemcpyAsync(out_grid + offset, wide + offset, bytes, cudaMemcpyDeviceToHost, down), "download band");
            if (bytes >= MEASURED_BYTES) check(cudaEventRecord(download_end, down), "record event");
            rows.first += count;
            rows.count -= count;
        }
    };
    const int particles_turn = hot.count ? std::min(BANDS_BEFORE_PARTICLES, plan.bands - 1) : 0;
    size_t sent = 0;
    for (int band = 0; band < plan.bands; ++band) {
        if (band == particles_turn && !upload_particles()) return false;
        const size_t first = sent, end = ((size_t)plan.end_row(band) * p.W + PIECE - 1) / PIECE;
        const double grid_max = upload(grid_code, PIECE_BYTES_24, p.grid, cells, copy, encode_grid, first, end,
                                       std::exchange(next_work, nullptr));
        if (grid_max > GRID_LIMIT) return false;
        check(cudaEventRecord(grid_ready, copy), "record event");
        check(cudaStreamWaitEvent(prepare, grid_ready, 0), "wait for grid");
        next_work = [&, band, first, end] { start_band(band, first, end); };
        sent = end;
    }
    next_work();

    const int side = 4 * p.steps + 1, small = 2 * p.steps + 1;    // of a window, and of its inner part
    const double* inner = nullptr;
    if (hot.count) {
        double* added = added_buf.get<double>(MAX_WINDOWS);
        double* windows = windows_buf.get<double>((size_t)hot.count * side * side);
        double* gpu_inner = inner_buf.get<double>((size_t)hot.count * small * small);
        double* pinned = inner_pinned_buf.get<double>((size_t)hot.count * small * small);
        check(cudaStreamWaitEvent(0, band_ready, 0), "wait for grid");
        check(cudaMemsetAsync(added, 0, MAX_WINDOWS * sizeof(double)), "clear sums");
        scatter(added, gpu_index, energy, p.N, 0, hot.count, 0);
        copy_windows(grid, p.H, p.W, p.steps, hot, added, windows);
        check(cudaEventRecord(band_ready), "record event");
        const StencilPlan window_plan = plan_stencil(hot.count * side, side, p.steps, false);
        const float* done = stencil_band(window_plan, 0, windows, p.dt, compensate, band_ready, window_work, nullptr, &queue);
        check(cudaEventRecord(band_done, queue), "record event");
        check(cudaStreamWaitEvent(0, band_done, 0), "wait for windows");
        cut_windows(done, p.steps, hot.count, gpu_inner);
        const size_t bytes = sizeof(double) * hot.count * small * small;
        check(cudaMemcpyAsync(pinned, gpu_inner, bytes, cudaMemcpyDeviceToHost), "download windows");
        inner = pinned;
    }
    // The check begins when the stencil is finished, so that it only uses the GPU while the last results are on their way.
    const double* exact = nullptr;
    if (to_check.Q) {
        check(cudaStreamWaitEvent(checking, energies_ready, 0), "wait for energies");
        check(cudaStreamWaitEvent(checking, band_done, 0), "wait for band");
        exact = start_check(to_check, P_code, p.N, p.D, checking);
    }
    if (!fast_link) {
        k_encode_result<<<blocks_of_256(cells), 256>>>(result, grid_code, cells);
        check(cudaGetLastError(), "launch k_encode_result");
        download(out_grid, grid_code, cells);
    }
    check(cudaMemcpy(out_energy, energy, sizeof(double) * p.N, cudaMemcpyDeviceToHost), "download energy");
    check(cudaStreamSynchronize(down), "wait for grid");
    check(cudaStreamSynchronize(checking), "wait for check");
    if (!fast_link && cells * sizeof(double) >= MEASURED_BYTES) near_calls = NEAR_CALLS;
    if (measured_bytes && near_calls == 0) {
        float ms;
        check(cudaEventElapsedTime(&ms, download_begin, download_end), "measure download");
        if (measured_bytes < FAST_LINK * 1e-3 * ms) near_calls = NEAR_CALLS;
    }
    if (std::any_of(out_energy, out_energy + p.N, [](double e) { return std::isnan(e); })) return false;
    if (exact && !check_passed(exact, out_energy, p.N)) return false;

    // Put the windows into the result.
    for (int window = 0; window < hot.count; ++window)
        for (int i = 0; i < small; ++i) {
            double* row = out_grid + (size_t)((hot.row[window] - p.steps + i + p.H) % p.H) * p.W;
            for (int j = 0; j < small; ++j) row[(hot.col[window] - p.steps + j + p.W) % p.W] = *inner++;
        }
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
    attention(P, M, p.N, p.D, energy);
    scatter(grid, cell, energy, p.N, 0, cells, 0);

    double grid_max = 0.0;
#pragma omp parallel for simd num_threads(HOST_THREADS) reduction(max : grid_max)
    for (size_t k = 0; k < cells; ++k) grid_max = std::max(grid_max, std::fabs(p.grid[k]));
    if (fp32_stencil_is_accurate(grid_max, p.dt)) {
        static Buffer work[2] = {{GPU}, {GPU}};
        const StencilPlan plan = plan_stencil(p.H, p.W, p.steps, false);    // one band
        static cudaEvent_t event = nullptr;
        if (!event) check(cudaEventCreate(&event), "create event");
        check(cudaEventRecord(event), "record event");
        cudaStream_t queue;
        const float* result = stencil_band(plan, 0, grid, p.dt, true, event, work, nullptr, &queue);
        check(cudaDeviceSynchronize(), "wait for stencil");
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
