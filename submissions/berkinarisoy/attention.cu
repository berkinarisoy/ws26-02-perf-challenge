// Stage 1: the energy of each particle.
//
//   Q = P M * log2(e) / sqrt(D)            score(i, j) = Q[i] . P[j]
//   energy[i] = |sum_j 2^score P[j]|^2 / (sum_j 2^score)^2
//
// Particle i is the "query", j the "key". The N x N scores are never stored. We walk over the keys in tiles and
// keep three running values per query (online softmax):
//
//   m   reference score, close to the largest so far
//   l   sum of 2^(score - m)
//   U   sum of 2^(score - m) * P[j]
//
// If a much larger score appears, m moves up, and multiplying l and U by 2^(old m - new m) corrects all old terms.
#include "common.h"
#include <cmath>

// A block handles 64 queries. Its threads form 16 rows of 16, and each row owns 4 queries.
// Inside a row, the 16 threads first split the keys of a tile, then split the features of U.
constexpr int QUERIES = 64, ROW = 16, MY_QUERIES = 4;
constexpr int THREADS = QUERIES / MY_QUERIES * ROW;

// Keys per tile. With 128 features only 16 keys fit in shared memory (96 KB per block).
template <int DP> constexpr int TILE_SIZE = DP == 128 ? 16 : 64;

// Computes Q and stores Q and P in the order in which k_attention reads them. One thread per entry (i, d).
//
// Shared memory has 32 banks, and a warp is served in one go only if its 32 threads hit different banks, for example
// 32 neighbouring numbers. The score loop reads one feature of many particles, so there the particles must be
// neighbours: [group of particles][feature][particle in group]. The U loop reads many features of one particle, so it
// gets P in the usual order. With both orders prepared here, k_attention loads a tile with a plain copy.
//
// DP is D rounded up to 32, 64 or 128, and N is rounded up to whole groups. The padding is zero.
template <int DP, class Real>
__global__ void k_prepare(const double* P, const double* M, int N, int D, int padded_N, double scale,
                          double* Q_grouped, double* P_grouped, Real* P_plain) {
    constexpr int TILE = TILE_SIZE<DP>;
    const int entry = blockIdx.x * blockDim.x + threadIdx.x;
    if (entry >= padded_N * DP) return;
    const int i = entry / DP, d = entry % DP;
    double q = 0.0, p = 0.0;
    if (i < N && d < D) {
        for (int a = 0; a < D; ++a) q += P[i * D + a] * M[a * D + d];
        p = P[i * D + d];
    }
    Q_grouped[(i / QUERIES * DP + d) * QUERIES + i % QUERIES] = q * scale;
    P_grouped[(i / TILE * DP + d) * TILE + i % TILE] = p;
    P_plain[entry] = (Real)p;
}

// Combine one value from each thread of a row, using shuffles.
__device__ double row_max(double x) {
    for (int k = ROW / 2; k > 0; k /= 2) x = fmax(x, __shfl_xor_sync(~0u, x, k));
    return x;
}
__device__ double row_sum(double x) {
    for (int k = ROW / 2; k > 0; k /= 2) x += __shfl_xor_sync(~0u, x, k);
    return x;
}

// Real is the type of the weights: float is fast, double is for inputs with large values. Scores are always double,
// because the exponential magnifies their error. DP is fixed at compile time, so that the compiler can unroll the
// small loops and keep the small arrays in registers.
template <int DP, class Real>
__global__ void k_attention(const double* Q_grouped, const double* P_grouped, const Real* P_plain, int N, double* energy) {
    constexpr int TILE = TILE_SIZE<DP>, MY_KEYS = TILE / ROW, MY_DIMS = DP / ROW;
    const int me = threadIdx.x, col = me % ROW, row = me / ROW;
    const int first_query = blockIdx.x * QUERIES, my_query = row * MY_QUERIES;

    extern __shared__ double shared_mem[];
    double* query = shared_mem;                                // [DP][QUERIES]
    double* key_for_score = query + DP * QUERIES;              // [DP][TILE]
    Real* key_for_sum = (Real*)(key_for_score + DP * TILE);    // [TILE][DP]

    for (int e = me; e < QUERIES * DP; e += THREADS) query[e] = Q_grouped[(size_t)first_query * DP + e];

    double m[MY_QUERIES], l[MY_QUERIES], U[MY_QUERIES][MY_DIMS];
    for (int a = 0; a < MY_QUERIES; ++a) {
        m[a] = -INFINITY;
        l[a] = 0.0;
        for (int c = 0; c < MY_DIMS; ++c) U[a][c] = 0.0;
    }

    for (int first_key = 0; first_key < N; first_key += TILE) {
        // Load the tile.
        for (int e = me; e < TILE * DP; e += THREADS) {
            key_for_score[e] = P_grouped[(size_t)first_key * DP + e];
            key_for_sum[e] = P_plain[(size_t)first_key * DP + e];
        }
        __syncthreads();

        // Scores: query . key. This thread computes 4 queries x MY_KEYS keys.
        double s[MY_QUERIES][MY_KEYS] = {};
        for (int d = 0; d < DP; ++d)
            for (int b = 0; b < MY_KEYS; ++b)
                for (int a = 0; a < MY_QUERIES; ++a)
                    s[a][b] += query[d * QUERIES + my_query + a] * key_for_score[d * TILE + b * ROW + col];

        // Keys past the end get weight 2^-inf = 0. Then check whether m must move up (always, in the first tile).
        bool move_m = false;
        for (int b = 0; b < MY_KEYS; ++b)
            for (int a = 0; a < MY_QUERIES; ++a) {
                if (first_key + b * ROW + col >= N) s[a][b] = -INFINITY;
                move_m |= s[a][b] - m[a] > 8.0;                // up to 2^8 is harmless, so m rarely moves
            }
        if (__any_sync(~0u, move_m)) {
            for (int a = 0; a < MY_QUERIES; ++a) {
                double largest = m[a];
                for (int b = 0; b < MY_KEYS; ++b) largest = fmax(largest, s[a][b]);
                largest = row_max(largest);
                const double shrink = exp2(m[a] - largest);
                m[a] = largest;
                l[a] *= shrink;
                for (int c = 0; c < MY_DIMS; ++c) U[a][c] *= shrink;
            }
        }

        // Weights: 2^(score - m).
        Real weight[MY_QUERIES][MY_KEYS];
        for (int b = 0; b < MY_KEYS; ++b)
            for (int a = 0; a < MY_QUERIES; ++a) {
                weight[a][b] = exp2((Real)(s[a][b] - m[a]));
                l[a] += weight[a][b];
            }

        // U += weight * key, for all keys of the tile and MY_DIMS features. The weight of key b * ROW + k is in a register
        // of thread k of this row, and a shuffle fetches it. Summed as Real within the tile, as double across tiles.
        Real tile_U[MY_QUERIES][MY_DIMS] = {};
        const int row_start = me % 32 - col;                   // position of the row within the warp
#pragma unroll    // needed so that weight[][] stays in registers
        for (int b = 0; b < MY_KEYS; ++b)
            for (int k = 0; k < ROW; ++k)
                for (int a = 0; a < MY_QUERIES; ++a) {
                    const Real w = __shfl_sync(~0u, weight[a][b], row_start + k);
                    for (int c = 0; c < MY_DIMS; ++c)
                        tile_U[a][c] += w * key_for_sum[(b * ROW + k) * DP + col * MY_DIMS + c];
                }
        for (int a = 0; a < MY_QUERIES; ++a)
            for (int c = 0; c < MY_DIMS; ++c) U[a][c] += tile_U[a][c];
        __syncthreads();                                       // everyone is done with this tile
    }

    // Each thread has part of l and part of U: combine them over the row.
    for (int a = 0; a < MY_QUERIES; ++a) {
        double norm2 = 0.0;
        for (int c = 0; c < MY_DIMS; ++c) norm2 += U[a][c] * U[a][c];
        norm2 = row_sum(norm2);
        const double total = row_sum(l[a]);
        const int i = first_query + my_query + a;
        if (col == 0 && i < N) energy[i] = norm2 / (total * total);
    }
}

template <int DP, class Real>
static void launch(const double* P, const double* M, int N, int D, double* energy) {
    constexpr int TILE = TILE_SIZE<DP>;
    static Buffer Q_buf{GPU}, P_grouped_buf{GPU}, P_plain_buf{GPU};
    const int padded_N = (N + QUERIES - 1) / QUERIES * QUERIES;
    const size_t count = (size_t)padded_N * DP;
    double* Q_grouped = Q_buf.get<double>(count);
    double* P_grouped = P_grouped_buf.get<double>(count);
    Real* P_plain = P_plain_buf.get<Real>(count);
    const double scale = 1.4426950408889634 / std::sqrt((double)D);

    auto prepare = k_prepare<DP, Real>;
    prepare<<<(padded_N * DP + 255) / 256, 256>>>(P, M, N, D, padded_N, scale, Q_grouped, P_grouped, P_plain);
    check(cudaGetLastError(), "launch k_prepare");

    const int shared_bytes = sizeof(double) * DP * (QUERIES + TILE) + sizeof(Real) * DP * TILE;
    auto kernel = k_attention<DP, Real>;
    check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes), "set shared memory");
    kernel<<<padded_N / QUERIES, THREADS, shared_bytes>>>(Q_grouped, P_grouped, P_plain, N, energy);
    check(cudaGetLastError(), "launch k_attention");
}

void attention(const double* P, const double* M, int N, int D, bool precise, double* energy) {
    if (D > 128) throw std::runtime_error("D > 128 is not supported");
    if (D <= 32) precise ? launch<32, double>(P, M, N, D, energy) : launch<32, float>(P, M, N, D, energy);
    else if (D <= 64) precise ? launch<64, double>(P, M, N, D, energy) : launch<64, float>(P, M, N, D, energy);
    else precise ? launch<128, double>(P, M, N, D, energy) : launch<128, float>(P, M, N, D, energy);
}
