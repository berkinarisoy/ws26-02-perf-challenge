// This file computes the energy of every particle.
//
// The energy of particle i comes from a weighted average of all particles, where the weight of particle j depends on how
// well the two match. That match is the score Q[i] . P[j], with Q = P M / sqrt(D). Computing Q once at the start is the
// biggest saving in the whole program, because every score then needs a single dot product instead of a double loop.
//
// There are N x N scores, and moving them all to memory and back would be slow, so we never store them. We go through
// the particles j in small tiles, use the scores of a tile right away, and then forget them. For each particle i we only
// carry along U, the weighted sum of the particles seen so far, and l, the sum of their weights.
//
// The difficulty is that the weights are exponentials, which overflow unless the largest score is subtracted first, and
// we only know the largest score after seeing every tile. So we subtract m, roughly the largest score found so far. When
// a later tile contains a much larger one, we raise m and multiply l and U by a single factor. That gives the same
// result as if we had used the new m from the beginning.
//
// We work with powers of 2 instead of e because the GPU computes them faster. The constant log2(e) that this requires is
// multiplied into Q. In the code below, particle i is called the query and particle j the key.

#include "common.h"
#include <cmath>

// Each block takes care of 64 queries. We arrange its 256 threads in 16 rows, and every row is responsible for 4 of those
// queries. While computing scores, the 16 threads of a row divide the keys of the tile among themselves. Afterwards, while
// adding up U, they divide its features instead.
constexpr int QUERIES = 64, ROW = 16, MY_QUERIES = 4;
constexpr int THREADS = QUERIES / MY_QUERIES * ROW;

// A tile normally holds 64 keys. With 128 features that would no longer fit in shared memory, so we use 16.
template <int DP> constexpr int TILE_SIZE = DP == 128 ? 16 : 64;

// This kernel computes Q, and it also rearranges Q and P for the main kernel.
//
// The rearranging matters because threads that access shared memory together are only served together if they touch
// neighbouring numbers. Otherwise they have to queue. When we compute scores, neighbouring threads want the same feature
// of different particles, so we store particles in groups and keep each feature of a group side by side. When we add up
// U, they want different features of the same particle, which is the order P already has. We therefore keep P in both
// orders, so that the main kernel can load a tile by simply copying it.
//
// We also round D up to 32, 64 or 128 (called DP) and fill the extra features with zeros, which do not change a dot
// product.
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

// These combine one value from each of the 16 threads of a row, and every thread receives the result.
__device__ double row_max(double x) {
    for (int k = ROW / 2; k > 0; k /= 2) x = fmax(x, __shfl_xor_sync(~0u, x, k));
    return x;
}
__device__ double row_sum(double x) {
    for (int k = ROW / 2; k > 0; k /= 2) x += __shfl_xor_sync(~0u, x, k);
    return x;
}

// The scores are always computed in double, because a small error in a score becomes a large one after the exponential.
// The weights are less sensitive, so Real is normally float. We only switch to double when the inputs are large.
//
// DP is a template parameter so that the compiler knows the length of the small loops below. It can then unroll them and
// keep the small arrays in registers, which the speed of this kernel depends on.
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
        for (int e = me; e < TILE * DP; e += THREADS) {
            key_for_score[e] = P_grouped[(size_t)first_key * DP + e];
            key_for_sum[e] = P_plain[(size_t)first_key * DP + e];
        }
        __syncthreads();

        // Compute the scores between my 4 queries and my share of the keys.
        double s[MY_QUERIES][MY_KEYS] = {};
        for (int d = 0; d < DP; ++d)
            for (int b = 0; b < MY_KEYS; ++b)
                for (int a = 0; a < MY_QUERIES; ++a)
                    s[a][b] += query[d * QUERIES + my_query + a] * key_for_score[d * TILE + b * ROW + col];

        // The last tile can contain padding instead of real particles. A score of -infinity gives it a weight of zero.
        // We also check here whether a score has outgrown m. Being off by up to 8 is harmless, since the weights then stay
        // below 2^8, and this tolerance means that m rarely has to change after the first tile.
        bool move_m = false;
        for (int b = 0; b < MY_KEYS; ++b)
            for (int a = 0; a < MY_QUERIES; ++a) {
                if (first_key + b * ROW + col >= N) s[a][b] = -INFINITY;
                move_m |= s[a][b] - m[a] > 8.0;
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

        Real weight[MY_QUERIES][MY_KEYS];
        for (int b = 0; b < MY_KEYS; ++b)
            for (int a = 0; a < MY_QUERIES; ++a) {
                weight[a][b] = exp2((Real)(s[a][b] - m[a]));
                l[a] += weight[a][b];
            }

        // Add this tile to U. Each thread now handles a few features but needs the weights of all keys, and most of those
        // were computed by the other threads of its row. A shuffle lets us read them directly from their registers. We
        // add up the tile in the faster type first and only then add the result to the double total.
        Real tile_U[MY_QUERIES][MY_DIMS] = {};
        const int row_start = me % 32 - col;
#pragma unroll    // without this the compiler moves weight[][] out of the registers
        for (int b = 0; b < MY_KEYS; ++b)
            for (int k = 0; k < ROW; ++k)
                for (int a = 0; a < MY_QUERIES; ++a) {
                    const Real w = __shfl_sync(~0u, weight[a][b], row_start + k);
                    for (int c = 0; c < MY_DIMS; ++c)
                        tile_U[a][c] += w * key_for_sum[(b * ROW + k) * DP + col * MY_DIMS + c];
                }
        for (int a = 0; a < MY_QUERIES; ++a)
            for (int c = 0; c < MY_DIMS; ++c) U[a][c] += tile_U[a][c];
        __syncthreads();    // the next tile overwrites this one, so everybody has to be done with it
    }

    // So far every thread only knows its own part of l and U, so we add up the parts of each row to get the energy.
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
