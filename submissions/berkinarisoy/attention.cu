// This file computes the energy of every particle.
//
//   S[i, j] = P[i] M P[j]^T / sqrt(D),    A[i, :] = softmax(S[i, :]),    U = A P,    energy[i] = |U[i]|^2
//
// The biggest saving is to compute Q = P M / sqrt(D) once at the start. The scores are then S = Q P^T, a product of two
// matrices, and so is U = A P. The library cuBLAS multiplies matrices at close to the peak speed of the GPU, so we leave
// these two products to it and only write the softmax in between ourselves.
//
// There are N x N scores. To limit the memory, we go through the particles j (the "keys") in chunks, and for every
// particle i (the "query") we carry along
//
//   U = sum of weight[j] * P[j],    l = sum of weight[j],    m = largest score so far,    weight[j] = 2^(S[i, j] - m)
//
// Subtracting the largest score keeps the exponential from overflowing. It cancels out in the end, because the energy only
// depends on U / l. If a later chunk has a larger score, we raise m to it and multiply the old l and U by
// 2^(old m - new m). That gives the same result as if we had used the new m from the beginning.
//
// We use powers of 2 instead of e because the GPU computes them faster. The factor log2(e) that this requires is
// multiplied into Q.
//
// Precision: a small error in a score becomes a large one after the exponential, so the scores are always FP64. The
// weights and the products weight * P are less sensitive. Real is FP32 for them, unless the inputs are large or there are
// only few particles. The rounding errors of an FP32 sum grow with its length, so only the sum over one chunk is FP32 and
// the chunks are added up in FP64. We measured a relative error of the energies below 1e-6, and the tolerance is 1e-5.

#include "common.h"
#include <cublas_v2.h>
#include <algorithm>
#include <cmath>

constexpr double LOG2_E = 1.4426950408889634;
constexpr int WARP = 32;                 // threads that can exchange values directly
constexpr int SCORES_PER_THREAD = 16;    // these stay in registers
constexpr int CHUNK = WARP * SCORES_PER_THREAD;    // 1024 is equally fast but less accurate, 256 is slower

// These combine one value from each thread of a warp, and every thread receives the result.
__device__ double warp_max(double x) {
    for (int k = WARP / 2; k > 0; k /= 2) x = fmax(x, __shfl_xor_sync(~0u, x, k));
    return x;
}
__device__ double warp_sum(double x) {
    for (int k = WARP / 2; k > 0; k /= 2) x += __shfl_xor_sync(~0u, x, k);
    return x;
}

// Turns the scores of one chunk into weights 2^(score - m), where m is the largest score of the query in this chunk.
//
//   Input          scores[N][keys] with keys <= CHUNK
//   Output         weight[N][keys], chunk_m[N] = largest score, chunk_l[N] = sum of the weights
//   Launch         N blocks of one warp. Block i handles query i, and thread t the keys t, t + 32, t + 64, ...
//   Registers      Every thread keeps its 16 scores, because it needs them twice: for m and then for the weights. This
//                  way they are read from memory only once.
//   Shared memory  None. The threads of a warp can exchange values directly, so no __syncthreads is needed either.
//   Boundary       The last chunk can have fewer keys. The missing ones get the score -infinity, so their weight is 0.
//   Precision      score - m is computed in FP64. Only this small difference is rounded to Real.
template <class Real>
__global__ void k_weights(const double* scores, int keys, Real* weight, double* chunk_m, double* chunk_l) {
    const int query = blockIdx.x, me = threadIdx.x;
    const size_t row = (size_t)query * keys;
    double s[SCORES_PER_THREAD], m = -INFINITY, l = 0.0;
#pragma unroll
    for (int b = 0; b < SCORES_PER_THREAD; ++b) {
        const int key = b * WARP + me;
        s[b] = key < keys ? scores[row + key] : -INFINITY;
        m = fmax(m, s[b]);
    }
    m = warp_max(m);
#pragma unroll
    for (int b = 0; b < SCORES_PER_THREAD; ++b) {
        const int key = b * WARP + me;
        const Real w = exp2((Real)(s[b] - m));
        if (key < keys) weight[row + key] = w;
        l += w;
    }
    l = warp_sum(l);
    if (me == 0) {
        chunk_m[query] = m;
        chunk_l[query] = l;
    }
}

// Adds the sums of one chunk to the totals, as explained at the top: the side with the smaller m is scaled down first.
//
//   Input          chunk_m[N], chunk_l[N], chunk_U[N][D]. With first_chunk, the totals do not contain anything yet.
//   Output         m[N], l[N], U[N][D], updated in place
//   Launch         N blocks of one warp. Block i handles query i, and thread t the features t, t + 32, ...
//   Precision      FP64, because the errors of all chunks add up here.
template <class Real>
__global__ void k_add_chunk(const double* chunk_m, const double* chunk_l, const Real* chunk_U, int D, bool first_chunk,
                            double* m, double* l, double* U) {
    const int i = blockIdx.x;
    const double old_m = first_chunk ? -INFINITY : m[i], old_l = first_chunk ? 0.0 : l[i];
    const double new_m = fmax(old_m, chunk_m[i]);
    const double old_factor = exp2(old_m - new_m), chunk_factor = exp2(chunk_m[i] - new_m);
    for (int d = threadIdx.x; d < D; d += WARP) {
        const size_t k = (size_t)i * D + d;
        U[k] = (first_chunk ? 0.0 : U[k] * old_factor) + chunk_U[k] * chunk_factor;
    }
    __syncthreads();    // all threads must have read the old m and l
    if (threadIdx.x == 0) {
        m[i] = new_m;
        l[i] = old_l * old_factor + chunk_l[i] * chunk_factor;
    }
}

// energy[i] = |U[i] / l[i]|^2, with U[N][D] and l[N]. The threads are used in the same way as in k_add_chunk.
__global__ void k_energy(const double* U, const double* l, int D, double* energy) {
    const int i = blockIdx.x;
    double sum = 0.0;
    for (int d = threadIdx.x; d < D; d += WARP) sum += U[(size_t)i * D + d] * U[(size_t)i * D + d];
    sum = warp_sum(sum);
    if (threadIdx.x == 0) energy[i] = sum / (l[i] * l[i]);
}

template <class From, class To>
__global__ void k_convert(const From* in, To* out, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = (To)in[i];
}

static void check_blas(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string("cuBLAS: ") + cublasGetStatusString(status));
}

// cuBLAS stores matrices column by column. For it, our array P[N][D] is a matrix with D rows and N columns that has one
// particle in each column. In this view Q = M P, S = P^T Q and U = P A.
static void multiply(cublasHandle_t blas, cublasOperation_t op, int rows, int columns, int inner, double factor,
                     const double* A, int lda, const double* B, int ldb, double* result) {
    const double zero = 0.0;
    check_blas(cublasDgemm(blas, op, CUBLAS_OP_N, rows, columns, inner, &factor, A, lda, B, ldb, &zero, result, rows));
}
static void multiply(cublasHandle_t blas, cublasOperation_t op, int rows, int columns, int inner, float factor,
                     const float* A, int lda, const float* B, int ldb, float* result) {
    const float zero = 0.0f;
    check_blas(cublasSgemm(blas, op, CUBLAS_OP_N, rows, columns, inner, &factor, A, lda, B, ldb, &zero, result, rows));
}

// Several chunks are in progress at the same time, each in its own GPU queue with its own memory and its own totals.
// Towards the end of a kernel, parts of the GPU run out of work, and then a kernel of another queue can already start there.
struct Lane {
    cudaStream_t stream = nullptr;
    cublasHandle_t blas = nullptr;
    Buffer scores_buf{GPU}, weight_buf{GPU}, chunk_U_buf{GPU}, U_buf{GPU}, sums_buf{GPU};
    double *U, *m, *l;    // the totals
};
constexpr int LANES = 3;

// The queues of the lanes are ordinary CUDA streams, and the caller's work is in the default stream 0. CUDA runs these in
// the order in which they were started: the lanes begin after all earlier work in stream 0, and later work in stream 0
// begins after the lanes.
template <class Real>
void attention(const double* P, const double* M, int N, int D, double* energy) {
    static Buffer Q_buf{GPU}, P_buf{GPU};
    static cublasHandle_t blas = nullptr;
    static Lane lanes[LANES];
    if (!blas) {
        check_blas(cublasCreate(&blas));
        for (Lane& lane : lanes) {
            check(cudaStreamCreate(&lane.stream), "create stream");
            check_blas(cublasCreate(&lane.blas));
            check_blas(cublasSetStream(lane.blas, lane.stream));
        }
    }
    const size_t features = (size_t)N * D;
    double* Q = Q_buf.get<double>(features);
    Real* P_real = P_buf.get<Real>(features);
    multiply(blas, CUBLAS_OP_N, D, N, D, LOG2_E / std::sqrt((double)D), M, D, P, D, Q);
    k_convert<<<blocks_of_256(features), 256>>>(P, P_real, features);

    const int chunks = (N + CHUNK - 1) / CHUNK;
    for (int chunk = 0; chunk < chunks; ++chunk) {
        Lane& lane = lanes[chunk % LANES];
        const int first_key = chunk * CHUNK, keys = std::min(CHUNK, N - first_key);
        const size_t offset = (size_t)first_key * D;
        double* scores = lane.scores_buf.get<double>((size_t)N * CHUNK);
        Real* weight = lane.weight_buf.get<Real>((size_t)N * CHUNK);
        Real* chunk_U = lane.chunk_U_buf.get<Real>(features);
        double* sums = lane.sums_buf.get<double>(4 * (size_t)N);
        double *chunk_m = sums + 2 * (size_t)N, *chunk_l = sums + 3 * (size_t)N;
        lane.U = lane.U_buf.get<double>(features);
        lane.m = sums;
        lane.l = sums + N;

        multiply(lane.blas, CUBLAS_OP_T, keys, N, D, 1.0, P + offset, D, Q, D, scores);
        k_weights<<<N, WARP, 0, lane.stream>>>(scores, keys, weight, chunk_m, chunk_l);
        multiply(lane.blas, CUBLAS_OP_N, D, N, keys, (Real)1, P_real + offset, D, weight, keys, chunk_U);
        k_add_chunk<<<N, WARP, 0, lane.stream>>>(chunk_m, chunk_l, chunk_U, D, chunk < LANES, lane.m, lane.l, lane.U);
    }
    // The totals of the other lanes can be added in the same way as a chunk.
    const Lane& total = lanes[0];
    for (int k = 1; k < std::min(LANES, chunks); ++k)
        k_add_chunk<<<N, WARP>>>(lanes[k].m, lanes[k].l, lanes[k].U, D, false, total.m, total.l, total.U);
    k_energy<<<N, WARP>>>(total.U, total.l, D, energy);
    check(cudaGetLastError(), "launch attention kernels");
}
template void attention<float>(const double*, const double*, int, int, double*);
template void attention<double>(const double*, const double*, int, int, double*);
