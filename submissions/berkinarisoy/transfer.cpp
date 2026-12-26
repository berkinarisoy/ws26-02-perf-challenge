// The CPU side of the compact number formats that are described in transfer.h.
//
// The loops are written so that the compiler can turn them into AVX2 instructions. What limits them is the speed of the
// main memory, not the arithmetic, so they avoid every unnecessary memory access.

#include "transfer.h"
#include <immintrin.h>
#include <linux/mempolicy.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <algorithm>
#include <cmath>
#include <cstring>

// Computers with several processors, or several chips in one processor, have several memory nodes, each with its own
// connection. Linux gives the arrays of the caller memory on the node on which the caller runs. If our pinned memory were
// there too, reading the inputs and writing the results would compete for the same connection. So we ask for another node.
// This is only a hint: with one node, or without the permission, we get ordinary pinned memory.
void* allocate_pinned(size_t bytes) {
    unsigned cpu = 0, node = 0;
    unsigned long allowed = 0;
    int old_policy = MPOL_DEFAULT;
    unsigned long old_nodes = 0;
    bool moved = false;
    if (!syscall(SYS_getcpu, &cpu, &node, nullptr) &&
        !syscall(SYS_get_mempolicy, nullptr, &allowed, 8 * sizeof allowed, 0, MPOL_F_MEMS_ALLOWED) &&
        !syscall(SYS_get_mempolicy, &old_policy, &old_nodes, 8 * sizeof old_nodes, 0, 0)) {
        const unsigned long others = allowed & ~(1ul << node), target = others & -others;
        moved = target && !syscall(SYS_set_mempolicy, MPOL_PREFERRED, &target, 8 * sizeof target);
    }
    void* ptr = nullptr;
    const cudaError_t error = cudaMallocHost(&ptr, bytes);
    if (moved) syscall(SYS_set_mempolicy, old_policy, old_nodes ? &old_nodes : nullptr, old_nodes ? 8 * sizeof old_nodes : 0);
    check(error, "allocate pinned memory");
    return ptr;
}

// Adding this number to a small double rounds it to an integer, whose bits then are the lowest bits of the sum.
constexpr double ROUND_TO_INTEGER = 6755399441055744.0;   // 1.5 * 2^52

static inline int64_t to_fixed_point(double x, double scale) {
    const double sum = x * scale + ROUND_TO_INTEGER;
    int64_t bits;
    memcpy(&bits, &sum, sizeof bits);
    return bits;
}

double encode_particles(void* piece, const double* in, size_t n) {
    int32_t* out = (int32_t*)piece;
    double largest = 0.0;
#pragma omp simd reduction(max : largest)
    for (size_t i = 0; i < n; ++i) {
        out[i] = (int32_t)to_fixed_point(in[i], P_SCALE);
        largest = std::max(largest, std::fabs(in[i]));
    }
    return largest;
}

double encode_grid(void* piece, const double* in, size_t n) {
    uint16_t* low = (uint16_t*)piece;
    uint8_t* high = (uint8_t*)(low + PIECE);
    double largest = 0.0;
#pragma omp simd reduction(max : largest)
    for (size_t i = 0; i < n; ++i) {
        const int64_t bits = to_fixed_point(in[i], GRID_SCALE);
        low[i] = (uint16_t)bits;
        high[i] = (uint8_t)(bits >> 16);
        largest = std::max(largest, std::fabs(in[i]));
    }
    return largest;
}

void decode_result(double* out, const void* piece, size_t n) {
    const uint16_t* low = (const uint16_t*)piece;
    const uint8_t* high = (const uint8_t*)(low + PIECE);
    // A normal write to memory first loads the old contents into the cache, although we are about to overwrite them. We
    // therefore decode into a small buffer, and copy that with _mm_stream_pd, which writes directly to memory.
    constexpr size_t BLOCK = 512;
    alignas(32) double block[BLOCK];
    for (size_t begin = 0; begin < n; begin += BLOCK) {
        const size_t count = std::min(BLOCK, n - begin);
        for (size_t i = 0; i < count; ++i) {
            const uint32_t code = low[begin + i] | (uint32_t)high[begin + i] << 16;
            const uint32_t bits = (code >> 23) << 31 | (((code & 0x7fffff) << FLOAT24_DROPPED_BITS) + FLOAT24_BIAS);
            float x;
            memcpy(&x, &bits, sizeof x);
            block[i] = x;
        }
        size_t i = 0;
        for (; i + 2 <= count; i += 2) _mm_stream_pd(out + begin + i, _mm_load_pd(block + i));
        for (; i < count; ++i) out[begin + i] = block[i];
    }
    _mm_sfence();    // make sure that all writes have arrived
}
