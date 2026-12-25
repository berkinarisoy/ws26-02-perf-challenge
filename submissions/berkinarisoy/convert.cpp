// NumPy gives us doubles, but the grid travels to the GPU and back as floats. These functions convert between the two.
//
// For a large grid, a plain loop can take as long as the copy to the GPU itself. One reason is that a normal write to
// memory first loads the old contents into the cache, although we are about to overwrite them. The _mm_stream functions
// skip that step and write directly to memory.

#include "common.h"
#include <emmintrin.h>
#include <algorithm>
#include <cmath>

static __m128d absolute(__m128d x) { return _mm_andnot_pd(_mm_set1_pd(-0.0), x); }

static double larger_of(__m128d x) { return std::max(_mm_cvtsd_f64(x), _mm_cvtsd_f64(_mm_unpackhi_pd(x, x))); }

double copy_and_max(double* out, const double* in, size_t n) {
    __m128d largest = _mm_setzero_pd();
    size_t i = 0;
    for (; i + 2 <= n; i += 2) {
        const __m128d x = _mm_loadu_pd(in + i);
        largest = _mm_max_pd(largest, absolute(x));
        _mm_stream_pd(out + i, x);
    }
    double result = larger_of(largest);
    for (; i < n; ++i) result = std::max(result, std::fabs(out[i] = in[i]));
    _mm_sfence();    // make sure that all writes have arrived before the GPU starts to copy
    return result;
}

double copy_and_max(float* out, const double* in, size_t n) {
    __m128d largest = _mm_setzero_pd();
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const __m128d x = _mm_loadu_pd(in + i), y = _mm_loadu_pd(in + i + 2);
        largest = _mm_max_pd(largest, _mm_max_pd(absolute(x), absolute(y)));
        _mm_stream_ps(out + i, _mm_movelh_ps(_mm_cvtpd_ps(x), _mm_cvtpd_ps(y)));
    }
    double result = larger_of(largest);
    for (; i < n; ++i) {
        out[i] = (float)in[i];
        result = std::max(result, std::fabs(in[i]));
    }
    _mm_sfence();
    return result;
}

void widen(double* out, const float* in, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const __m128 x = _mm_loadu_ps(in + i);
        _mm_stream_pd(out + i, _mm_cvtps_pd(x));
        _mm_stream_pd(out + i + 2, _mm_cvtps_pd(_mm_movehl_ps(x, x)));
    }
    for (; i < n; ++i) out[i] = in[i];
    _mm_sfence();
}
