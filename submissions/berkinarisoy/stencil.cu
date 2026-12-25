// This file adds the energies to the grid and then runs the time steps.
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

#include "common.h"
#include <algorithm>
#include <cmath>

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
