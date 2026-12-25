// Stage 2 adds the energies to the grid. Stage 3 repeats, for every cell c:
//
//   next = c + dt * (0.2 * (up + down + left + right - 4c) - 0.1 tanh(c) + 0.05 sin(c))
//
// Global memory is slow, so we read the grid once per 8 steps instead of once per step. A block copies a tile of
// 96 x 64 cells into shared memory and runs 8 steps there without talking to other blocks.
// The outermost cells of a tile lack neighbours, so they come out wrong, and each step spreads that error by one cell.
// After 8 steps the inner 80 x 48 cells are still right, and only those are written back. The tiles overlap so that
// their inner parts cover the grid.
#include "common.h"
#include <algorithm>

constexpr int ROWS = 96, COLS = 64;     // two such tiles of doubles fill the 96 KB of shared memory
constexpr int MAX_STEPS = 8;
constexpr int INNER_ROWS = ROWS - 2 * MAX_STEPS, INNER_COLS = COLS - 2 * MAX_STEPS;
constexpr int MY_ROWS = 8;              // a thread owns 8 cells of one column
constexpr int THREADS = COLS * ROWS / MY_ROWS;

// One thread per particle. atomicAdd: particles in the same cell must not overwrite each other.
__global__ void k_scatter(double* grid, const int* cell, const double* energy, int N) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) atomicAdd(&grid[cell[i]], energy[i]);
}

// -0.1 tanh(c) + 0.05 sin(c) in FP32. The error, about 1e-8, is later multiplied by dt.
//
// Most cells have |c| <= 2, where x * (polynomial in s) replaces the two slow functions. s = c^2 / 2 - 1 lies in [-1, 1].
// The coefficients come from this NumPy code:
//   f = lambda u: (0.05 * np.sin(np.sqrt(u)) - 0.1 * np.tanh(np.sqrt(u))) / np.sqrt(u)          # u = c^2
//   np.polynomial.chebyshev.cheb2poly(np.polynomial.Chebyshev.interpolate(f, 11, domain=[0, 4]).coef)
__device__ float reaction(double c) {
    constexpr int TERMS = 12;
    constexpr float coef[TERMS] = {
        -2.78955428e-02f, 7.30780923e-03f, -7.59160744e-03f, 3.95090034e-03f, -1.79448479e-03f, 8.04090194e-04f,
        -3.69735366e-04f, 1.65525182e-04f, -5.53005074e-05f, 2.47573440e-05f, -2.77973184e-05f, 1.24445142e-05f};
    const float x = (float)c;
    if (fabsf(x) <= 2.0f) {
        const float s = 0.5f * x * x - 1.0f;
        float sum = coef[TERMS - 1];
        for (int k = TERMS - 2; k >= 0; --k) sum = sum * s + coef[k];
        return x * sum;
    }
    // Remove whole turns from the angle in FP64, so that sin stays accurate for huge c. sinpif(y) = sin(pi y).
    const double turns = c * 0.15915494309189535;    // c / (2 pi)
    return 0.05f * sinpif((float)(2.0 * (turns - rint(turns)))) - 0.1f * tanhf(x);
}

__device__ int wrap(int x, int n) { return (x % n + n) % n; }

__global__ void k_stencil(const double* grid, double* result, int H, int W, int steps, double dt) {
    extern __shared__ double shared_mem[];
    double* now = shared_mem;                                   // [ROWS][COLS]
    double* next = shared_mem + ROWS * COLS;
    const int col = threadIdx.x % COLS, first_row = threadIdx.x / COLS * MY_ROWS;
    const int mine = first_row * COLS + col;                    // my topmost cell; the others are COLS apart
    const int tile_row = (int)blockIdx.y * INNER_ROWS - MAX_STEPS, tile_col = (int)blockIdx.x * INNER_COLS - MAX_STEPS;

    // Load. The grid wraps around at its edges.
    const int grid_col = wrap(tile_col + col, W);
    int grid_row = wrap(tile_row + first_row, H);
    for (int i = 0; i < MY_ROWS; ++i) {
        now[mine + i * COLS] = grid[(size_t)grid_row * W + grid_col];
        if (++grid_row == H) grid_row = 0;
    }
    __syncthreads();

    // Distance to each neighbour. At the edge of the tile a cell is its own neighbour (wrong, but see above).
    const int left = col > 0 ? -1 : 0, right = col < COLS - 1 ? 1 : 0;
    const int above_first = first_row > 0 ? -COLS : 0, below_last = first_row + MY_ROWS < ROWS ? COLS : 0;

    // The formula with its terms collected:  next = keep * c + spread * (up + down + left + right) + dt * reaction(c)
    const double keep = 1.0 - 0.8 * dt, spread = 0.2 * dt;
    const float dt32 = (float)dt;
    for (int step = 0; step < steps; ++step) {
        // Walk down my column. `up` and `center` stay in registers, so each cell needs only 3 reads.
        double up = now[mine + above_first], center = now[mine];
        for (int i = 0; i < MY_ROWS; ++i) {
            const int cell = mine + i * COLS;
            const double down = now[cell + (i < MY_ROWS - 1 ? COLS : below_last)];
            const double sum = (up + down) + (now[cell + left] + now[cell + right]);
            next[cell] = spread * sum + (keep * center + (double)(dt32 * reaction(center)));
            up = center;
            center = down;
        }
        __syncthreads();
        double* swap = now;
        now = next;
        next = swap;
    }

    // Write back the inner cells.
    if (col < MAX_STEPS || col >= COLS - MAX_STEPS || tile_col + col >= W) return;
    for (int i = 0; i < MY_ROWS; ++i) {
        const int r = first_row + i;
        if (r >= MAX_STEPS && r < ROWS - MAX_STEPS && tile_row + r < H)
            result[(size_t)(tile_row + r) * W + tile_col + col] = now[mine + i * COLS];
    }
}

void scatter(double* grid, const int* cell, const double* energy, int N) {
    k_scatter<<<(N + 255) / 256, 256>>>(grid, cell, energy, N);
    check(cudaGetLastError(), "launch k_scatter");
}

void stencil(double* grid, int H, int W, int steps, double dt) {
    static Buffer other_buf{GPU};
    double* now = grid;
    double* next = other_buf.get<double>((size_t)H * W);
    const int shared_bytes = 2 * ROWS * COLS * sizeof(double);
    check(cudaFuncSetAttribute(k_stencil, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes), "set shared memory");

    const dim3 blocks((W + INNER_COLS - 1) / INNER_COLS, (H + INNER_ROWS - 1) / INNER_ROWS);
    for (int done = 0; done < steps; done += MAX_STEPS) {
        k_stencil<<<blocks, THREADS, shared_bytes>>>(now, next, H, W, std::min(MAX_STEPS, steps - done), dt);
        std::swap(now, next);
    }
    check(cudaGetLastError(), "launch k_stencil");
    if (now != grid) check(cudaMemcpyAsync(grid, now, sizeof(double) * H * W, cudaMemcpyDeviceToDevice), "copy grid");
}
