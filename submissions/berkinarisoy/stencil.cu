// This file adds the energies to the grid and then runs the time steps.
//
// In every step a cell is updated from its own value and its four neighbours:
//
//   next = c + dt * (0.2 * (up + down + left + right - 4c) - 0.1 tanh(c) + 0.05 sin(c))
//
// The obvious approach reads the whole grid from the GPU's main memory in every step. To avoid that, each block copies
// one tile of the grid into its fast shared memory and computes 8 steps there before writing anything back.
//
// This has a price. The cells at the border of a tile have neighbours outside the tile, whose new values we do not know.
// After the first step the outermost ring of cells is therefore wrong, after the second step the outermost two rings,
// and so on. After 8 steps the inner 80 x 48 cells of a 96 x 64 tile are still correct, so we keep only those. We let the
// tiles overlap so that these inner parts cover the whole grid.

#include "common.h"
#include <algorithm>

constexpr int ROWS = 96, COLS = 64;     // the old and the new tile together exactly fill the shared memory
constexpr int MAX_STEPS = 8;
constexpr int INNER_ROWS = ROWS - 2 * MAX_STEPS, INNER_COLS = COLS - 2 * MAX_STEPS;
constexpr int MY_ROWS = 8;              // each thread updates 8 cells that lie below each other
constexpr int THREADS = COLS * ROWS / MY_ROWS;

// Several particles can share a cell. With a normal += two threads could overwrite each other's result, so we use
// atomicAdd, which makes them take turns.
__global__ void k_scatter(double* grid, const int* cell, const double* energy, int N) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) atomicAdd(&grid[cell[i]], energy[i]);
}

// Computes -0.1 tanh(c) + 0.05 sin(c).
//
// This runs for every cell in every step, and tanh and sin are expensive. Most cells have values between -2 and 2, and in
// that range we can use a polynomial instead. Its error is about 1e-8, which is far below the tolerance of the
// challenge. The coefficients were computed with NumPy:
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
    // A cell that received a lot of energy can be very large, and a float would be too coarse to tell where in the sine
    // wave it is. We therefore remove the full periods in double first. sinpif(y) computes sin(pi * y).
    const double turns = c * 0.15915494309189535;    // c / (2 pi)
    return 0.05f * sinpif((float)(2.0 * (turns - rint(turns)))) - 0.1f * tanhf(x);
}

__device__ int wrap(int x, int n) { return (x % n + n) % n; }

__global__ void k_stencil(const double* grid, double* result, int H, int W, int steps, double dt) {
    extern __shared__ double shared_mem[];
    double* now = shared_mem;
    double* next = shared_mem + ROWS * COLS;
    const int col = threadIdx.x % COLS, first_row = threadIdx.x / COLS * MY_ROWS;
    const int mine = first_row * COLS + col;    // the first of my 8 cells
    const int tile_row = (int)blockIdx.y * INNER_ROWS - MAX_STEPS, tile_col = (int)blockIdx.x * INNER_COLS - MAX_STEPS;

    // Copy my cells of the tile. The grid is periodic, so a tile that sticks out on one side continues on the other.
    const int grid_col = wrap(tile_col + col, W);
    int grid_row = wrap(tile_row + first_row, H);
    for (int i = 0; i < MY_ROWS; ++i) {
        now[mine + i * COLS] = grid[(size_t)grid_row * W + grid_col];
        if (++grid_row == H) grid_row = 0;
    }
    __syncthreads();

    // At the border of the tile we simply use the cell itself in place of its missing neighbour. The result is wrong, but
    // these are exactly the cells that we throw away at the end.
    const int left = col > 0 ? -1 : 0, right = col < COLS - 1 ? 1 : 0;
    const int above_first = first_row > 0 ? -COLS : 0, below_last = first_row + MY_ROWS < ROWS ? COLS : 0;

    // This is the formula from the top of the file, rearranged so that it needs fewer operations.
    const double keep = 1.0 - 0.8 * dt, spread = 0.2 * dt;
    const float dt32 = (float)dt;
    for (int step = 0; step < steps; ++step) {
        // Going down the column, the cell we just updated is the next one's upper neighbour. We remember its old value
        // instead of reading it again.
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

    // Only the inner cells are correct, so only those go back to the grid.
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
