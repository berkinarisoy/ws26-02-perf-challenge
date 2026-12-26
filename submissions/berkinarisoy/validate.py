"""Compares solve() with a plain FP64 NumPy version on difficult inputs. Run it on a GPU node after build.sh."""
import numpy as np

from solution import solve


def reference(P, M, grid, coords, steps, dt):
    scores = P @ M @ P.T / np.sqrt(P.shape[1])
    weights = np.exp(scores - scores.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    energy = ((weights @ P) ** 2).sum(axis=1)
    c = grid.copy()
    np.add.at(c, (coords[:, 0], coords[:, 1]), energy)
    for _ in range(steps):
        neighbours = np.roll(c, 1, 0) + np.roll(c, -1, 0) + np.roll(c, 1, 1) + np.roll(c, -1, 1)
        c = c + dt * (0.2 * (neighbours - 4 * c) - 0.1 * np.tanh(c) + 0.05 * np.sin(c))
    return c, energy


def random_case(N, D, H, W, steps, dt=0.05, p=1.0, m=0.5, g=1.5):
    """p, m and g are the sizes of the values in P, M and grid."""
    r = np.random.default_rng(N + D + H + W + steps)
    coords = np.stack([r.integers(0, H, N), r.integers(0, W, N)], axis=1)
    return [r.normal(0, p, (N, D)), r.normal(0, m, (D, D)), r.uniform(-g, g, (H, W)), coords, steps, dt]


cases = {
    "one particle, one cell": random_case(1, 1, 1, 1, 5),
    "smaller than a warp and a tile": random_case(5, 3, 7, 2, 9),
    "one more than a chunk": random_case(513, 33, 97, 129, 23),
    "more than 128 features": random_case(1500, 200, 333, 77, 12),
    "zero steps": random_case(2000, 64, 200, 300, 0),
    "many steps": random_case(2000, 64, 300, 200, 640),
    "large time step": random_case(2000, 64, 300, 200, 30, dt=1.0),
    "tiny values": random_case(2000, 64, 100, 90, 10, p=1e-5, m=1e-5, g=1e-5),
    "nearly equal scores": random_case(2000, 64, 100, 90, 10, m=1e-3),
    "one score dominates": random_case(2000, 64, 100, 90, 10, p=1.5, m=0.6),
    "grid too large for the compact format": random_case(2000, 64, 200, 300, 60, g=15.0),
    "everything large": random_case(1000, 64, 200, 300, 30, p=200.0, m=200.0, g=900.0),
}
# With more than 1024 particles, the scores come from the Tensor Cores. These cases have several chunks of keys.
cases["many particles"] = random_case(9000, 64, 300, 200, 5)
cases["many particles with 2 features"] = random_case(9000, 2, 128, 128, 0)
# The next two must be detected and solved again in FP64: too many dominant keys, and scores that are small differences of
# large numbers.
cases["20 different particles"] = random_case(9000, 64, 100, 90, 5)
cases["20 different particles"][0][:] = cases["20 different particles"][0][np.arange(9000) % 20]
cases["scores with a large constant part"] = random_case(9000, 64, 100, 90, 5, p=0.8, m=0.25)
P, M = cases["scores with a large constant part"][:2]
P[:, 0], M[0, :], M[:, 0] = 4, 0, 0
M[0, 0] = 60
cases["zeros"] = [np.zeros_like(x) if k < 3 else x for k, x in enumerate(random_case(2000, 64, 100, 90, 10))]
cases["identical particles"] = random_case(2000, 64, 100, 90, 10)
cases["identical particles"][0][:] = cases["identical particles"][0][0]
cases["all particles in one cell"] = random_case(2000, 64, 100, 90, 10)
cases["all particles in one cell"][3][:] = [99, 89]

for name, case in cases.items():
    # The largest error in units of the allowed error, for the grid and for the energies. Both must be at most 1.
    errors = [np.max(np.abs(got - want) / (1e-6 + 1e-5 * np.abs(want))) for got, want in zip(solve(*case), reference(*case))]
    print(f"{name:<40} grid {errors[0]:.3f}   energy {errors[1]:.3f}", flush=True)
    assert max(errors) <= 1, name
print("All cases are within the tolerance.")
