# 2D heat diffusion with OpenMP and CUDA

A C solver assembles linear triangular finite elements and solves the resulting sparse system with conjugate gradients on the CPU or GPU. On a plate with graded conductivity, moving the same heat source from x = 0.25 to x = 0.75 reduced the simulated peak temperature rise by **85.0%**, from 0.07536 to 0.01127. The uniform plate reached 0.31258 at either position.

![Temperature rise fields and centerline profiles for equal-power sources on opposite sides of a graded plate](docs/plate.png)

[Eight runs](docs/plate.csv) · [Plate experiment](scripts/plate.py) · [CUDA solver](src/cg_cuda_dev.cu) · [Regression tests](scripts/test_cg.py) · [Build and run](#build-and-run)

## Heat source placement

The dimensionless model fixes the temperature rise to zero on all four edges of a unit square. Each Gaussian heat source has width σ = 0.055 and a discrete total power of one. The comparison varies only the source position, conductivity and mesh density. The graded plate uses `k(x) = 1 + 49x²`. The values describe relative placement effects without calibration to a physical plate.

Refining the mesh from 64 to 128 cells per side changed the peak by less than 0.18% in all four layouts. Recomputed relative residuals stayed below `1e-9` in all eight runs. A separate manufactured solution tests spatial convergence.

```bash
make test                   # CPU, GCC and OpenMP
make test-gpu               # CUDA and Python 3, defaults to sm_120
make plate                  # NumPy and Matplotlib, writes build/plate.{csv,png}
```

## CUDA acceptance criteria

The solver recomputes the residual with the original matrix before accepting a solution. In a [638,401-DOF regression](docs/strict_800.csv), the recursive residual reached `9.70e-11`. The recomputed result was `2.26e-10`, so the solve failed the requested `1e-10` tolerance. The device freezes the first candidate pending verification. An identity system therefore takes one update even if the host polls every 20 steps.

The device-loop binary takes `cg_cuda_dev input.csr max_iters tol sync_every [solution.bin]`.
Only accepted solutions write a new binary field (native FP64, interior nodes in row order).
The CSV separates transfer, solve and CPU verification times. Solve time includes setup of the initial
residual and periodic device status reads. Timings exclude disk I/O, assembly, context startup and allocation.
The plate CSV records single runs on an RTX 5070 Ti Laptop GPU under WSL2, CUDA 13.5.

| CSV status | Exit | Interpretation |
| --- | --- | --- |
| `converged` | 0 | Recomputed `‖b−Ax‖₂ / ‖b‖₂ ≤ tol`. Zero RHS uses the absolute norm and zero iterations. |
| `max_iters` | 3 | Iteration budget exhausted above tolerance. |
| `residual_exceeded` | 3 | Recursive test passed but independent verification failed. |
| `breakdown` | 3 | Nonpositive curvature or invalid numerical state. |

For the strict case, run `./build/fem_solver -n 800 --export build/m800.csr` followed by
`./build/cg_cuda_dev build/m800.csr 5000 1e-10 20`. The recorded run exits 3. Floating-point
results near tolerance can vary by compiler and hardware. `make cg-both` explicitly uses `1e-8`
for a separate comparison of both implementations. The standalone solver still defaults to `1e-10`.

## Solver design

The solver times assembly, sparse matrix-vector multiplication (SpMV), vector operations and host synchronization separately.

![FEM runtime breakdown for cache-resident and DRAM-bound meshes](docs/fem_breakdown.svg)

### Discretization and assembly

Linear P1 triangles discretize `-∇·(k(x)∇u) = f` on `[0,1]²` with `u = 0` on the boundary. Uniform conductivity uses `k = 1`. The `--graded` profile spans a 50× contrast, motivated by gradients in porous layers.

| CPU mode | Assembly on the same CSR sparsity pattern |
| --- | --- |
| `serial` | Single-threaded assembly and CG or PCG with default tolerance `1e-10` |
| `omp_atomic` | OpenMP element loop with `#pragma omp atomic` updates |
| `omp_colored` | Eight batches of elements with no shared vertices within a batch. Updates need no locks or atomics. The recorded solution differed from serial by less than `8.6e-15`. |

Jacobi preconditioning (`--precond`) reduced the graded case from 3,136 iterations to 1,061. The CPU test checks a 4.00× error reduction under refinement, consistent with second-order convergence for both materials, and requires `||u_omp - u_serial||_∞ < 1e-8`.

### CUDA kernels

Both GPU solvers consume the same CPU-assembled CSR matrix via `--export`.

| Implementation | Operation |
| --- | --- |
| [SpMV](src/spmv_cuda.cu) | Scalar, two-row and warp CSR kernels (`scalar`, `two_rows`, `warp`) |
| [Host loop](src/cg_cuda.cu) | Three host-synchronized dot products per iteration |
| [Device loop](src/cg_cuda_dev.cu) | Device-side reductions, `alpha` and `beta` with a configurable polling interval (`sync_every=20`) |

## CPU results (`i7-14650HX`, 6 physical cores / 12 threads, gcc 16.2.0)

Effective CSR SpMV bandwidth uses compulsory traffic `(12·nnz + 16·dof)` bytes per iteration.

### 1. Cache-resident mesh (`nx = 400`, `159,201` DOFs, `1,111,217` NNZ, ~16 MB, 571 CG iters, `L2 = 2.614e-6`)

| mode | threads | total (ms) | speedup | assembly (ms) | SpMV (ms) | vec ops (ms) | SpMV BW |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `serial` | 1 | 486.0 | 1.00× | 17.67 | 333.3 | 134.3 | 27.2 GB/s |
| `omp_colored` | 2 | 240.2 | 2.02× | 10.30 | 168.6 | 60.7 | 53.8 GB/s |
| `omp_colored` | 4 | 127.4 | 3.82× | 7.02 | 87.8 | 31.9 | 103.2 GB/s |
| `omp_colored` | 6 | 131.5 | 3.70× | 5.89 | 96.0 | 29.1 | 94.4 GB/s |
| `omp_atomic` | 12 | 85.1 | 5.71× | 5.19 | 58.9 | 20.4 | 154.0 GB/s |
| `omp_colored` | 12 | **82.2** | **5.92×** | **3.89 (4.55×)** | **57.5** | **20.2** | **157.8 GB/s** |

### 2. DRAM-bound mesh (`nx = 800`, `638,401` DOFs, `4,462,417` NNZ, ~64 MB past L3, 1,098 CG iters, `L2 = 6.535e-7`)

| mode | threads | total (s) | speedup | assembly (ms) | SpMV (s) | vec ops (s) | SpMV BW |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `serial` | 1 | 4.729 | 1.00× | 66.54 | 3.173 | 1.486 | 22.1 GB/s |
| `omp_colored` | 2 | 2.699 | 1.75× | 39.73 | 1.851 | 0.806 | 37.8 GB/s |
| `omp_colored` | 4 | 1.666 | 2.84× | 24.69 | 1.232 | 0.408 | 56.8 GB/s |
| `omp_colored` | 6 | 1.657 | 2.85× | 18.02 | 1.250 | 0.388 | 56.0 GB/s |
| `omp_atomic` | 12 | 1.475 | 3.21× | 20.05 | 1.148 | 0.306 | 61.0 GB/s |
| `omp_colored` | 12 | **1.452** | **3.26×** | **15.92 (4.18×)** | **1.132** | **0.303** | **61.9 GB/s** |

### 3. Graded conductivity (`k(x) = 1 + 49x²`, `nx = 400`, 12 threads)

| solver | iterations | total (ms) | SpMV (ms) | L2 error |
| --- | --- | --- | --- | --- |
| Unpreconditioned CG (`--graded`) | 3,136 | 453.1 | 308.9 | `3.115e-06` |
| **Jacobi Preconditioned CG (`--graded --precond`)** | **1,061 (2.96× fewer)** | **167.7 (2.70× faster)** | **108.9** | `3.115e-06` |

## Historical GPU solve timings (`RTX 5070 Ti Laptop, sm_120, CUDA 13.5`)

These measurements predate the device stop guard and independent pass/fail check.
**2.91× refers only to the historical solve stage.** The 638k case exceeded the requested
`1e-10` residual tolerance. The table cannot establish an equal-accuracy or end-to-end speedup.

![CG solve times for host synchronization and the device loop](docs/gpu_cg.svg)

`fem_solver -n <nx> --export build/m<nx>.csr` writes the assembled CSR, and both GPU CG binaries solve
the same matrix.

| case | iters | CPU 12 threads | GPU v1 (`cg_cuda`, host syncs) | GPU v2 (`cg_cuda_dev`, device loop) | v2 vs CPU |
| --- | --- | --- | --- | --- | --- |
| nx=400, 159k DOF | 571 / 580 | 65 ms | 147 ms (**0.44×**) | **56 ms** | **1.15×** |
| nx=800, 638k DOF | 1098 / 1100 | 962 ms | 465 ms (2.07×) | **331 ms** | **2.91×** |

Historical checksums were `64844.557535290` at 159k and `259381.230124981` at 638k.
Relative residuals were `7.5e-11` and `2.2e-10`, respectively.

### Synchronization and bandwidth

At 159k DOF, each SpMV took about 19 µs. The three host-synchronized dot products accounted for about 93% of each iteration. Keeping the reductions and scalars on the GPU improved the ratio to the CPU solve from 0.44× to 1.15×.

| Host polling interval | Iterations | Solve time |
| ---: | ---: | ---: |
| 1 | 571 | 77 ms |
| 20 | 580 | 56 ms |
| 50 | 600 | 65 ms |

GPU SpMV reached 392.9 GB/s over 30 repetitions, close to the measured copy bandwidth of 392.3 GB/s. Sustained throughput fell to 354.4 GB/s over 1,098 repetitions and 192.8 GB/s over 3,000 repetitions.

## CPU runtime breakdown

At `nx=800` with 12 threads, assembly took 15.9 ms (1.1%). SpMV and vector operations together accounted for 98.8% of total time (77.9% and 20.9%). Eight-color assembly cut assembly time by 21–25% compared with atomic updates and preserved solver convergence. For graded conductivity, Jacobi preconditioning cut the total from 453 ms to 168 ms by reducing the number of SpMV calls.

CPU SpMV bandwidth fell from 157.8 GB/s with a cache-resident matrix to 56.8–61.9 GB/s beyond L3. The [AXPY benchmark](https://github.com/cccjj55/cuda-omp-roofline) measured 58.35 GB/s on the same CPU.

## Build and run

```bash
make build
make test                                              # uniform + graded O(h^2) convergence checks
mkdir -p results
./build/fem_solver -n 400 -r 5 --csv > results/fem_400.csv
./build/fem_solver -n 400 -r 3 --graded --precond      # heterogeneous diffusivity + Jacobi PCG
make gpu-bench                                         # CUDA SpMV kernels on exported CSR
make cg-both                                           # runs both GPU v1 (cg_cuda) and v2 (cg_cuda_dev)
```

## License

MIT
