# 热源放在哪一侧？｜P1 FEM · OpenMP · CUDA CG

散热板有两个对称的安装位。如果导热系数从左向右增加，把同一个热源移到右侧能降低多少峰值温升？
我用 C 装配三角形有限元矩阵，在 GPU 上求解，再用原始矩阵独立验算。**在这个无量纲算例中，峰值从 0.07536 降到 0.01127，降低 85.0%。** 均匀材料对照组两侧均为 0.31258。

![同功率热源在梯度导热板两侧的温升场和中心线剖面](docs/plate.png)

[8 组实测数据](docs/plate.csv) · [热源与网格对照](scripts/plate.py) · [CUDA 迭代与验算](src/cg_cuda_dev.cu) · [失败回归](scripts/test_cg.py)

### 如何判断结果能不能用

- **场景对照**　单位方板四边温升固定为零。高斯热源宽度 σ = 0.055，离散总功率为 1。改变热源横坐标、材料分布和网格密度，保持其他条件不变。梯度材料取 `k(x) = 1 + 49x²`。该模型用于比较布局，未标定实际散热板温度。
- **数值验证**　把每边单元数从 64 加密到 128，四种布局的峰值变化都小于 0.18%。8 组解的重算相对残差都小于 `1e-9`。制造解另测空间收敛阶。
- **抓住假收敛**　[638,401 自由度的独立回归](docs/strict_800.csv)里，CG 递推残差为 `9.70e-11`，但把解代回方程得到 `2.26e-10`。我让求解器以重算值判分，拒绝这份要求 `1e-10` 精度的结果。设备端会锁住首个候选解，即使主机每 20 步才检查，单位阵也只更新一次。

```bash
make test                   # CPU, GCC + OpenMP
make test-gpu               # CUDA + Python 3, default sm_120
make plate                  # add NumPy + Matplotlib, writes build/plate.{csv,png}
```

### CUDA acceptance criteria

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

My COMSOL work on PEM water electrolysis motivated this standalone solver. I timed assembly,
SpMV, vector operations and host synchronization separately to decide what to optimize.

![2D P1 FEM Solver: L3-Resident vs DRAM-Bound Breakdown](docs/fem_breakdown.svg)

## What is inside

- **Unstructured CSR assembly from triangular P1 elements**: solves `-∇·(k(x)∇u) = f` on `[0,1]²`
  (`u = 0` on `∂Ω`) for both uniform (`k=1`) and graded conductivity (`--graded`, `k(x) = 1 + 49x²`,
  a 50× material contrast mimicking porous-layer conductivity gradients).
- **Three CPU modes over identical CSR sparsity**:
  - `serial` — single-threaded assembly + (P)CG (`tol = 1e-10`)
  - `omp_atomic` — OpenMP element loop protected by `#pragma omp atomic`
  - `omp_colored` — **8-color lock-free element batching** (zero shared vertices within any color,
    zero atomics, bit-identical CG convergence to `< 8.6e-15` of serial)
- **Jacobi preconditioned CG (`--precond`)**: cuts iterations by **2.96×** when conductivity varies 50×.
- **Two GPU CG implementations** over the exact CPU-assembled CSR (`--export`):
  - `src/spmv_cuda.cu`: `scalar` / `two_rows` / `warp` CSR SpMV kernels
  - `src/cg_cuda.cu` (v1): 3 host-synchronized dot products per iteration
  - `src/cg_cuda_dev.cu`: reductions and `alpha`/`beta` kept on device (positional `sync_every=20`)
- **Verification before timing**: `make test` checks `4.00×` `O(h²)` spatial convergence on both
  uniform and graded cases and asserts `||u_omp - u_serial||_∞ < 1e-8`.

## CPU Results (`i7-14650HX`, 6 physical cores / 12 threads, gcc 16.2.0)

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

### 3. When material conductivity varies 50× (`k(x) = 1 + 49x²`, `nx = 400`, 12 threads)

| solver | iterations | total (ms) | SpMV (ms) | L2 error |
| --- | --- | --- | --- | --- |
| Unpreconditioned CG (`--graded`) | 3,136 | 453.1 | 308.9 | `3.115e-06` |
| **Jacobi Preconditioned CG (`--graded --precond`)** | **1,061 (2.96× fewer)** | **167.7 (2.70× faster)** | **108.9** | `3.115e-06` |

## Historical GPU solve timings (`RTX 5070 Ti Laptop, sm_120, CUDA 13.5`)

These measurements predate the device stop guard and independent pass/fail check.
**2.91× refers only to the historical solve stage.** The 638k case exceeded the requested
`1e-10` residual tolerance. The table cannot establish an equal-accuracy or end-to-end speedup.

![CG solve time: host round trips vs device-resident loop](docs/gpu_cg.svg)

`fem_solver -n <nx> --export build/m<nx>.csr` writes the assembled CSR, and both GPU CG binaries solve
the exact same matrix:

| case | iters | CPU 12 threads | GPU v1 (`cg_cuda`, host syncs) | GPU v2 (`cg_cuda_dev`, device loop) | v2 vs CPU |
| --- | --- | --- | --- | --- | --- |
| nx=400, 159k DOF | 571 / 580 | 65 ms | 147 ms (**0.44×**) | **56 ms** | **1.15×** |
| nx=800, 638k DOF | 1098 / 1100 | 962 ms | 465 ms (2.07×) | **331 ms** | **2.91×** |

Historical checksums were `64844.557535290` at 159k and `259381.230124981` at 638k.
Relative residuals were `7.5e-11` and `2.2e-10`, respectively.

- **Why v1 lost at 159k DOF:** One SpMV takes ~19 µs; three host-synced dot products per iteration
  accounted for ~93% of step time. Keeping `alpha`/`beta` and reductions on device flipped 0.44× to 1.15×.
- **How often to check convergence (`sync_every`):** Checking every iteration takes 77 ms (`571` iters);
  every 20 takes **56 ms (`580` iters)**; every 50 overshoots to 600 iters (65 ms).
- **Burst vs sustained laptop GPU bandwidth:** SpMV runs at **392.9 GB/s** (matching measured device
  copy bandwidth 392.3 GB/s) over 30 reps, `354.4 GB/s` over 1,098 reps, and **`192.8 GB/s`** over 3,000 reps.

## Four takeaways for CAE engineering

1. **Measure before optimizing assembly:** At `nx=800` (12 threads), assembly is **1.1%** (`15.9 ms`)
   while SpMV (`77.9%`) + vector ops (`20.9%`) consume **98.8%**.
2. **8-color batching beats `#pragma omp atomic` by 21%–25% on assembly** with identical solver convergence.
3. **Crossing L3 exposes the exact DRAM wall from [cuda-omp-roofline](https://github.com/cccjj55/cuda-omp-roofline):**
   CPU SpMV drops from `157.8 GB/s` (in L3) to `56.8–61.9 GB/s` (DRAM, matching CPU `axpy` `58.35 GB/s`);
   GPU SpMV saturates at `392.9 GB/s` (matching GPU copy `392.3 GB/s`).
4. **Preconditioning reduces total SpMV calls:** Jacobi PCG drops
   a 50× conductivity-gradient solve from `453 ms → 168 ms` without touching a single kernel instruction.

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
