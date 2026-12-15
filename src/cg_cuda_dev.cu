/* Conjugate gradient on the GPU, with the loop kept on the device.
 *
 * v1 of this file synchronised with the host three times per iteration (three dot products, each a
 * device->host copy). At 159k DOF that latency dominated: 0.44x of a 12-thread CPU.
 *
 * This version removes the round trips:
 *   - the two dots that are actually needed per iteration (p.Ap, r.r) are reduced on the device
 *   - alpha and beta are computed by a one-thread kernel, so nothing comes back to the host
 *   - the axpy/axpby kernels read the scalar from device memory instead of a kernel argument
 *   - the device freezes the first converged iterate, even between periodic host checks
 *
 * The maths is unchanged; the schedule is what changed.
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <climits>
#include <cuda_runtime.h>

#define CHECK(call)                                                            \
    do {                                                                       \
        cudaError_t e = (call);                                                \
        if (e != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } \
    } while (0)

typedef struct { int n, nnz; int *row_ptr, *col_idx; double *val, *b; } HostCsr;

static HostCsr load_csr(const char* path) {
    HostCsr h = {0, 0, NULL, NULL, NULL, NULL};
    FILE* f = fopen(path, "rb");
    if (!f) { perror(path); exit(2); }
    char magic[4];
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "CSR1", 4) != 0) { fprintf(stderr, "not CSR1\n"); exit(2); }
    if (fread(&h.n, 4, 1, f) != 1 || fread(&h.nnz, 4, 1, f) != 1) exit(2);
    if (h.n <= 0 || h.n > INT_MAX - 65536 || h.nnz <= 0) exit(2);
    h.row_ptr = (int*)malloc((size_t)(h.n + 1) * sizeof(int));
    h.col_idx = (int*)malloc((size_t)h.nnz * sizeof(int));
    h.val = (double*)malloc((size_t)h.nnz * sizeof(double));
    h.b = (double*)malloc((size_t)h.n * sizeof(double));
    if (!h.row_ptr || !h.col_idx || !h.val || !h.b) exit(2);
    if (fread(h.row_ptr, 4, (size_t)h.n + 1, f) != (size_t)h.n + 1) exit(2);
    if (fread(h.col_idx, 4, (size_t)h.nnz, f) != (size_t)h.nnz) exit(2);
    if (fread(h.val, 8, (size_t)h.nnz, f) != (size_t)h.nnz) exit(2);
    if (fread(h.b, 8, (size_t)h.n, f) != (size_t)h.n) exit(2);
    fclose(f);
    if (h.row_ptr[0] != 0 || h.row_ptr[h.n] != h.nnz) exit(2);
    for (int i = 0; i < h.n; ++i)
        if (h.row_ptr[i] > h.row_ptr[i+1] || !std::isfinite(h.b[i])) exit(2);
    for (int k = 0; k < h.nnz; ++k)
        if (h.col_idx[k] < 0 || h.col_idx[k] >= h.n || !std::isfinite(h.val[k])) exit(2);
    return h;
}

/* ---- kernels ---------------------------------------------------------- */

__global__ void k_spmv(int n, const int* row, const int* col, const double* val,
                       const double* x, double* y) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    double s = 0.0;
    for (int k = row[r]; k < row[r + 1]; ++k) s += val[k] * x[col[k]];
    y[r] = s;
}

__global__ void k_dot_partial(const double* a, const double* b, double* out, int n) {
    __shared__ double s[256];
    double acc = 0.0;
    const int tid = threadIdx.x;
    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += gridDim.x * blockDim.x) acc += a[i] * b[i];
    s[tid] = acc;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (tid < off) s[tid] += s[tid + off];
        __syncthreads();
    }
    if (tid == 0) out[blockIdx.x] = s[0];
}

/* finish a partial-sum array down to one scalar, on the device */
__global__ void k_reduce_finish(double* v, int count) {
    __shared__ double s[256];
    double acc = 0.0;
    for (int i = threadIdx.x; i < count; i += blockDim.x) acc += v[i];
    __syncthreads();
    s[threadIdx.x] = acc;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (threadIdx.x < off) s[threadIdx.x] += s[threadIdx.x + off];
        __syncthreads();
    }
    if (threadIdx.x == 0) v[0] = s[0];
}

enum Phase { ACTIVE, CANDIDATE, BREAKDOWN };
struct State {
    double rr, alpha, beta;
    int iters;
    Phase phase;
};

/* Only the active iterate may update x and r, even if an entire batch was queued. */
__global__ void k_update(double* x, double* r, const double* p, const double* ap,
                         const State* state, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && state->phase == ACTIVE) {
        x[i] += state->alpha * p[i];
        r[i] -= state->alpha * ap[i];
    }
}

/* y = beta*y + x, beta on the device */
__global__ void k_axpby_dev(double* y, const double* x, const State* state, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && state->phase == ACTIVE) y[i] = state->beta * y[i] + x[i];
}

/* alpha = rsold / pAp */
__global__ void k_alpha(State* s, const double* pAp) {
    if (s->phase != ACTIVE) return;
    if (!isfinite(*pAp) || *pAp <= 0 || !isfinite(s->rr) || s->rr <= 0) {
        s->phase = BREAKDOWN;
        return;
    }
    s->alpha = s->rr / *pAp;
    if (!isfinite(s->alpha)) s->phase = BREAKDOWN;
}

/* beta = rsnew / rsold; rsold <- rsnew */
__global__ void k_beta(State* s, const double* rsnew, double bnorm, double tol) {
    if (s->phase != ACTIVE) return;
    ++s->iters;
    const double old = s->rr;
    s->rr = *rsnew;
    if (!isfinite(s->rr) || s->rr < 0) s->phase = BREAKDOWN;
    else if (sqrt(s->rr) / bnorm <= tol) s->phase = CANDIDATE;
    else {
        s->beta = s->rr / old;
        if (!isfinite(s->beta)) s->phase = BREAKDOWN;
    }
}

__global__ void k_zero(double* v, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) v[i] = 0.0;
}

static int positive_int(const char* s) {
    char* end;
    const long value = strtol(s, &end, 10);
    if (*end || value < 1 || value > INT_MAX) {
        fprintf(stderr, "expected a positive integer, got %s\n", s);
        exit(2);
    }
    return (int)value;
}

using Clock = std::chrono::steady_clock;
static double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

int main(int argc, char** argv) {
    const char* path = argc > 1 ? argv[1] : "build/m400.csr";
    const int max_iters = argc > 2 ? positive_int(argv[2]) : 5000;
    char* end = nullptr;
    const double tol = argc > 3 ? strtod(argv[3], &end) : 1e-10;
    const int sync_every = argc > 4 ? positive_int(argv[4]) : 20;
    if ((end && *end) || !std::isfinite(tol) || tol <= 0 || tol >= 1 || argc > 6) {
        fprintf(stderr, "usage: cg_cuda_dev [path [max_iters [tol (0..1) [sync_every [solution.bin]]]]]\n");
        return 2;
    }

    HostCsr h = load_csr(path);
    const int n = h.n;
    const int block = 256;
    const int grid = (n + block - 1) / block;
    const int blocks = 256;

    int *d_row, *d_col;
    double *d_val, *d_b, *d_x, *d_r, *d_p, *d_ap, *d_part;
    State* d_state;
    CHECK(cudaMalloc(&d_row, (size_t)(n + 1) * sizeof(int)));
    CHECK(cudaMalloc(&d_col, (size_t)h.nnz * sizeof(int)));
    CHECK(cudaMalloc(&d_val, (size_t)h.nnz * sizeof(double)));
    CHECK(cudaMalloc(&d_b, (size_t)n * sizeof(double)));
    CHECK(cudaMalloc(&d_x, (size_t)n * sizeof(double)));
    CHECK(cudaMalloc(&d_r, (size_t)n * sizeof(double)));
    CHECK(cudaMalloc(&d_p, (size_t)n * sizeof(double)));
    CHECK(cudaMalloc(&d_ap, (size_t)n * sizeof(double)));
    CHECK(cudaMalloc(&d_part, (size_t)blocks * sizeof(double)));
    CHECK(cudaMalloc(&d_state, sizeof(State)));

    const auto upload = Clock::now();
    CHECK(cudaMemcpy(d_row, h.row_ptr, (size_t)(n + 1) * sizeof(int), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_col, h.col_idx, (size_t)h.nnz * sizeof(int), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_val, h.val, (size_t)h.nnz * sizeof(double), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_b, h.b, (size_t)n * sizeof(double), cudaMemcpyHostToDevice));

    CHECK(cudaDeviceSynchronize());
    const double h2d_ms = elapsed_ms(upload);
    const auto solve = Clock::now();
    double bnorm = 0.0;
    for (int i = 0; i < n; ++i) bnorm = std::hypot(bnorm, h.b[i]);

    State state = {0, 0, 0, 0, bnorm == 0 ? CANDIDATE : ACTIVE};
    k_zero<<<grid, block>>>(d_x, n);
    CHECK(cudaMemcpy(d_r, d_b, (size_t)n * sizeof(double), cudaMemcpyDeviceToDevice));
    CHECK(cudaMemcpy(d_p, d_b, (size_t)n * sizeof(double), cudaMemcpyDeviceToDevice));
    CHECK(cudaMemcpy(d_state, &state, sizeof(State), cudaMemcpyHostToDevice));
    k_dot_partial<<<blocks, block>>>(d_b, d_b, d_part, n);
    k_reduce_finish<<<1, 256>>>(d_part, blocks);
    CHECK(cudaMemcpy(&d_state->rr, d_part, sizeof(double), cudaMemcpyDeviceToDevice));

    for (int it = 0; it < max_iters && state.phase == ACTIVE; ++it) {
        k_spmv<<<grid, block>>>(n, d_row, d_col, d_val, d_p, d_ap);
        k_dot_partial<<<blocks, block>>>(d_p, d_ap, d_part, n);
        k_reduce_finish<<<1, 256>>>(d_part, blocks);
        k_alpha<<<1, 1>>>(d_state, d_part);
        k_update<<<grid, block>>>(d_x, d_r, d_p, d_ap, d_state, n);
        k_dot_partial<<<blocks, block>>>(d_r, d_r, d_part, n);
        k_reduce_finish<<<1, 256>>>(d_part, blocks);
        k_beta<<<1, 1>>>(d_state, d_part, bnorm, tol);
        k_axpby_dev<<<grid, block>>>(d_p, d_r, d_state, n);
        if ((it + 1) % sync_every == 0 || it + 1 == max_iters)
            CHECK(cudaMemcpy(&state, d_state, sizeof(State), cudaMemcpyDeviceToHost));
    }
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    const double cg_ms = elapsed_ms(solve);
    double* x = (double*)malloc((size_t)n * sizeof(double));
    if (!x) return 2;
    const auto download = Clock::now();
    CHECK(cudaMemcpy(x, d_x, (size_t)n * sizeof(double), cudaMemcpyDeviceToHost));
    const double d2h_ms = elapsed_ms(download);

    // Grade the returned vector against the original CSR, independent of the CG recurrence.
    const auto verify = Clock::now();
    double rnorm = 0.0, sum = 0.0;
    bool finite = std::isfinite(bnorm);
    for (int i = 0; i < n; ++i) {
        double s = 0.0;
        for (int k = h.row_ptr[i]; k < h.row_ptr[i + 1]; ++k) s += h.val[k] * x[h.col_idx[k]];
        rnorm = std::hypot(rnorm, h.b[i] - s);
        finite = finite && std::isfinite(x[i]);
        sum += x[i];
    }
    const double residual = bnorm == 0 ? rnorm : rnorm / bnorm;
    const double recursive = bnorm == 0 ? 0 : sqrt(state.rr) / bnorm;
    const double verify_ms = elapsed_ms(verify);
    const bool broken = !finite || !std::isfinite(residual) || !std::isfinite(recursive)
                     || state.phase == BREAKDOWN;
    const bool pass = !broken && residual <= tol;
    const char* status = broken ? "breakdown" : pass ? "converged"
                       : state.phase == ACTIVE ? "max_iters" : "residual_exceeded";
    printf("file,n,nnz,iters,cg_ms,ms_per_iter,rel_residual,sum_x,sync_every,"
           "h2d_ms,d2h_ms,verify_ms,recursive_residual,tol,status\n");
    putchar('"');
    for (const char* p = path; *p; ++p) {
        if (*p == '"') putchar('"');
        putchar(*p);
    }
    printf("\",%d,%d,%d,%.4f,%.6f,%.17g,%.12g,%d,%.4f,%.4f,%.4f,%.17g,%.17g,%s\n",
           n, h.nnz, state.iters, cg_ms, state.iters ? cg_ms / state.iters : 0,
           residual, sum, sync_every, h2d_ms, d2h_ms, verify_ms, recursive, tol, status);

    if (pass && argc == 6) {
        FILE* out = fopen(argv[5], "wb");
        if (!out || fwrite(x, sizeof(double), n, out) != (size_t)n || fclose(out)) {
            perror(argv[5]);
            return 2;
        }
    }
    free(x);
    free(h.row_ptr); free(h.col_idx); free(h.val); free(h.b);
    return pass ? 0 : 3;
}
