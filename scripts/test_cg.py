"""GPU regressions against tiny, hand-checkable CSR systems. Python stdlib only."""
import csv
import math
import struct
import subprocess
import tempfile
from pathlib import Path


def diagonal(path, diag, rhs):
    n = len(diag)
    path.write_bytes(struct.pack(f"<4sii{n+1}i{n}i{2*n}d", b"CSR1", n, n,
                                 *range(n+1), *range(n), *diag, *rhs))


def solve(path, limit=5000, tol=1e-10, sync=20, status="converged"):
    field = path.with_suffix(".bin")
    field.unlink(missing_ok=True)
    cmd = ["build/cg_cuda_dev", str(path), str(limit), str(tol), str(sync), str(field)]
    run = subprocess.run(cmd, text=True, capture_output=True, timeout=60)
    ok = status == "converged"
    if run.returncode != (0 if ok else 3):
        raise RuntimeError(f"{cmd}: return {run.returncode}\n{run.stdout}\n{run.stderr}")
    row, = csv.DictReader(run.stdout.splitlines())
    assert row["status"] == status and field.exists() == ok, row
    assert all(math.isfinite(float(row[k])) and float(row[k]) >= 0
               for k in ("cg_ms", "ms_per_iter", "h2d_ms", "d2h_ms", "verify_ms")), row
    assert (float(row["rel_residual"]) <= tol) == ok, row
    print(path.name, row["status"], row["iters"], row["rel_residual"])
    return row


def main():
    with tempfile.TemporaryDirectory(dir="build") as tmp:
        base = Path(tmp)
        for sync in (1, 20, 50):
            for name, rhs in [("identity", [3, -4]), ("zero", [0, 0])]:
                path = base / f"{name},{sync}.csr"
                diagonal(path, [1, 1], rhs)
                row = solve(path, sync=sync)
                assert int(row["iters"]) == int(any(rhs)), row
                assert struct.unpack("<2d", path.with_suffix(".bin").read_bytes()) == tuple(rhs)

        path = base / "limited.csr"
        diagonal(path, [1, 3], [1, 1])
        row = solve(path, limit=1, status="max_iters")
        assert int(row["iters"]) == 1 and math.isclose(float(row["rel_residual"]), 0.5)
        path = base / "negative_curvature.csr"
        diagonal(path, [-1], [1])
        assert solve(path, status="breakdown")["iters"] == "0"

        # 1/49 rounded to binary64 cannot satisfy this residual threshold.
        path = base / "roundoff.csr"
        diagonal(path, [49], [1])
        row = solve(path, tol=1e-20, status="residual_exceeded")
        assert float(row["recursive_residual"]) <= 1e-20 < float(row["rel_residual"])
        for args in (["0"], ["1", "nan"], ["1", "1e-6", "0"]):
            assert subprocess.run(["build/cg_cuda_dev", str(path), *args],
                                  capture_output=True).returncode == 2
        for graded in (False, True):
            path = base / f"p1_{int(graded)}.csr"
            subprocess.run(["build/fem_solver", "-n", "64", "--export", str(path)]
                           + (["--graded"] if graded else []), check=True)
            solve(path)
            values = struct.unpack(f"<{63**2}d", path.with_suffix(".bin").read_bytes())
            errors = [v - math.sin(math.pi * (i % 63 + 1) / 64)
                      * math.sin(math.pi * (i // 63 + 1) / 64) for i, v in enumerate(values)]
            rms = math.sqrt(sum(e*e for e in errors) / len(errors))
            assert rms < 1.5e-4, rms


if __name__ == "__main__":
    main()
