"""Compare two equal-power heater placements on the same normalized P1 plate."""
import csv
import math
import struct
import subprocess
from pathlib import Path

from test_cg import solve


def plate(nx, graded, center):
    material = "graded" if graded else "uniform"
    path = Path("build") / f"{material}_{nx}_{center}.csr"
    cmd = ["build/fem_solver", "-n", str(nx), "--export", str(path)]
    subprocess.run(cmd + (["--graded"] if graded else []), check=True)
    # Keep the assembled stiffness, replace the manufactured RHS with a
    # mass-lumped Gaussian heater. Interior nodes all have area h^2.
    sigma = 0.055
    weights = [math.exp(-((i/nx-center)**2 + (j/nx-0.5)**2) / (2*sigma**2))
               for j in range(1, nx) for i in range(1, nx)]
    n = len(weights)
    total = math.fsum(weights)
    with path.open("r+b") as f:
        f.seek(-8*n, 2)
        f.write(struct.pack(f"<{n}d", *(w/total for w in weights)))
    row = solve(path, tol=1e-9)
    field = struct.unpack(f"<{n}d", path.with_suffix(".bin").read_bytes())
    if min(field) < -1e-9 or max(field) <= 0:
        raise ValueError("Non-physical plate field")
    return dict(material=material, nx=nx, heater_x=center, peak=max(field),
                **{k: row[k] for k in ("n", "iters", "rel_residual", "tol", "status",
                                      "h2d_ms", "cg_ms", "d2h_ms", "verify_ms")})


def main():
    rows = [plate(nx, graded, x) for nx in (64, 128) for graded in (False, True)
            for x in (0.25, 0.75)]
    for i in (0, 4):
        if not math.isclose(rows[i]["peak"], rows[i+1]["peak"], rel_tol=1e-7):
            raise ValueError("Mirror symmetry failed on the uniform plate")
    for coarse, fine in zip(rows[:4], rows[4:]):
        if abs(coarse["peak"] / fine["peak"] - 1) > 0.01:
            raise ValueError("Peak drift exceeds 1% under mesh refinement")
    with Path("build/plate.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
