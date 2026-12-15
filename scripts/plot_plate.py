"""Plot both accepted CUDA fields on the same scale. Requires NumPy + Matplotlib."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from matplotlib.patches import Circle
import numpy as np


def main():
    bg, ink, dim = "#0e1829", "#f1f6ff", "#a5b8d3"
    colors = ["#ffc261", "#64dfe2"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": ink,
                         "xtick.color": dim, "ytick.color": dim, "axes.labelcolor": dim})
    fig = plt.figure(figsize=(13.6, 6.8), facecolor=bg)
    centers = (0.25, 0.75)
    fields = [np.pad(np.fromfile(Path("build") / f"graded_128_{x}.bin",
                                 dtype="<f8").reshape(127, 127), 1) for x in centers]
    peaks = [field.max() for field in fields]
    xs = np.linspace(0, 1, 129)
    norm = PowerNorm(0.5, 0, max(peaks))
    fig.text(0.034, .912, "Where should the heater go?", size=23, weight="bold")
    fig.text(0.035, .849, "Equal power   /   Fixed edge temperature   /   Conductivity increases from left to right", size=12, color=dim)
    fig.text(.963, .913, "P1 FEM    /    CUDA CG", ha="right", size=12, color=colors[1], weight="bold")
    profile = fig.add_axes([.683, .239, .28, .421], facecolor=bg)
    for i, (center, field, peak) in enumerate(zip(centers, fields, peaks)):
        left = .035 + i * .292
        label = "AB"[i]
        fig.text(left, .736, f"{label}    x = {center:.2f}", color=colors[i], weight="bold", size=13)
        fig.text(left+.25, .736, f"Peak  {peak:.4f}", ha="right", size=12)
        ax = fig.add_axes([left, .197, .25, .50])
        mesh = ax.pcolormesh(xs, xs, field, shading="gouraud", cmap="inferno", norm=norm)
        ax.contour(xs, xs, field, levels=np.geomspace(.001, .07, 8),
                   colors="white", linewidths=.6, alpha=.36)
        ax.add_patch(Circle((center, .5), .055, ec="white", lw=1.6, fill=False))
        ax.set_axis_off()
        profile.plot(xs, field[64], lw=2.5, color=colors[i])
        pos = field[64].argmax()
        profile.text(xs[pos]+.03, field[64, pos]+.002, label, color=colors[i], weight="bold", size=12)
    key = fig.colorbar(mesh, cax=fig.add_axes([.035, .125, .542, .021]), orientation="horizontal",
                       ticks=[0, .005, .015, .03, .05, .075])
    key.outline.set_visible(False)
    key.ax.tick_params(length=0, pad=5)
    fig.text(.035, .029, "Normalized temperature rise  (square-root scale)      /      White circle = heater radius 1σ", size=10, color=dim)
    fig.text(.683, .735, "Centerline at y = 0.50", size=13, weight="bold")
    profile.set(xlim=(0, 1), ylim=(0, .085), yticks=np.arange(0, .081, .02),
                xticks=np.linspace(0, 1, 5))
    profile.spines[:].set_visible(False)
    profile.grid(color="#36445c", lw=.7)
    profile.tick_params(length=0, pad=7)
    profile.set_axisbelow(True)
    fig.text(.683, .095, f"{1-peaks[1]/peaks[0]:.1%} lower peak in B", size=16, color=colors[1], weight="bold")
    fig.text(.683, .034, "16,129 DOFs   /   True relative residual ≤ 10⁻⁹", color=dim, size=10)
    fig.savefig("build/plate.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
