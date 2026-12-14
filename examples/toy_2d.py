"""Two-dimensional distributions: the flow, early stopping with the copy rule, and diagnostics comparable across stages.

For three targets, fits ``lgt.LGT`` with its default schedule (8 Gaussian stages, coarse to fine) and early stopping,
scored by the energy distance. After every step, fit() pushes fresh noise through the flow and records two diagnostics
that, unlike the transport objective, do not depend on the stage's kernel: the energy distance to held-out data
(convergence) and the nn-ratio (copying: about 1 for new draws from the data, below 1 when samples sit on training
points). The model keeps the steps up to the best-scoring step that passes the copy rule. The figure shows, for each
target, the data, new samples at the selected step and at the last step of the schedule, and the two diagnostics.
Writes figures/toy_2d.png; a few minutes on a laptop.

    python examples/toy_2d.py
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import lgt                        # noqa: E402


def make_toy(name, n, seed=0):
    """``n`` points from one of the 2-D targets 'moons', 'checkerboard', 'ring' (eight Gaussians) or 'spiral'."""
    rng = np.random.default_rng(seed)
    if name == "moons":
        t, upper = rng.uniform(0, np.pi, n), rng.integers(0, 2, n) == 0
        X = np.stack([np.where(upper, np.cos(t), 1 - np.cos(t)), np.where(upper, np.sin(t), 0.5 - np.sin(t))], 1)
        return 1.5 * (X + 0.08 * rng.standard_normal((n, 2)) - [0.5, 0.25])
    if name == "checkerboard":
        x1 = rng.uniform(-2, 2, n)
        x2 = rng.uniform(0, 1, n) + 2 * rng.integers(0, 2, n) - 2 + np.floor(x1) % 2
        return np.stack([x1, x2], 1)
    if name == "ring":
        angle = 2 * np.pi * rng.integers(0, 8, n) / 8
        return 2 * np.stack([np.cos(angle), np.sin(angle)], 1) + 0.15 * rng.standard_normal((n, 2))
    if name == "spiral":
        t = 3 * np.pi * np.sqrt(rng.uniform(0, 1, n))
        return np.stack([t * np.cos(t), t * np.sin(t)], 1) / 3 + 0.1 * rng.standard_normal((n, 2))
    raise ValueError(f"unknown toy {name!r}")


if __name__ == "__main__":
    TOYS = ["moons", "checkerboard", "spiral"]
    blue, red, grey = "#123f73", "#c0004e", "0.55"
    fig = plt.figure(figsize=(13.5, 3.1 * len(TOYS)), constrained_layout=True)
    grid = fig.add_gridspec(len(TOYS), 4, width_ratios=[1, 1, 1, 1.75])
    for row, name in enumerate(TOYS):
        Y, Y_heldout = make_toy(name, 2000, seed=0), make_toy(name, 2000, seed=2)
        model = lgt.LGT(score=lgt.energy_distance)              # recorded at every step; selects the step
        steps = list(model.fit_iter(Y, heldout=Y_heldout))      # every fitted step; model.steps_ keeps the first stop_
        H, k = model.history_, model.stop_
        Z0 = model.source_.sample(2000, seed=1)
        Z_sel, Z_end = model.transport(Z0), Z0
        for step in steps:
            Z_end = step(Z_end)

        lim = np.abs(Y).max() * 1.2
        for col, (title, P, colour) in enumerate([
                ("data", Y, red),
                (f"selected step {k} (nn-ratio {H[k - 1]['nn']:.2f})", Z_sel, blue),
                (f"last step {len(H)} (nn-ratio {H[-1]['nn']:.2f})", Z_end, blue)]):
            ax = fig.add_subplot(grid[row, col])
            ax.scatter(P[:, 0], P[:, 1], s=1.2, alpha=0.5, lw=0, color=colour)
            ax.set(xlim=(-lim, lim), ylim=(-lim, lim), xticks=[], yticks=[], aspect="equal")
            ax.set_title(title, fontsize=9)
            if col == 0:
                ax.set_ylabel(name, fontsize=10)

        # Diagnostics after every step: energy distance of the probe to held-out data, and its nn-ratio against the
        # threshold of the copy rule. Grey: stage boundaries; dashed: the selected step.
        ax = fig.add_subplot(grid[row, 3])
        x = np.arange(1, len(H) + 1)
        ax.plot(x, [h["score"] for h in H], color=blue, lw=1.3)
        ax.set_yscale("log")
        ax.set_ylabel("energy distance to held-out", color=blue, fontsize=8)
        ax.set_xlabel("step", fontsize=8)
        ax2 = ax.twinx()
        ax2.plot(x, [h["nn"] for h in H], color=red, lw=1.3)
        ax2.axhline(model.copy_rule[0], color=red, ls=":", lw=1)
        ax2.set_ylim(0, 1.6)
        ax2.set_ylabel("nn-ratio", color=red, fontsize=8)
        bounds = np.cumsum([sum(h["stage"] == j for h in H) for j in range(len(model.schedule_))])[:-1]
        for b in bounds:
            ax.axvline(b + 0.5, color="0.9", lw=0.8, zorder=0)
        ax.axvline(k, color=grey, ls="--", lw=1)
        for a in (ax, ax2):
            a.tick_params(labelsize=7)
        if row == 0:
            ax.set_title("after every step (fresh noise)", fontsize=9)
        print(f"{name}: selected step {k} of {len(H)}; energy distance to held-out {H[k - 1]['score']:.4f} "
              f"(last step {H[-1]['score']:.4f}); nn-ratio {H[k - 1]['nn']:.2f} (last step {H[-1]['nn']:.2f}), "
              f"close copies {100 * H[k - 1]['close']:.0f}% (last step {100 * H[-1]['close']:.0f}%)", flush=True)

    out = os.path.join(HERE, "..", "figures", "toy_2d.png")
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print("wrote", os.path.normpath(out))
