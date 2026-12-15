"""Two-dimensional distributions: the flow, early stopping with the copy rule, and diagnostics comparable across stages.

For three targets, fits ``lgt.LGT()`` with its defaults: 8 Gaussian stages, coarse to fine, and early stopping at the
last step that passes the copy rule. The animation shows, for each target, the data, fresh noise moving through the
fitted steps up to the selected one (interpolated between steps for display), and two diagnostics that, unlike the
transport objective, do not depend on the stage's kernel: the energy distance of fresh samples to held-out data
(convergence) and the nn-ratio recorded by fit() (copying: about 1 for new draws from the data, below 1 when samples
sit on training points). The figure shows, for each
target, the data, new samples at the selected step and at the last step of the schedule, and the two diagnostics.
Writes figures/toy_2d.gif; a few minutes on a laptop.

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


def interpolate(path, tau):
    """Positions at a fractional step ``tau`` along ``path`` (steps x points x 2), by Catmull-Rom splines."""
    k = min(int(tau), len(path) - 2)
    u = tau - k
    p0, p1, p2, p3 = (path[min(max(i, 0), len(path) - 1)] for i in (k - 1, k, k + 1, k + 2))
    return 0.5 * (2 * p1 + (p2 - p0) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u**2 + (3 * p1 - p0 - 3 * p2 + p3) * u**3)


def timeline(path, n_frames):
    """Fractional steps for the frames: half evenly in steps, half evenly in the distance that the particles travel."""
    moved = np.r_[0, np.cumsum([np.linalg.norm(b - a, axis=1).mean() for a, b in zip(path[:-1], path[1:])])]
    steps = np.arange(len(path))
    progress = 0.5 * steps / steps[-1] + 0.5 * moved / moved[-1]
    return np.interp(np.linspace(0, 1, n_frames), progress, steps)


if __name__ == "__main__":
    from PIL import Image

    TOYS = ["moons", "checkerboard", "ring"]
    blue, red, grey = "#123f73", "#c0004e", "0.55"
    N_SHOW, N_FRAMES, HOLD = 1000, 110, 25
    fig = plt.figure(figsize=(9.6, 2.75 * len(TOYS)), dpi=90, constrained_layout=True)
    grid = fig.add_gridspec(len(TOYS), 3, width_ratios=[1, 1, 1.75])
    rows = []
    for row, name in enumerate(TOYS):
        Y, Y_heldout = make_toy(name, 2000, seed=0), make_toy(name, 2000, seed=2)
        model = lgt.LGT()
        steps = list(model.fit_iter(Y, heldout=Y_heldout))      # every fitted step; model.steps_ keeps the first stop_
        H, k = model.history_, model.stop_
        Z = model.source_.sample(2000, seed=1)
        path, energy = [Z[:N_SHOW]], []
        for i, step in enumerate(steps):
            Z = step(Z)
            energy.append(lgt.energy_distance(Z, Y_heldout))
            if i < k:
                path.append(Z[:N_SHOW])

        lim = np.abs(Y).max() * 1.2
        axes = [fig.add_subplot(grid[row, col]) for col in range(2)]
        for ax in axes:
            ax.set(xlim=(-lim, lim), ylim=(-lim, lim), xticks=[], yticks=[], aspect="equal")
        axes[0].scatter(Y[:N_SHOW, 0], Y[:N_SHOW, 1], s=2, alpha=0.6, lw=0, color=red)
        axes[0].set_ylabel(name, fontsize=10)
        dots = axes[1].scatter(path[0][:, 0], path[0][:, 1], s=2, alpha=0.6, lw=0, color=blue)
        title = axes[1].set_title("", fontsize=9)
        if row == 0:
            axes[0].set_title("data", fontsize=9)

        # Diagnostics after every step: energy distance of fresh samples to held-out data, and the nn-ratio against
        # the threshold of the copy rule. Grey: stage boundaries; dashed: the selected step; moving: the animation.
        ax = fig.add_subplot(grid[row, 2])
        x = np.arange(1, len(H) + 1)
        e = 1e3 * np.array(energy)                              # unbiased, so it can dip below zero
        ax.plot(x, e, color=blue, lw=1.3)
        ax.set_ylim(min(0, e.min()) - 0.05 * e[9], 1.2 * e[9])  # the first steps run off the top
        ax.axhline(0, color="0.8", lw=0.8, zorder=0)
        ax.set_ylabel("energy distance to\nheld-out data (x 1e-3)", color=blue, fontsize=8)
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
        now = ax.axvline(0, color=blue, lw=2, alpha=0.35)
        for a in (ax, ax2):
            a.tick_params(labelsize=7)
        if row == 0:
            ax.set_title("after every step (fresh noise)", fontsize=9)
        rows.append(dict(path=np.array(path), times=timeline(np.array(path), N_FRAMES), dots=dots, title=title, now=now,
                         k=k))
        print(f"{name}: selected step {k} of {len(H)}; energy distance to held-out {energy[k - 1]:.4f} "
              f"(last step {energy[-1]:.4f}); nn-ratio {H[k - 1]['nn']:.2f} (last step {H[-1]['nn']:.2f}), "
              f"close copies {100 * H[k - 1]['close']:.0f}% (last step {100 * H[-1]['close']:.0f}%)", flush=True)

    frames = []
    for f in range(N_FRAMES):
        for r in rows:
            tau = r["times"][f]
            r["dots"].set_offsets(interpolate(r["path"], tau))
            r["title"].set_text(f"noise to step {r['k']}: step {tau:.0f}" if f < N_FRAMES - 1
                                else f"selected step {r['k']}")
            r["now"].set_xdata([tau, tau])
        fig.canvas.draw()
        frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    images = [Image.fromarray(a) for a in frames + [frames[-1]] * HOLD]
    palette = images[-1].quantize(colors=64, method=Image.Quantize.MEDIANCUT)
    images = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in images]
    out = os.path.join(HERE, "..", "figures", "toy_2d.gif")
    images[0].save(out, save_all=True, append_images=images[1:], duration=70, loop=0, optimize=False)
    print("wrote", os.path.normpath(out), f"({os.path.getsize(out) / 1e6:.1f} MB)")
