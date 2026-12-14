"""Draw figures/qmnist.png, the QMNIST figure of the README.

    python figures/make_figures.py SAMPLES

The figure shows samples from the runs of the paper, which are not part of this repository: SAMPLES is the file
samples_seed0_first120.npz of the paper's sources (the first 120 test-time samples of seed 0 of every method).
The overview figure of the README, figures/lgt_overview.jpg, is an image, not drawn by this script.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
STYLE = {"font.family": "serif", "mathtext.fontset": "cm", "font.size": 11, "savefig.dpi": 200}


def qmnist(samples, out, n=64):
    """Uncurated samples of the paper's pixel-space runs (seed 0): ten digits and the digit 3."""
    z = np.load(samples)
    panels = [("Ten digits: coarse-to-fine patch kernel", z["q10_patch"][:n]),
              (r"Digit 3: $5\times5$ patch kernel", z["d3_patch"][:n])]
    plt.rcParams.update(STYLE)
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.8))
    k = int(np.sqrt(n))
    for ax, (title, X) in zip(axes, panels):
        imgs = np.clip(X, 0, 1).reshape(k, k, 28, 28)
        grid = np.ones((k * 30 - 2, k * 30 - 2))
        for i in range(k):
            for j in range(k):
                grid[i * 30:i * 30 + 28, j * 30:j * 30 + 28] = 1 - imgs[i, j]
        ax.imshow(grid, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_axis_off()
    fig.tight_layout(w_pad=1.5)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.05)
    return fig


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("samples", help="the paper's sample file, samples_seed0_first120.npz")
    qmnist(ap.parse_args().samples, HERE / "qmnist.png")
