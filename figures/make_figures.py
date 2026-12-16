"""Draw the QMNIST figures of the README.

    python figures/make_figures.py --qmnist SAMPLES     # figures/qmnist.png
    python figures/make_figures.py --digits             # figures/digits.gif (about 15 minutes on a laptop CPU)

figures/qmnist.png shows samples from the runs of the paper, which are not part of this repository: SAMPLES is the file
samples_seed0_first120.npz of the paper's sources (the first 120 test-time samples of seed 0 of every method).
figures/digits.gif fits the coarse-to-fine patch kernel of examples/qmnist.py to 6,000 QMNIST images (with 600
landmarks) and shows the flow of ten new samples, one at a time; two malformed ones are left out. The overview figure
of the README, figures/lgt_overview.jpg, is an image, not drawn by this script.
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "examples"))
STYLE = {"font.family": "serif", "mathtext.fontset": "cm", "font.size": 11, "savefig.dpi": 200}


def qmnist(samples, out, n=64):
    """Uncurated samples of the paper's runs on the ten digits (seed 0): in pixel space and on autoencoder codes."""
    z = np.load(samples)
    panels = [("Pixel space: coarse-to-fine patch kernel", z["q10_patch"][:n]),
              ("Autoencoder codes: Gaussian kernel", z["q10_codes"][:n])]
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


def digits(out, shown=(0, 1, 2, 3, 5, 7, 8, 9), frames=48, scale=8):
    """Fit LGT to QMNIST in pixel space and animate the flow of new samples, one digit after another."""
    from PIL import Image, ImageDraw
    from qmnist import coarse_to_fine, load_qmnist
    from toy_2d import interpolate, timeline

    import lgt

    X, _ = load_qmnist(None)
    perm = np.random.default_rng(0).permutation(len(X))
    stages, options = coarse_to_fine()
    options["n_landmarks"] = 600
    model = lgt.LGT(stages=stages, n_probe=500, **options).fit(X[perm[:6000]], heldout=X[perm[6000:7000]])
    Z = model.source_.sample(10, seed=3)
    path = [Z]
    for step in model.steps_:
        Z = step(Z)
        path.append(Z)
    path = np.array(path)                                   # steps x samples x 784
    navy, size = np.array([31, 78, 156]) / 255, 28 * scale
    images, durations = [], []
    for i in shown:
        p = path[:, i:i + 1]
        for tau in timeline(p, frames):                     # smooth, and slower where the image changes most
            x = np.clip(interpolate(p, tau)[0], 0, 1).reshape(28, 28, 1)
            im = Image.fromarray((255 * (1 - x + x * navy)).astype(np.uint8)).resize((size, size), Image.LANCZOS)
            canvas = Image.new("RGB", (size, size + 22), "white")
            canvas.paste(im, (0, 0))
            ImageDraw.Draw(canvas).rectangle([0, size + 8, int((size - 1) * tau / (len(p) - 1)), size + 12],
                                             fill=(31, 78, 156))   # progress through the steps
            images.append(canvas)
            durations.append(60)
        durations[-1] = 900                                 # hold each finished digit
    palette = images[-1].quantize(colors=48, method=Image.Quantize.MEDIANCUT)
    images = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in images]
    images[0].save(out, save_all=True, append_images=images[1:], duration=durations, loop=0, optimize=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--qmnist", metavar="SAMPLES", help="the paper's sample file, samples_seed0_first120.npz")
    ap.add_argument("--digits", action="store_true", help="fit LGT to QMNIST and draw figures/digits.gif")
    args = ap.parse_args()
    if args.qmnist:
        qmnist(args.qmnist, HERE / "qmnist.png")
    if args.digits:
        digits(HERE / "digits.gif")
