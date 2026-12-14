"""Handwritten digits (QMNIST) with representation schedules: the kernel changes along the flow.

Each schedule below is a list of stages, one representation (kernel) per stage, coarse to fine:

  coarse-to-fine   a Gaussian kernel on whole images, then patch kernels with shrinking patches (14, 10, 7 pixels)
  patches          a 5 x 5 patch kernel at every stage (169 overlapping patches)
  encoder          an encoder-based kernel at the coarse stage, then 14 x 14 and 7 x 7 patches, as in the README
                   (experimental; trains an autoencoder first, whose encoder defines the kernel while the particles
                   stay in pixel space)
  latent           not a schedule of kernels but a change of space: LGT on the codes of an autoencoder, decoded

Patch kernels evaluate one Gaussian per patch and landmark, so the pixel-space schedules are meant for a GPU
(``--device cuda``, needs CuPy). The latent route runs on a CPU in a few minutes.

    python examples/qmnist.py --device cuda                              # ten digits, coarse-to-fine
    python examples/qmnist.py --device cuda --digit 3 --schedule patches
    python examples/qmnist.py --device cuda --schedule encoder
    python examples/qmnist.py --schedule latent
    python examples/qmnist.py --digit 3 --schedule patches --n 3000 --landmarks 300    # a small CPU run

The data (the 60,000 training images of QMNIST, an MNIST-compatible set; Yadav and Bottou, 2019) are downloaded on
first use into examples/data/. Held-out images choose the stopping step (the copy rule of ``LGT.fit``) and other
held-out images check the samples afterwards. Writes figures/qmnist_<schedule>.png, with training images and uncurated
samples at the selected step, and prints the copy statistics of the samples (how close they are to training images,
compared with held-out images).
"""
import argparse
import gzip
import os
import sys
import time
import urllib.request

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import lgt                        # noqa: E402

URL = "https://raw.githubusercontent.com/facebookresearch/qmnist/master/"


def load_qmnist(digit=None):
    """QMNIST training images (float64 in [0, 1], one 28 x 28 image per row) and labels, downloaded once."""
    arrays = []
    for name in ("qmnist-train-images-idx3-ubyte.gz", "qmnist-train-labels-idx2-int.gz"):
        path = os.path.join(HERE, "data", name)
        if not os.path.exists(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            print(f"downloading {name}", flush=True)
            urllib.request.urlretrieve(URL + name, path + ".part")
            os.replace(path + ".part", path)
        with gzip.open(path, "rb") as fh:
            arrays.append(fh.read())
    n = int.from_bytes(arrays[0][4:8], "big")
    X = np.frombuffer(arrays[0], np.uint8, offset=16).reshape(n, 784).astype(np.float64) / 255.0
    y = np.frombuffer(arrays[1], ">i4", offset=12).reshape(n, -1)[:, 0]
    keep = np.flatnonzero(y == digit) if digit is not None else np.arange(n)
    return X[keep], y[keep]


def image_grid(X, rows=6, cols=8):
    """The first rows x cols images, tiled with a thin grey frame (for a reversed grey colour map)."""
    grid = np.full((rows, cols, 30, 30), 0.35)
    grid.reshape(-1, 30, 30)[:min(len(X), rows * cols), 1:-1, 1:-1] = np.clip(X[:rows * cols], 0, 1).reshape(-1, 28, 28)
    return grid.transpose(0, 2, 1, 3).reshape(rows * 30, cols * 30)


# The schedules: one Stage per stage. A kernel object reused across stages has its scales estimated once.
def coarse_to_fine():
    whole, p14, p10, p7 = lgt.GaussianKernel(), lgt.PatchKernel(14, 7), lgt.PatchKernel(10, 6), lgt.PatchKernel(7, 3)
    return [lgt.Stage(k) for k in (whole, p14, p14, p10, p7, p7, p7, p7)], dict(final_bandwidth=1.25, n_landmarks=2000)


def patches():
    p5 = lgt.PatchKernel(5, 2)
    return [lgt.Stage(p5) for _ in range(8)], dict(final_bandwidth=0.4, n_landmarks=500)


def encoder(ae):
    from lgt.latent import EncoderKernel
    enc, p14, p7 = EncoderKernel(ae), lgt.PatchKernel(14, 7), lgt.PatchKernel(7, 3)
    stages = [lgt.Stage(enc, steps=10), lgt.Stage(p14, steps=10), lgt.Stage(p7, steps=20)]   # as in the README
    return stages, dict(final_bandwidth=1.0, n_landmarks=1000)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--schedule", choices=("coarse-to-fine", "patches", "encoder", "latent"), default="coarse-to-fine")
    ap.add_argument("--digit", type=int, default=None, help="a single digit (default: all ten)")
    ap.add_argument("--n", type=int, default=None, help="training images (default 5,000 for one digit, 20,000 for ten)")
    ap.add_argument("--landmarks", type=int, default=None, help="landmarks per step (default: set by the schedule)")
    ap.add_argument("--device", default="cpu", help="cpu or cuda (for LGT; the autoencoder uses any GPU PyTorch sees)")
    args = ap.parse_args()

    X_all, _ = load_qmnist(args.digit)
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(X_all))
    n = args.n or (5000 if args.digit is not None else 20_000)
    rest = perm[n:n + 4000]                                       # images not used for training, split in two:
    X, X_val, X_eval = X_all[perm[:n]], X_all[rest[:len(rest) // 2]], X_all[rest[len(rest) // 2:]]
    # X_val chooses the stopping step (the copy rule, inside fit), X_eval evaluates the samples afterwards

    t = time.perf_counter()
    if args.schedule in ("encoder", "latent"):
        from lgt.latent import train_autoencoder
        ae = train_autoencoder(X, latent_dim=16, image_shape=(28, 28))
        print(f"autoencoder: {ae.epochs} epochs, {time.perf_counter() - t:.0f} s", flush=True)

    if args.schedule == "latent":
        model = lgt.LGT(n_landmarks=args.landmarks or 500, device=args.device).fit(ae.encode(X),
                                                                                    heldout=ae.encode(X_val))
        samples = ae.decode(model.sample(2000, seed=1))
    else:
        stages, options = {"coarse-to-fine": coarse_to_fine, "patches": patches,
                           "encoder": lambda: encoder(ae)}[args.schedule]()
        if args.landmarks:
            options["n_landmarks"] = args.landmarks
        model = lgt.LGT(stages=stages, device=args.device, verbose=True, **options).fit(X, heldout=X_val)
        samples = model.sample(2000, seed=1)
    print(f"{args.schedule}: fitted on {len(X)} images in {time.perf_counter() - t:.0f} s; the copy rule kept "
          f"{model.stop_} of {len(model.history_)} steps", flush=True)

    stats = lgt.CopyStatistics(X, X_eval)(samples)
    print(f"copy statistics of 2,000 samples against held-out evaluation images: nn-ratio {stats['nn']:.2f}, "
          f"close copies {100 * stats['close']:.1f}%, memorised {100 * stats['memorised']:.1f}% "
          f"(for fresh data: about 1.00, 5%, 0%)")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    label = f"LGT samples ({args.schedule}; step {model.stop_} of {len(model.history_)}, nn-ratio {stats['nn']:.2f})"
    for ax, (title, images) in zip(axes, [("Training images", X), (label, samples)]):
        ax.imshow(image_grid(images), cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    out = os.path.join(HERE, "..", "figures", f"qmnist_{args.schedule}.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print("wrote", os.path.normpath(out))
