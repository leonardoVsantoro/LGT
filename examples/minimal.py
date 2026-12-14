"""LGT from scratch, in plain NumPy: a Gaussian kernel, Nystrom features and a ridge, at one fixed bandwidth.

This is the algorithm of the `lgt` package with everything optional stripped away (no line search, no GPU, no
chunking), to show what one step does. It is run twice: at one fixed bandwidth, and with a coarse-to-fine schedule of
bandwidths. Writes figures/minimal.png.

    python examples/minimal.py
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from toy_2d import make_toy       # noqa: E402  (the two-dimensional targets)

rng = np.random.default_rng(0)    # draws the landmarks


def gauss(X, L, sigma):
    """Kernel matrix k(x_i, l_j) = exp(-|x_i - l_j|^2 / 2 sigma^2)."""
    D2 = (X ** 2).sum(1)[:, None] + (L ** 2).sum(1)[None, :] - 2 * X @ L.T
    return np.exp(-np.maximum(D2, 0) / (2 * sigma ** 2))


def sqrtm(S):
    """Square root of a symmetric positive semi-definite matrix."""
    w, U = np.linalg.eigh(S)
    return (U * np.sqrt(np.maximum(w, 0))) @ U.T


def fit_step(X, Y, sigma, M=300, ridge=1e-3):
    """One LGT step: returns the velocity field b, a function that can be evaluated at any points."""
    # 1. Nystrom features: psi(x) = W^T k_L(x) on M landmarks drawn from the data, with W = K_LL^{-1/2}.
    L = Y[rng.choice(len(Y), M, replace=False)]
    lam, U = np.linalg.eigh(gauss(L, L, sigma))
    keep = lam > 1e-9 * lam.max()
    W = U[:, keep] / np.sqrt(lam[keep])
    PX, PY = gauss(X, L, sigma) @ W, gauss(Y, L, sigma) @ W        # lifted particles and data

    # 2. Gaussian lifts: mean and covariance of the lifted particles and data, plus a ridge on both covariances.
    mX, mY = PX.mean(0), PY.mean(0)
    SX, SY = np.cov(PX.T, bias=True), np.cov(PY.T, bias=True)
    gamma = 1e-6 + ridge * np.trace(SY)
    SX, SY = SX + gamma * np.eye(len(SX)), SY + gamma * np.eye(len(SY))

    # 3. Optimal transport between the lifts: the Bures map A solves A SX A = SY, and the feature velocity is
    #    v(psi) = (mY - mX) + (A - I)(psi - mX): where each lifted particle should move.
    R = sqrtm(SY)
    e, V = np.linalg.eigh(R @ SX @ R)
    B = R @ (V / np.sqrt(e)) @ V.T @ R - np.eye(len(SX))            # A - I

    # 4. Pull back to the data space (forward matching). For the Gaussian kernel the velocity of a point z is
    #    b(z) = sum_l alpha_l(z) k(z, l) (l - z), with weights alpha(z) = a0 + k_L(z) C that are affine in k_L(z).
    a0, C = ((mY - mX) - mX @ B) @ W.T, W @ B @ W.T

    def velocity(Z):
        K = gauss(Z, L, sigma)
        A = (a0 + K @ C) * K
        return A @ L - A.sum(1)[:, None] * Z

    return velocity


def fit(X, Y, bandwidths, steps_per_bandwidth):
    """Move the cloud X towards the data Y, storing every step; returns the stored steps."""
    steps = []
    for sigma in bandwidths:
        for _ in range(steps_per_bandwidth):
            b = fit_step(X, Y, sigma)
            V = b(X)
            tau = min(1.0, sigma / np.linalg.norm(V, axis=1).max())     # no particle moves by more than sigma
            X = X + tau * V
            steps.append((b, tau))
    return steps


def generate(steps, Z):
    """New samples: fresh noise pushed through the stored steps."""
    for b, tau in steps:
        Z = Z + tau * b(Z)
    return Z


if __name__ == "__main__":
    Y = make_toy("moons", 2000, seed=0)                                 # training data
    mean, cov = Y.mean(0), np.cov(Y.T)                                  # source: Gaussian fitted to the data
    X, Z0 = np.random.default_rng(1).multivariate_normal(mean, cov, size=(2, 2000))   # cloud to fit, fresh noise

    one = fit(X, Y, bandwidths=[0.25], steps_per_bandwidth=60)          # one fixed bandwidth
    c2f = fit(X, Y, bandwidths=np.geomspace(1.5, 0.1, 6), steps_per_bandwidth=10)   # coarse to fine

    panels = [("data", Y, "#c0004e"), ("fresh noise", Z0, "#123f73"),
              ("one bandwidth (60 steps)", generate(one, Z0), "#123f73"),
              ("coarse to fine (6 x 10 steps)", generate(c2f, Z0), "#123f73")]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.3))
    for ax, (title, P, col) in zip(axes, panels):
        ax.scatter(P[:, 0], P[:, 1], s=1.5, alpha=0.5, lw=0, color=col)
        ax.set(xlim=(-2.6, 2.6), ylim=(-2.2, 2.2), xticks=[], yticks=[], aspect="equal", title=title)
    fig.tight_layout()
    out = os.path.join(HERE, "..", "figures", "minimal.png")
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print("wrote", os.path.normpath(out))
