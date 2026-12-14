"""Distances, bandwidth heuristics, two-sample scores (sliced Wasserstein, energy distance) and copy statistics."""
import numpy as np

from .backend import array_module


def sqdist(X, Y, y2=None):
    """Squared Euclidean distances between the rows of ``X`` (n x d) and ``Y`` (m x d), as an n x m array.

    ``y2`` optionally holds the precomputed squared norms of the rows of ``Y``. Small negative values produced by
    cancellation are clipped to zero.
    """
    xp = array_module(X, Y)
    x2 = (X * X).sum(1)[:, None]
    y2 = (Y * Y).sum(1)[None, :] if y2 is None else y2[None, :]
    return xp.maximum(x2 + y2 - 2.0 * X @ Y.T, 0.0)


def median_distance(Y, n=2000, seed=0):
    """Median distance between two points of ``Y``, estimated on a subsample of ``n`` points.

    This is the scale at which a Gaussian kernel sees the global shape of the data, and the default first (coarsest)
    bandwidth of LGT.
    """
    Y = np.asarray(Y, dtype=float)
    rng = np.random.default_rng(seed)
    A = Y[rng.choice(len(Y), size=min(n, len(Y)), replace=False)]
    D = np.sqrt(sqdist(A, A))
    return float(np.median(D[np.triu_indices_from(D, 1)]))


def median_nn_distance(Y, n=4000, seed=0):
    """Median distance from a point of ``Y`` to its nearest neighbour, estimated on a subsample of ``n`` points.

    This is the scale of the individual data points, and the reference for the last (finest) bandwidth of LGT.
    """
    Y = np.asarray(Y, dtype=float)
    rng = np.random.default_rng(seed)
    A = Y[rng.choice(len(Y), size=min(n, len(Y)), replace=False)]
    D = sqdist(A, A)
    np.fill_diagonal(D, np.inf)
    return float(np.median(np.sqrt(D.min(1))))


def geometric(first, last, n):
    """``n`` values from ``first`` to ``last``, geometrically spaced (a coarse-to-fine bandwidth schedule)."""
    return first * (last / first) ** (np.arange(n) / max(n - 1, 1))


def sliced_wasserstein(X, Y, n_projections=200, n_quantiles=1000, seed=0):
    r"""Sliced 2-Wasserstein distance between the empirical laws of the rows of ``X`` and ``Y``.

    .. math::  SW_2(P, Q) = \Big(\mathbb E_\theta\, W_2^2(\theta_\# P, \theta_\# Q)\Big)^{1/2},

    with :math:`\theta` uniform on the unit sphere, estimated with ``n_projections`` random directions. Each
    one-dimensional distance compares the quantile functions of the projections at ``n_quantiles`` levels, so the two
    samples may have different sizes. Positive even for two samples of the same law (it then measures sampling noise),
    so it is best read against the value between two independent samples of the data.
    """
    X, Y = np.asarray(X, dtype=float), np.asarray(Y, dtype=float)
    theta = np.random.default_rng(seed).standard_normal((X.shape[1], n_projections))
    theta /= np.linalg.norm(theta, axis=0)
    levels = (np.arange(n_quantiles) + 0.5) / n_quantiles

    def quantiles(P):                               # linear interpolation between order statistics, column-wise
        P = np.sort(P, axis=0)
        pos = levels * (len(P) - 1)
        lo = np.minimum(pos.astype(int), len(P) - 2) if len(P) > 1 else np.zeros(len(pos), int)
        frac = (pos - lo)[:, None]
        return P[lo] if len(P) == 1 else P[lo] * (1 - frac) + P[lo + 1] * frac

    qx, qy = quantiles(X @ theta), quantiles(Y @ theta)
    return float(np.sqrt(((qx - qy) ** 2).mean()))


def energy_distance(X, Y, chunk=2000):
    """Unbiased estimate of the energy distance between the laws of the rows of ``X`` and ``Y``.

    ``2 E|X - Y| - E|X - X'| - E|Y - Y'|``, with U-statistics within each sample: zero in expectation when the two
    samples come from the same law, and a convenient quality score for low-dimensional data.
    """
    xp = array_module(X, Y)

    def total(A, B):
        return sum(float(xp.sqrt(sqdist(A[i:i + chunk], B)).sum()) for i in range(0, len(A), chunk))

    n, m = len(X), len(Y)
    return 2 * total(X, Y) / (n * m) - total(X, X) / (n * (n - 1)) - total(Y, Y) / (m * (m - 1))


class CopyStatistics:
    """How close samples are to the training points, compared with held-out data (the copy rule of the paper).

    For a point, let :math:`d_1 \\le d_2` be its distances to its two nearest training points. Calibrated on held-out
    points (from the data distribution but not used for training), ``stats = CopyStatistics(Y_train, Y_heldout)(Z)``
    gives, for the samples ``Z``:

    ``nn``         the median :math:`d_1` of the samples divided by that of the held-out points: about 1 for new draws
                   from the data distribution, below 1 when samples sit on training points;
    ``close``      the fraction of samples whose :math:`d_1` is below the 5% quantile of the held-out :math:`d_1`: about
                   0.05 without copying, and sensitive to a copying minority that leaves the median unchanged;
    ``memorised``  the fraction of samples with :math:`d_1 < d_2 / 3` (a common memorisation criterion);
    ``passes``     the copy rule used in the paper to select stopping steps: ``nn >= 0.95`` and ``close <= 0.10``.

    The held-out distances are computed once, so the object can score many checkpoints cheaply.
    """

    def __init__(self, train, heldout, nn_min=0.95, close_max=0.10):
        self.train = np.asarray(train, dtype=float)
        self.b2 = (self.train * self.train).sum(1)
        self.nn_min, self.close_max = nn_min, close_max
        d = self._two_nearest(heldout)
        self.r0, self.q05 = float(np.median(d[:, 0])), float(np.quantile(d[:, 0], 0.05))

    def _two_nearest(self, Z, chunk=1000):
        Z = np.asarray(Z, dtype=float)
        out = []
        for i in range(0, len(Z), chunk):
            D = sqdist(Z[i:i + chunk], self.train, self.b2)
            out.append(np.sqrt(np.sort(np.partition(D, 1, axis=1)[:, :2], axis=1)))
        return np.concatenate(out)

    def __call__(self, Z):
        d = self._two_nearest(Z)
        nn = float(np.median(d[:, 0]) / self.r0)
        close = float(np.mean(d[:, 0] < self.q05))
        return dict(nn=nn, close=close, memorised=float(np.mean(d[:, 0] < d[:, 1] / 3)),
                    passes=bool(nn >= self.nn_min and close <= self.close_max))
