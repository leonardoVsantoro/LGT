"""A user-defined kernel, written against the documented interface (the example of docs/api.md)."""
import numpy as np

import lgt
from lgt.utils import sqdist


class LinearMapKernel(lgt.Kernel):
    """Gaussian kernel after a fixed invertible linear map P: k(x, y) = exp(-|P(x - y)|^2 / 2 sigma^2)."""

    def __init__(self, P):
        self.P = np.asarray(P, dtype=float)

    def scales(self, Y):                       # bandwidths are set from distances in the mapped coordinates
        Z = np.asarray(Y) @ self.P.T
        return lgt.median_distance(Z), lgt.median_nn_distance(Z)

    def features(self, L, sigma):
        return LinearMapFeatures(self.P, L, sigma)


class LinearMapFeatures(lgt.FeatureMap):
    def __init__(self, P, L, sigma):
        self.P, self.L, self.sigma = P, L, float(sigma)
        self.PL = L @ P.T
        self.length = self.sigma / np.linalg.norm(P, 2)     # a step of this length moves P x by at most sigma
        self.row_bytes = 8 * len(L)

    def block(self, X):
        return np.exp(-sqdist(X @ self.P.T, self.PL) / (2 * self.sigma ** 2))

    def kx(self, block):
        return block

    def pullback(self, X, A, block):
        # grad_x k(x, l) = k P^T P (l - x) / sigma^2 and G = P^T P / sigma^2, so G^{-1} grad_x k = k (l - x)
        C = A * block
        return C @ self.L - C.sum(1)[:, None] * X

    def metric_norm2(self, V, X, block):
        return ((V @ self.P.T) ** 2).sum(1) / self.sigma ** 2
