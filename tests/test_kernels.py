"""Kernels and Nystrom features: kernel values, gradients (pull-back), metric and patch geometry."""
import numpy as np
import pytest

from lgt import GaussianKernel, PatchKernel
from lgt.kernels import nystrom_weights, patch_index

from custom_kernel import LinearMapKernel


def finite_difference_gradient(fun, X, h=1e-6):
    """Gradient of sum_i fun(X)_i with respect to every entry of X, by central differences."""
    G = np.zeros_like(X)
    for j in range(X.shape[1]):
        E = np.zeros_like(X)
        E[:, j] = h
        G[:, j] = (fun(X + E) - fun(X - E)) / (2 * h)
    return G


def test_nystrom_reproduces_kernel_on_landmarks():
    rng = np.random.default_rng(0)
    L = rng.standard_normal((40, 3))
    f = GaussianKernel().features(L, 1.5)
    W = nystrom_weights(f, L, chunk_rows=7)
    Psi = f.kx(f.block(L)) @ W
    assert np.allclose(Psi @ Psi.T, np.exp(-((L[:, None] - L[None]) ** 2).sum(2) / (2 * 1.5 ** 2)), atol=1e-8)


def test_nystrom_drops_duplicated_landmarks():
    rng = np.random.default_rng(1)
    L = rng.standard_normal((10, 2))
    L = np.concatenate([L, L[:3]])                       # three exact duplicates
    f = GaussianKernel().features(L, 1.0)
    W = nystrom_weights(f, L, chunk_rows=100)
    assert W.shape == (13, 10) and np.isfinite(W).all()


KERNELS = [(GaussianKernel(), 5, 1.3),
           (PatchKernel(4, 2, image_shape=(8, 8)), 64, 0.9),
           (PatchKernel(3, 2, image_shape=(6, 5, 2)), 60, 1.1),
           (LinearMapKernel(np.array([[2.0, 0.3, 0.0], [0.0, 1.0, -0.5], [0.4, 0.0, 0.7]])), 3, 0.8)]


@pytest.mark.parametrize("kernel, d, sigma", KERNELS)
def test_pullback_matches_gradient_and_metric(kernel, d, sigma):
    """The defining property of a FeatureMap: <G pullback(X, A), U> is the derivative of sum_l A_l k(x, l_l) along U.
    The G-inner product is recovered from metric_norm2 by polarisation, so any kernel can be checked this way."""
    rng = np.random.default_rng(2)
    L, X = rng.uniform(0, 1, (12, d)), rng.uniform(0, 1, (4, d))
    A, U = rng.standard_normal((4, 12)), rng.standard_normal((4, d))
    f = kernel.features(L, sigma)
    blk = f.block(X)
    V = f.pullback(X, A, blk)
    h = 1e-6
    deriv = ((A * f.kx(f.block(X + h * U))).sum(1) - (A * f.kx(f.block(X - h * U))).sum(1)) / (2 * h)
    inner = (f.metric_norm2(V + U, X, blk) - f.metric_norm2(V - U, X, blk)) / 4
    assert np.allclose(inner, deriv, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("kernel, d, sigma", KERNELS[:2])
def test_pullback_is_metric_inverse_of_gradient(kernel, d, sigma):
    """For the two built-in kernels, with their explicit metrics: G pullback(X, A) is the full gradient."""
    rng = np.random.default_rng(2)
    L = rng.uniform(0, 1, (12, d))
    X = rng.uniform(0, 1, (4, d))
    A = rng.standard_normal((4, 12))
    f = kernel.features(L, sigma)
    V = f.pullback(X, A, f.block(X))
    grad = finite_difference_gradient(lambda Z: (A * f.kx(f.block(Z))).sum(1), X)
    GV = V / sigma ** 2 if isinstance(kernel, GaussianKernel) else V * f.gdiag[None, :]
    assert np.allclose(GV, grad, rtol=1e-6, atol=1e-8)
    assert np.allclose(f.metric_norm2(V), (V * GV).sum(1))


def test_patch_kernel_values():
    """k(x, y) = (1/P) sum_p exp(-|x_p - y_p|^2 / 2 sigma^2), checked by brute force."""
    rng = np.random.default_rng(3)
    kern = PatchKernel(4, 3, image_shape=(9, 9))
    L, X = rng.uniform(0, 1, (5, 81)), rng.uniform(0, 1, (3, 81))
    f = kern.features(L, 0.7)
    K = f.kx(f.block(X))
    brute = np.zeros((3, 5))
    for idx in kern.index:
        brute += np.exp(-((X[:, None, idx] - L[None, :, idx]) ** 2).sum(2) / (2 * 0.7 ** 2))
    assert np.allclose(K, brute / kern.n_patches, atol=1e-14)


def test_patch_index_covers_image_and_border():
    idx = patch_index((28, 28), 7, 3)
    assert idx.shape == (64, 49)                         # starts 0, 3, ..., 21 in each direction
    counts = np.bincount(idx.ravel(), minlength=784)
    assert counts.min() >= 1
    assert 783 in idx[-1] and 0 in idx[0]                # last patch flush with the bottom-right corner
    assert patch_index((28, 28), 5, 2).shape[0] == 169   # the 5 x 5 kernel of the digit-3 experiment
    assert patch_index((4, 4, 3), 2, 2).shape == (4, 12)  # colour channels stay together


def test_whole_image_patch_is_gaussian_kernel():
    rng = np.random.default_rng(4)
    L, X = rng.uniform(0, 1, (6, 784)), rng.uniform(0, 1, (3, 784))
    A = rng.standard_normal((3, 6))
    fp, fg = PatchKernel(28, 28).features(L, 4.0), GaussianKernel().features(L, 4.0)
    assert np.allclose(fp.kx(fp.block(X)), fg.kx(fg.block(X)), atol=1e-14)
    assert np.allclose(fp.pullback(X, A, fp.block(X)), fg.pullback(X, A, fg.block(X)), atol=1e-12)
    assert np.isclose(fp.length, fg.length)
