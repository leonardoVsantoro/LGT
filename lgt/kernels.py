r"""Kernels, their Nystrom feature maps, and the interface for writing new ones.

LGT represents a point :math:`x \in \mathbb R^d` by its feature :math:`\varphi(x) = k(x, \cdot)` in the RKHS of a
kernel :math:`k`. In practice the feature is projected on the span of the features of :math:`M` landmarks
:math:`\ell_1, \dots, \ell_M` drawn from the data (Nystrom features):

.. math::  \psi(x) = W^\top k_L(x) \in \mathbb R^r, \qquad k_L(x) = \big(k(x, \ell_1), \dots, k(x, \ell_M)\big),

where :math:`W = U_r \Lambda_r^{-1/2}` comes from the eigendecomposition of the landmark Gram matrix
:math:`K_{LL} = U \Lambda U^\top` (null directions dropped). Besides :math:`k_L`, LGT needs the *pull-back* of a
feature-space displacement to a velocity in data space (forward matching, Section 3.2 of the paper),

.. math::  b(x) = G(x)^{-1} \sum_{l=1}^M \alpha_l(x)\, \nabla_x k(x, \ell_l),

where :math:`G(x) = \partial_x \partial_y k(x, y)|_{y=x}` is the metric that the kernel induces on :math:`\mathbb R^d`
and the coefficients :math:`\alpha` come from the transport between the lifts.

Two classes describe a kernel. A :class:`Kernel` is the kernel up to its bandwidth (the *representation*); its
``features(L, sigma)`` method returns a :class:`FeatureMap`, the kernel at a given bandwidth against given landmarks,
which is what a step of LGT uses. New kernels are written by subclassing both (see :class:`FeatureMap` for what to
implement); :class:`GaussianKernel` and :class:`PatchKernel` are examples, and ``lgt.latent.EncoderKernel`` is one
built on a neural encoder.
"""
import numpy as np

from .backend import array_module
from .utils import median_distance, median_nn_distance, sqdist


class FeatureMap:
    r"""A kernel at a fixed bandwidth, evaluated against fixed landmarks: what one step of LGT uses.

    Subclasses implement four methods. ``block`` is computed once per chunk of points and passed back to the other
    three, so it can hold anything they need (kernel values, distances, Jacobians, ...).

    ``block(X)``
        Kernel data for the rows of ``X`` (n x d).
    ``kx(block)``
        The n x M matrix of kernel values :math:`k(x_i, \ell_l)`.
    ``pullback(X, A, block)``
        The n x d velocities :math:`G(x_i)^{-1} \sum_l A_{il} \nabla_x k(x_i, \ell_l)`, for coefficients ``A``
        (n x M). This is the only place where the kernel's gradient and metric enter.
    ``metric_norm2(V, X, block)``
        The n squared lengths :math:`v_i^\top G(x_i)\, v_i` (the rate of decrease of the objective along ``V``).

    and set two attributes: ``length``, the distance over which a displacement of a point moves its feature by about
    one unit (about :math:`G^{-1/2}`; it caps the length of a step), and ``row_bytes``, the memory taken by one row of
    ``block`` (used to process large clouds in chunks). Arrays may be NumPy or CuPy arrays.

    A correct implementation satisfies, for any coefficients ``A`` and direction ``U``,
    :math:`\langle G\, \mathrm{pullback}(X, A), U \rangle = \frac{d}{dt} \sum_l A_l\, k(x + tU, \ell_l)|_{t=0}`,
    which the test suite checks by finite differences for every kernel of the package.
    """

    length = 1.0
    row_bytes = 8

    def block(self, X):
        raise NotImplementedError

    def kx(self, block):
        raise NotImplementedError

    def pullback(self, X, A, block):
        raise NotImplementedError

    def metric_norm2(self, V, X, block):
        raise NotImplementedError


class Kernel:
    """A kernel up to its bandwidth: the representation on which LGT acts.

    Subclasses implement ``features(L, sigma)``, returning a :class:`FeatureMap`, and may override ``scales(Y)``,
    which gives the two ends of the default bandwidth schedule for data ``Y`` (by default the median distance between
    points and the median distance from a point to its nearest neighbour).
    """

    def scales(self, Y):
        return median_distance(Y), median_nn_distance(Y)

    def features(self, L, sigma):
        raise NotImplementedError

    def __repr__(self):
        return f"{type(self).__name__}()"


class GaussianKernel(Kernel):
    r"""Gaussian kernel on whole vectors, :math:`k(x, y) = \exp(-|x - y|^2 / 2\sigma^2)`.

    Its metric is :math:`G = \sigma^{-2} I` and :math:`\sigma^2 \nabla_x k(x, \ell) = k(x, \ell)(\ell - x)`, so the
    LGT velocity is :math:`b(x) = \sum_l \alpha_l(x)\, k(x, \ell_l)\, (\ell_l - x)`: every step moves a point
    towards (or away from) the landmarks that resemble it.
    """

    def features(self, L, sigma):
        return GaussianFeatures(L, sigma)


class GaussianFeatures(FeatureMap):
    """The Gaussian kernel at bandwidth ``sigma`` against the landmarks ``L``."""

    def __init__(self, L, sigma):
        self.L, self.sigma = L, float(sigma)
        self.l2 = (L * L).sum(1)
        self.length = self.sigma                       # G^{-1/2} = sigma
        self.row_bytes = L.shape[0] * L.dtype.itemsize

    def block(self, X):
        return array_module(X).exp(-sqdist(X, self.L, self.l2) / (2 * self.sigma ** 2))

    def kx(self, block):
        return block

    def pullback(self, X, A, block):
        # G^{-1} sum_l A_l grad_x k(x, l) = sum_l A_l k(x, l) (l - x), since grad_x k = k (l - x) / sigma^2.
        C = A * block
        return C @ self.L - C.sum(1)[:, None] * X

    def metric_norm2(self, V, X=None, block=None):
        return (V * V).sum(1) / self.sigma ** 2


def patch_index(image_shape, size, stride):
    """Indices of the overlapping ``size x size`` patches of an image stored row-major as ``H x W x C``.

    Patches start every ``stride`` pixels, and the last row and column of patches are placed flush with the border,
    so every pixel is covered. Returns a ``(P, size * size * C)`` integer array: row ``p`` lists the coordinates of
    patch ``p`` in the flattened image.
    """
    H, W, C = (tuple(image_shape) + (1,))[:3]
    if not (1 <= size <= min(H, W) and stride >= 1):
        raise ValueError(f"patch size {size} and stride {stride} do not fit a {H} x {W} image")

    def starts(n):
        return sorted(set(range(0, n - size + 1, stride)) | {n - size})

    rows = []
    for r in starts(H):
        for c in starts(W):
            pix = np.add.outer(np.arange(r, r + size) * W, np.arange(c, c + size)).ravel()
            rows.append((pix[:, None] * C + np.arange(C)[None, :]).ravel())
    return np.array(rows, dtype=np.int64)


def patch_scales(Y, index, n=2000, seed=0):
    """Median distance between patches at the same position, and median distance from a patch to its nearest
    neighbour at the same position, over a subsample of ``n`` images.

    Patches that are identically zero (blank background) are left out, so that the scales describe the strokes and
    not the background. These are the two ends of the default bandwidth schedule of a :class:`PatchKernel`.
    """
    Y = np.asarray(Y, dtype=float)
    S = Y[np.random.default_rng(seed).choice(len(Y), min(n, len(Y)), replace=False)]
    iu = np.triu_indices(len(S), 1)
    med, nn = [], []
    for p in range(len(index)):
        Sp = S[:, index[p]]
        ink = (Sp * Sp).sum(1) > 1e-12
        if ink.sum() < 2:
            continue
        D2 = sqdist(Sp, Sp)
        med.append(np.sqrt(D2[iu][ink[iu[0]] | ink[iu[1]]]))
        np.fill_diagonal(D2, np.inf)
        nn.append(np.sqrt(D2[ink].min(1)))
    return float(np.median(np.concatenate(med))), float(np.median(np.concatenate(nn)))


class PatchKernel(Kernel):
    r"""Local patch kernel on images: :math:`k(x, y) = \frac1P \sum_{p=1}^P \exp(-|x_p - y_p|^2 / 2\sigma^2)`.

    :math:`x_p` is the restriction of the image :math:`x` to the :math:`p`-th of :math:`P` overlapping
    ``size x size`` patches (see :func:`patch_index`), always compared with the same position of the other image.

    With the Gaussian kernel on whole images, one LGT step moves an image towards a mixture of whole training images,
    and mixtures of different shapes look like ghosted superpositions. With the patch kernel, landmark :math:`\ell`
    pulls pixel :math:`j` with weight :math:`\alpha_\ell(x)\, k(x_p, \ell_p)` summed over the patches :math:`p`
    containing :math:`j`: a landmark moves a pixel only where it matches the image locally, so the step mixes
    training images patch by patch.

    The metric is constant and diagonal, :math:`G = (\sigma^{-2}/P)\, \mathrm{diag}(c_1, \dots, c_d)`, with
    :math:`c_j` the number of patches that contain coordinate :math:`j`.

    Parameters
    ----------
    size, stride : int
        Side of the square patches and distance between the starts of consecutive patches, in pixels.
        ``PatchKernel(28, 28)`` on 28 x 28 images is the Gaussian kernel on whole images.
    image_shape : tuple
        ``(H, W)`` or ``(H, W, C)``; images are stored row-major, one image per row of the data matrix.
    """

    def __init__(self, size, stride, image_shape=(28, 28)):
        self.size, self.stride, self.image_shape = int(size), int(stride), tuple(image_shape)
        self.index = patch_index(self.image_shape, self.size, self.stride)
        self.counts = np.bincount(self.index.ravel(), minlength=int(np.prod(self.image_shape)))
        if self.counts.min() < 1:  # cannot happen with patch_index, kept as a guard for hand-made indices
            raise ValueError("some pixels are not covered by any patch")

    @property
    def n_patches(self):
        return len(self.index)

    def scales(self, Y):
        """The two ends of the default bandwidth schedule (see :func:`patch_scales`)."""
        return patch_scales(Y, self.index)

    def features(self, L, sigma):
        return PatchFeatures(self, L, sigma)

    def __repr__(self):
        return f"PatchKernel(size={self.size}, stride={self.stride}, image_shape={self.image_shape})"


class PatchFeatures(FeatureMap):
    """A :class:`PatchKernel` at bandwidth ``sigma`` against the landmark images ``L``."""

    def __init__(self, kernel, L, sigma):
        xp = array_module(L)
        self.sigma = float(sigma)
        self.index = xp.asarray(kernel.index)
        self.P = int(kernel.index.shape[0])
        self.Lp = xp.ascontiguousarray(L[:, self.index].transpose(1, 0, 2))   # P x M x (patch dimension)
        self.l2 = (self.Lp * self.Lp).sum(2)                                   # P x M
        self.counts = xp.asarray(kernel.counts, dtype=L.dtype)
        self.gdiag = self.counts / (self.P * self.sigma ** 2)                 # diagonal of the metric G
        self.length = float(self.gdiag.mean()) ** -0.5
        self.row_bytes = self.P * L.shape[0] * L.dtype.itemsize

    def block(self, X):
        # Per-patch kernel values k(x_p, l_p): P x n x M.
        xp = array_module(X)
        Xp = X[:, self.index].transpose(1, 0, 2)                               # P x n x (patch dimension)
        x2 = (Xp * Xp).sum(2)
        D2 = xp.maximum(x2[:, :, None] + self.l2[:, None, :] - 2.0 * (Xp @ self.Lp.transpose(0, 2, 1)), 0.0)
        return xp.exp(-D2 / (2 * self.sigma ** 2))

    def kx(self, block):
        return block.mean(0)

    def pullback(self, X, A, block):
        # Dpsi^T h = (1/P) sum_p Pi_p^T sum_l A_l k(x_p, l_p) (l_p - x_p) / sigma^2, and G^{-1} divides coordinate j
        # by c_j / (P sigma^2): pixel j moves by the average, over the patches containing it, of the patch updates.
        xp = array_module(X)
        C = block * A[None]                                                     # P x n x M
        Xp = X[:, self.index].transpose(1, 0, 2)
        Rp = C @ self.Lp - C.sum(2)[:, :, None] * Xp                            # P x n x (patch dimension)
        R = xp.zeros_like(X)
        for p in range(self.P):
            R[:, self.index[p]] += Rp[p]
        return R / self.counts[None, :]

    def metric_norm2(self, V, X=None, block=None):
        return (V * V * self.gdiag[None, :]).sum(1)


def nystrom_weights(features, L, chunk_rows, rel_tol=1e-9):
    r"""The Nystrom matrix :math:`W = U_r \Lambda_r^{-1/2}` of the landmarks ``L`` (``M x r``).

    Eigenvalues below ``rel_tol`` times the largest are dropped, which keeps :math:`W` bounded when landmarks are
    nearly duplicated (the rank ``r`` may then be smaller than ``M``).
    """
    xp = array_module(L)
    K = xp.concatenate([features.kx(features.block(L[i:i + chunk_rows])) for i in range(0, len(L), chunk_rows)])
    lam, U = xp.linalg.eigh((K + K.T) / 2)
    keep = lam > rel_tol * lam.max()
    return U[:, keep] / xp.sqrt(lam[keep])
