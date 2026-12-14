"""Learned representations for LGT (needs PyTorch): an autoencoder for a latent space, and an encoder-based kernel.

LGT separates the representation (the kernel and the coordinates it acts on) from the transport (the closed-form
flow). A simple way to use this is to fit LGT on the codes of an autoencoder: the autoencoder learns a compact
representation of the data, LGT generates new codes, and the decoder turns them back into data::

    import lgt
    from lgt.latent import train_autoencoder

    ae = train_autoencoder(X, latent_dim=16, image_shape=(28, 28))   # X: n x 784 images in [0, 1]
    model = lgt.LGT().fit(ae.encode(X))                               # LGT on the codes
    samples = ae.decode(model.sample(1000))                           # new images

The autoencoder is trained for reconstruction only; all of the generative modelling is done by LGT. Images use a
small convolutional network, any other data a fully connected one.

The encoder can also define the kernel while the particles stay in data space (:class:`EncoderKernel`,
experimental), for instance at the coarse stages of a schedule that ends with patch kernels::

    enc = lgt.latent.EncoderKernel(ae)
    model = lgt.LGT(stages=[lgt.Stage(enc), lgt.Stage(enc), lgt.Stage(lgt.PatchKernel(7, 3)), ...])
"""
import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError as err:  # pragma: no cover - depends on the environment
    raise ImportError("lgt.latent needs PyTorch, e.g. `pip install torch`") from err

from .backend import array_module, to_numpy
from .kernels import FeatureMap, Kernel
from .utils import median_distance, median_nn_distance, sqdist


class Autoencoder(nn.Module):
    """Autoencoder with NumPy ``encode`` / ``decode`` methods.

    Parameters
    ----------
    dim : int
        Dimension of the data (number of columns).
    latent_dim : int
        Dimension of the codes.
    image_shape : tuple, optional
        ``(H, W)`` or ``(H, W, C)`` for images stored row-major, one per row (H and W divisible by 4). The network is
        then convolutional: two stride-2 convolutions down to ``H/4 x W/4``, and two transposed convolutions back up.
        Without ``image_shape``, the network is fully connected.
    width : int
        Number of channels of the first convolution (images), or an eighth of the hidden width (vectors).
    bounded : bool
        Data in [0, 1] (e.g. pixel intensities): the decoder ends with a sigmoid and is trained with the binary
        cross-entropy. Otherwise the data are standardised coordinate-wise and the decoder is trained with the
        squared error.
    """

    def __init__(self, dim, latent_dim=16, image_shape=None, width=32, bounded=True):
        super().__init__()
        self.dim, self.latent_dim, self.bounded = int(dim), int(latent_dim), bool(bounded)
        self.image_shape = None if image_shape is None else (tuple(image_shape) + (1,))[:3]
        self.register_buffer("shift", torch.zeros(self.dim))
        self.register_buffer("scale", torch.ones(self.dim))
        if self.image_shape is None:
            h = 8 * width
            self.enc = nn.Sequential(nn.Linear(self.dim, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(),
                                     nn.Linear(h, self.latent_dim))
            self.dec = nn.Sequential(nn.Linear(self.latent_dim, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(),
                                     nn.Linear(h, self.dim))
        else:
            H, W, C = self.image_shape
            if H % 4 or W % 4 or H * W * C != self.dim:
                raise ValueError(f"image_shape {image_shape} must match the data and have sides divisible by 4")
            c, self._grid = width, (2 * width, H // 4, W // 4)
            self.enc = nn.Sequential(
                nn.Conv2d(C, c, 3, stride=2, padding=1), nn.SiLU(),                    # H/2 x W/2
                nn.Conv2d(c, 2 * c, 3, stride=2, padding=1), nn.SiLU(),                # H/4 x W/4
                nn.Conv2d(2 * c, 2 * c, 3, padding=1), nn.SiLU(),
                nn.Flatten(), nn.Linear(2 * c * (H // 4) * (W // 4), self.latent_dim))
            self.dec_in = nn.Sequential(nn.Linear(self.latent_dim, 2 * c * (H // 4) * (W // 4)), nn.SiLU())
            self.dec = nn.Sequential(
                nn.Conv2d(2 * c, 2 * c, 3, padding=1), nn.SiLU(),
                nn.ConvTranspose2d(2 * c, c, 4, stride=2, padding=1), nn.SiLU(),       # H/2 x W/2
                nn.ConvTranspose2d(c, C, 4, stride=2, padding=1))                       # H x W

    # Tensor maps. Inputs and outputs are rows in the data's own layout (standardised when the data are unbounded).
    def _encode(self, x):
        if self.image_shape is not None:
            H, W, C = self.image_shape
            x = x.view(-1, H, W, C).permute(0, 3, 1, 2)
        return self.enc(x)

    def _decode_raw(self, z):
        """Decoder output before the final sigmoid (logits) for bounded data, in standardised units otherwise."""
        if self.image_shape is None:
            return self.dec(z)
        out = self.dec(self.dec_in(z).view(-1, *self._grid))
        return out.permute(0, 2, 3, 1).reshape(len(z), self.dim)

    def loss(self, x, z):
        """Reconstruction loss of the (standardised) rows ``x`` from the codes ``z``."""
        out = self._decode_raw(z)
        return F.binary_cross_entropy_with_logits(out, x) if self.bounded else F.mse_loss(out, x)

    # NumPy interface.
    @torch.no_grad()
    def encode(self, X, batch_size=2000):
        """Codes of the rows of ``X`` (n x dim), as an n x latent_dim float64 NumPy array."""
        dev = self.shift.device
        X = torch.as_tensor(np.asarray(X), dtype=torch.float32)
        out = [self._encode((X[i:i + batch_size].to(dev) - self.shift) / self.scale).cpu()
               for i in range(0, len(X), batch_size)]
        return torch.cat(out).double().numpy()

    @torch.no_grad()
    def decode(self, Z, batch_size=2000):
        """Data decoded from the codes ``Z`` (n x latent_dim), as an n x dim float64 NumPy array."""
        dev = self.shift.device
        Z = torch.as_tensor(np.asarray(Z), dtype=torch.float32)
        out = []
        for i in range(0, len(Z), batch_size):
            raw = self._decode_raw(Z[i:i + batch_size].to(dev))
            out.append((torch.sigmoid(raw) if self.bounded else raw * self.scale + self.shift).cpu())
        return torch.cat(out).double().numpy()


def train_autoencoder(X, latent_dim=16, image_shape=None, width=32, val_fraction=0.1, max_epochs=300, patience=15,
                      batch_size=128, lr=1e-3, code_noise=0.05, seed=0, device=None, verbose=False):
    """Train an :class:`Autoencoder` on the rows of ``X`` by reconstruction, with early stopping.

    A random ``val_fraction`` of the rows is held out, and training stops when the validation loss has not improved
    for ``patience`` epochs; the weights of the best epoch are returned. During training a little Gaussian noise is
    added to the codes (``code_noise`` times each coordinate's spread), which keeps the decoder smooth between the
    codes of training points, where LGT will place new codes.

    Data with all values in [0, 1] are treated as bounded (sigmoid output, binary cross-entropy), other data are
    standardised and fitted by squared error. ``device`` defaults to ``"cuda"`` when PyTorch sees a GPU.
    """
    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 2 or not np.isfinite(X).all():
        raise ValueError("X must be a finite n x d array")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(X))
    n_val = max(1, int(round(val_fraction * len(X))))
    train, val = X[perm[n_val:]], X[perm[:n_val]]

    bounded = bool(X.min() >= 0 and X.max() <= 1)
    net = Autoencoder(X.shape[1], latent_dim, image_shape, width, bounded)
    if not bounded:
        net.shift.copy_(torch.from_numpy(train.mean(0)))
        net.scale.copy_(torch.from_numpy(np.maximum(train.std(0), 1e-8)))
    net = net.to(device)
    tr = ((torch.from_numpy(train).to(device) - net.shift) / net.scale)
    va = ((torch.from_numpy(val).to(device) - net.shift) / net.scale)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed)

    best, best_state, bad = np.inf, None, 0
    for epoch in range(1, max_epochs + 1):
        net.train()
        order = torch.randperm(len(tr), generator=gen).to(device)
        for i in range(0, len(tr), batch_size):
            x = tr[order[i:i + batch_size]]
            z = net._encode(x)
            if code_noise:
                z = z + code_noise * z.detach().std(0) * torch.randn_like(z)
            loss = net.loss(x, z)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            val_loss = sum(float(net.loss(va[i:i + 2000], net._encode(va[i:i + 2000]))) * len(va[i:i + 2000])
                           for i in range(0, len(va), 2000)) / len(va)
        if val_loss < best - 1e-6:
            best, bad = val_loss, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
        if verbose and (epoch % 10 == 0 or bad == 0 and epoch <= 5):
            print(f"epoch {epoch}: validation loss {val_loss:.5f} (best {best:.5f})", flush=True)
        if bad >= patience:
            break
    net.load_state_dict(best_state)
    net.best_val_loss, net.epochs = best, epoch
    return net.eval()


# ---------------------------------------------------------------------------------------------------------------------
# A learned kernel: particles move in data space, similarity is measured through an encoder (experimental).
# ---------------------------------------------------------------------------------------------------------------------

def _to_torch(X, like):
    """A torch tensor with the dtype and device of the tensor ``like``, from a NumPy or CuPy array."""
    if type(X).__module__.split(".")[0] == "cupy":
        return torch.from_dlpack(X).to(device=like.device, dtype=like.dtype)
    return torch.from_numpy(np.ascontiguousarray(X)).to(device=like.device, dtype=like.dtype)


def _from_torch(T, xp):
    """A float64 array of the array module ``xp`` (NumPy or CuPy) from a torch tensor."""
    T = T.detach().double().contiguous()
    return T.cpu().numpy() if xp is np else xp.from_dlpack(T)


class EncoderKernel(Kernel):
    r"""A learned kernel (experimental): a Gaussian kernel on the codes of an encoder, plus a small Gaussian kernel in
    data space,

    .. math::  k(x, y) = \exp\big(-|\psi(x) - \psi(y)|^2 / 2\sigma^2\big)
               + \lambda \exp\big(-|x - y|^2 / 2\sigma_0^2\big).

    Unlike the latent route (fitting LGT on the codes and decoding), the particles move in data space; the encoder
    :math:`\psi` only decides which points count as similar. The data-space term keeps the kernel characteristic, lets
    LGT move the directions that the encoder ignores, and makes the metric invertible:

    .. math::  G(x) = J(x)^\top J(x) / \sigma^2 + (\lambda / \sigma_0^2)\, I, \qquad J = D\psi,

    so the velocity needs the Jacobian of the encoder at every particle. The linear solve is reduced to the dimension
    :math:`p` of the codes with the Woodbury identity. This kernel is not part of the experiments of the paper.

    Parameters
    ----------
    encoder : :class:`Autoencoder` or torch module
        An :class:`Autoencoder` (its encoder is used), or any module mapping a batch of rows (n x d tensor) to codes
        (n x p tensor), row by row (e.g. in eval mode).
    data_weight : float, default 0.1
        The weight :math:`\lambda` of the data-space term.
    data_bandwidth : float, default 1.0
        Its bandwidth :math:`\sigma_0`, as a multiple of the median distance between the landmarks in data space.
    batch_size : int, default 1000
        Rows per call of the encoder.

    The stage bandwidth :math:`\sigma` applies to the codes; set from the data, it runs from the median distance
    between codes to ``final_bandwidth`` times their median nearest-neighbour distance.
    """

    def __init__(self, encoder, data_weight=0.1, data_bandwidth=1.0, batch_size=1000):
        self.encoder, self.data_weight, self.data_bandwidth = encoder, float(data_weight), float(data_bandwidth)
        self.batch_size = int(batch_size)
        self._param = next(encoder.parameters())

    def _psi(self, t):
        e = self.encoder
        return e._encode((t - e.shift) / e.scale) if isinstance(e, Autoencoder) else e(t)

    def codes(self, X):
        """The codes of the rows of ``X`` (NumPy or CuPy), as a float64 array of the same kind."""
        xp = array_module(X)
        with torch.no_grad():
            out = [self._psi(_to_torch(X[i:i + self.batch_size], self._param))
                   for i in range(0, len(X), self.batch_size)]
        return _from_torch(torch.cat(out), xp)

    def jacobians(self, X):
        """The Jacobians of the encoder at the rows of ``X``, an n x p x d array (one backward pass per code)."""
        xp = array_module(X)
        out = []
        for i in range(0, len(X), self.batch_size):
            x = _to_torch(X[i:i + self.batch_size], self._param).requires_grad_(True)
            u = self._psi(x)
            rows = [torch.autograd.grad(u[:, j].sum(), x, retain_graph=j < u.shape[1] - 1)[0]
                    for j in range(u.shape[1])]
            out.append(torch.stack(rows, 1))
        return _from_torch(torch.cat(out), xp)

    def scales(self, Y):
        U = self.codes(np.asarray(Y, dtype=float))
        return median_distance(U), median_nn_distance(U)

    def features(self, L, sigma):
        return EncoderFeatures(self, L, sigma)

    def __repr__(self):
        return f"EncoderKernel(data_weight={self.data_weight}, data_bandwidth={self.data_bandwidth})"


class EncoderFeatures(FeatureMap):
    """An :class:`EncoderKernel` at bandwidth ``sigma`` (on the codes) against the landmarks ``L``."""

    def __init__(self, kernel, L, sigma):
        xp = array_module(L)
        self.kernel, self.L, self.sigma = kernel, L, float(sigma)
        self.UL = kernel.codes(L)
        self.u2, self.l2 = (self.UL * self.UL).sum(1), (L * L).sum(1)
        S = slice(0, min(len(L), 500))                      # scales of the landmarks, on at most 500 of them
        iu = np.triu_indices(len(L[S]), 1)
        med_x = float(np.median(to_numpy(xp.sqrt(sqdist(L[S], L[S])))[iu]))
        med_u = float(np.median(to_numpy(xp.sqrt(sqdist(self.UL[S], self.UL[S])))[iu]))
        self.sigma0 = kernel.data_bandwidth * med_x
        self.c = kernel.data_weight / self.sigma0 ** 2         # the data-space part of the metric, c I
        # A displacement of about sigma * med_x / med_u moves the code by about sigma; the data term alone allows
        # sigma0 / sqrt(lambda).
        self.length = min(self.sigma * med_x / max(med_u, 1e-300), self.sigma0 / np.sqrt(kernel.data_weight))
        p, d = self.UL.shape[1], L.shape[1]
        self.row_bytes = 8 * (2 * len(L) + p + p * d)

    def block(self, X):
        xp = array_module(X)
        U = self.kernel.codes(X)
        Ke = xp.exp(-sqdist(U, self.UL, self.u2) / (2 * self.sigma ** 2))
        Kd = self.kernel.data_weight * xp.exp(-sqdist(X, self.L, self.l2) / (2 * self.sigma0 ** 2))
        return dict(U=U, Ke=Ke, Kd=Kd)                         # the Jacobians are added when the velocity needs them

    def kx(self, block):
        return block["Ke"] + block["Kd"]

    def _jac(self, X, block):
        if "J" not in block:
            block["J"] = self.kernel.jacobians(X)
        return block["J"]

    def pullback(self, X, A, block):
        xp = array_module(X)
        J = self._jac(X, block)
        # Gradient of sum_l A_l k(x, l): through the codes, J^T sum_l A_l k_e (u_l - u) / sigma^2, plus the data term.
        Ce, Cd = A * block["Ke"], A * block["Kd"]
        Ru = (Ce @ self.UL - Ce.sum(1)[:, None] * block["U"]) / self.sigma ** 2
        w = xp.einsum("npd,np->nd", J, Ru) + (Cd @ self.L - Cd.sum(1)[:, None] * X) / self.sigma0 ** 2
        # G^{-1} w with G = J^T J / sigma^2 + c I, by Woodbury: (w - J^T (c sigma^2 I + J J^T)^{-1} J w) / c.
        p = J.shape[1]
        M = xp.einsum("npd,nqd->npq", J, J) + self.c * self.sigma ** 2 * xp.eye(p)[None]
        z = xp.linalg.solve(M, xp.einsum("npd,nd->np", J, w)[:, :, None])[:, :, 0]
        return (w - xp.einsum("npd,np->nd", J, z)) / self.c

    def metric_norm2(self, V, X, block):
        JV = array_module(V).einsum("npd,nd->np", self._jac(X, block), V)
        return (JV * JV).sum(1) / self.sigma ** 2 + self.c * (V * V).sum(1)
