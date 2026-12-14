"""The optional autoencoder (skipped when PyTorch is not installed)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

import lgt                                              # noqa: E402
from lgt.latent import Autoencoder, train_autoencoder  # noqa: E402


@pytest.mark.parametrize("dim, image_shape", [(64, (8, 8)), (96, (4, 8, 3)), (5, None)])
def test_shapes(dim, image_shape):
    net = Autoencoder(dim, latent_dim=3, image_shape=image_shape, width=4).eval()
    X = np.random.default_rng(0).uniform(0, 1, (7, dim))
    Z = net.encode(X)
    assert Z.shape == (7, 3) and Z.dtype == np.float64
    R = net.decode(Z)
    assert R.shape == (7, dim) and R.min() >= 0 and R.max() <= 1


def test_image_layout_is_row_major_channels_last():
    """A pixel's position in the row is (row * W + column) * C + channel, the layout of lgt.PatchKernel."""
    net = Autoencoder(4 * 8 * 3, latent_dim=2, image_shape=(4, 8, 3), width=2)
    x = torch.zeros(1, 96)
    x[0, (1 * 8 + 5) * 3 + 2] = 1.0
    assert net._encode(x).shape == (1, 2)
    img = x.view(1, 4, 8, 3).permute(0, 3, 1, 2)
    assert img[0, 2, 1, 5] == 1.0


def test_training_reconstructs_and_feeds_lgt():
    rng = np.random.default_rng(1)
    t = rng.uniform(0, 2 * np.pi, 600)                       # a closed curve embedded in R^10
    basis = rng.standard_normal((2, 10))
    X = np.stack([np.cos(t), np.sin(t)], 1) @ basis + 0.01 * rng.standard_normal((600, 10)) + 3.0
    ae = train_autoencoder(X, latent_dim=2, width=8, max_epochs=40, patience=40, seed=0)
    assert not ae.bounded
    err = ((ae.decode(ae.encode(X)) - X) ** 2).mean()
    assert err < 0.1 * ((X - X.mean(0)) ** 2).mean()
    model = lgt.LGT(n_stages=3, steps_per_stage=3, n_landmarks=100).fit(ae.encode(X))
    S = ae.decode(model.sample(50, seed=0))
    assert S.shape == (50, 10) and np.isfinite(S).all()


def small_encoder(d, p, seed=0):
    torch.manual_seed(seed)
    return torch.nn.Sequential(torch.nn.Linear(d, 8), torch.nn.Tanh(), torch.nn.Linear(8, p)).double().eval()


def test_encoder_kernel_pullback_matches_gradient_and_metric():
    """The FeatureMap identity <G pullback(X, A), U> = d/dt sum_l A_l k(x + tU, l), with the encoder's Jacobians."""
    from lgt.latent import EncoderKernel
    rng = np.random.default_rng(3)
    d = 6
    kern = EncoderKernel(small_encoder(d, 3), data_weight=0.2)
    L, X = rng.standard_normal((15, d)), rng.standard_normal((5, d))
    A, U = rng.standard_normal((5, 15)), rng.standard_normal((5, d))
    f = kern.features(L, 0.7)
    blk = f.block(X)
    V = f.pullback(X, A, blk)
    h = 1e-6
    deriv = ((A * f.kx(f.block(X + h * U))).sum(1) - (A * f.kx(f.block(X - h * U))).sum(1)) / (2 * h)
    inner = (f.metric_norm2(V + U, X, blk) - f.metric_norm2(V - U, X, blk)) / 4
    assert np.allclose(inner, deriv, rtol=1e-6, atol=1e-8)
    # the Jacobians against finite differences of the codes
    J = kern.jacobians(X)
    Jfd = np.stack([(kern.codes(X + h * e) - kern.codes(X - h * e)) / (2 * h) for e in np.eye(d)], 2)
    assert np.allclose(J, Jfd, atol=1e-7)


def test_encoder_kernel_in_a_schedule():
    from lgt.latent import EncoderKernel
    rng = np.random.default_rng(4)
    angle = 2 * np.pi * rng.integers(0, 6, 600) / 6
    Y = 2 * np.stack([np.cos(angle), np.sin(angle)], 1) + 0.15 * rng.standard_normal((600, 2))
    enc, gauss = EncoderKernel(small_encoder(2, 2, seed=1)), lgt.GaussianKernel()
    model = lgt.LGT(stages=[lgt.Stage(enc, steps=5), lgt.Stage(enc, steps=5), lgt.Stage(gauss, steps=5),
                            lgt.Stage(gauss, steps=5)], n_landmarks=100).fit(Y)
    Z, Z0 = model.sample(600, seed=1), model.source_.sample(600, seed=1)
    assert lgt.energy_distance(Z, Y) < 0.4 * lgt.energy_distance(Z0, Y)
    assert model.history_[0]["kernel"].startswith("EncoderKernel")
