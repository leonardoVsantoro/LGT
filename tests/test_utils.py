"""Two-sample scores."""
import numpy as np

import lgt


def test_sliced_wasserstein():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((2000, 3))
    assert lgt.sliced_wasserstein(X, X) < 1e-12
    # a translation by c moves every projection by <theta, c>: SW_2^2 = E <theta, c>^2 = |c|^2 / d
    c = np.array([1.0, -2.0, 0.5])
    assert np.isclose(lgt.sliced_wasserstein(X, X + c, n_projections=2000), np.linalg.norm(c) / np.sqrt(3), rtol=0.05)
    # one dimension: the usual W2 between quantile functions; here a scaling by 2 of a standard normal gives W2 = 1
    Z = rng.standard_normal((5000, 1))
    assert np.isclose(lgt.sliced_wasserstein(Z, 2 * Z, n_projections=1), 1.0, rtol=0.05)
    # different sample sizes are allowed, and independent samples of one law are close
    assert lgt.sliced_wasserstein(X, rng.standard_normal((1000, 3))) < 0.1


def test_energy_distance():
    rng = np.random.default_rng(1)
    X, Y = rng.standard_normal((800, 2)), rng.standard_normal((800, 2))
    assert abs(lgt.energy_distance(X, Y)) < 0.02
    assert lgt.energy_distance(X, Y + 1.0) > 0.3
