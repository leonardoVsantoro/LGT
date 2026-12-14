"""Gaussian optimal transport: the Bures map, the Bures distance and the energy identity."""
import numpy as np

from lgt.transport import TargetLift, bures, psd_sqrt


def random_spd(r, rng, scale=1.0):
    B = rng.standard_normal((r, r))
    return scale * (B @ B.T / r + 0.1 * np.eye(r))


def test_psd_sqrt():
    rng = np.random.default_rng(0)
    S = random_spd(6, rng)
    R = psd_sqrt(S)
    assert np.allclose(R, R.T)
    assert np.allclose(R @ R, S, atol=1e-12)


def test_bures_map_pushes_covariance():
    """The Bures map A is symmetric positive definite and solves A S A = T."""
    rng = np.random.default_rng(1)
    S, T = random_spd(7, rng), random_spd(7, rng, scale=2.0)
    _, A = bures(S, psd_sqrt(T), np.trace(T))
    assert np.allclose(A, A.T, atol=1e-12)
    assert np.linalg.eigvalsh(A).min() > 0
    assert np.allclose(A @ S @ A, T, atol=1e-10)


def test_bures_distance():
    """Bures^2 is symmetric, vanishes on the diagonal, and has the closed form sum (sqrt a - sqrt b)^2 for commuting
    (here diagonal) covariances."""
    rng = np.random.default_rng(2)
    S, T = random_spd(5, rng), random_spd(5, rng)
    st, _ = bures(S, psd_sqrt(T), np.trace(T), need_map=False)
    ts, _ = bures(T, psd_sqrt(S), np.trace(S), need_map=False)
    assert np.isclose(st, ts, rtol=1e-10)
    assert bures(S, psd_sqrt(S), np.trace(S), need_map=False)[0] < 1e-12
    a, b = rng.uniform(0.1, 2, 5), rng.uniform(0.1, 2, 5)
    d2, _ = bures(np.diag(a), np.diag(np.sqrt(b)), b.sum(), need_map=False)
    assert np.isclose(d2, ((np.sqrt(a) - np.sqrt(b)) ** 2).sum(), rtol=1e-10)


def test_energy_identity():
    """The mean squared feature velocity is the transport cost: 2F - gamma |A - I|_F^2 (Section 3.3 of
    the paper), and it vanishes when the particles' lift equals the target's."""
    rng = np.random.default_rng(3)
    Psi_target = rng.standard_normal((400, 6)) @ rng.standard_normal((6, 6))
    Psi = 0.5 * rng.standard_normal((300, 6)) + 1.0
    gamma = 1e-2
    target = TargetLift.from_moments(Psi_target.sum(0), Psi_target.T @ Psi_target, len(Psi_target), gamma)
    F, (m, A) = target.objective(Psi, need_map=True)
    H = target.feature_velocity(Psi, m, A)
    lhs = (H * H).sum(1).mean()
    assert np.isclose(lhs, 2 * F - gamma * ((A - np.eye(6)) ** 2).sum(), rtol=1e-10)
    F0, _ = target.objective(Psi_target)
    assert F0 < 1e-10


def test_transport_map_reaches_target():
    """The affine map w -> m_1 + A (w - m_P) carries the particles' lifted moments onto the target's."""
    rng = np.random.default_rng(4)
    Psi_target = rng.standard_normal((500, 4)) @ rng.standard_normal((4, 4)) + 2.0
    Psi = rng.standard_normal((800, 4))
    target = TargetLift.from_moments(Psi_target.sum(0), Psi_target.T @ Psi_target, len(Psi_target), 0.0)
    _, (m, A) = target.objective(Psi, need_map=True)
    moved = Psi + target.feature_velocity(Psi, m, A)        # one full geodesic step: T(psi) = psi + v_P(psi)
    assert np.allclose(moved.mean(0), target.mean, atol=1e-10)
    assert np.allclose(np.cov(moved.T, bias=True), target.cov, atol=1e-8)
