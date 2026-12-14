r"""Optimal transport between Gaussian lifts, in Nystrom coordinates.

The *Gaussian lift* of a law :math:`P` is the Gaussian measure :math:`\mathcal N_P = \mathcal N(m_P, \Sigma_P)` whose
mean and covariance are those of the features :math:`\psi(X)`, :math:`X \sim P`. Between two Gaussians the
2-Wasserstein distance and the optimal map are explicit:

.. math::
    W_2^2(\mathcal N_P, \mathcal N_1) = |m_P - m_1|^2 + \mathrm{tr}\,\Sigma_P + \mathrm{tr}\,\Sigma_1
        - 2\,\mathrm{tr}\big(\Sigma_1^{1/2} \Sigma_P \Sigma_1^{1/2}\big)^{1/2},
    \qquad
    T(w) = m_1 + A\,(w - m_P),

where the *Bures map* :math:`A = \Sigma_1^{1/2} (\Sigma_1^{1/2} \Sigma_P \Sigma_1^{1/2})^{-1/2} \Sigma_1^{1/2}` is the
positive solution of :math:`A \Sigma_P A = \Sigma_1`. LGT decreases
:math:`F(P) = \tfrac12 W_2^2(\mathcal N_P, \mathcal N_1)`, and the initial velocity of the geodesic from
:math:`\mathcal N_P` to :math:`\mathcal N_1` is the *feature velocity*

.. math::  v_P(w) = (m_1 - m_P) + (A - I)(w - m_P).

A ridge :math:`\gamma` is added to both covariances (:math:`\Sigma \mapsto \Sigma + \gamma I`): this keeps the Bures map
well defined and smooth when the covariances are singular, and is the Tikhonov regularisation of Section 4 of the paper.
"""
from .backend import array_module


def psd_sqrt(S):
    """Square root of a symmetric positive semi-definite matrix (negative eigenvalues from round-off are set to 0)."""
    xp = array_module(S)
    lam, U = xp.linalg.eigh((S + S.T) / 2)
    return (U * xp.sqrt(xp.maximum(lam, 0))) @ U.T


def bures(S, T_sqrt, T_trace, need_map=True):
    r"""Squared Bures distance between covariances ``S`` and ``T``, and the Bures map from ``S`` to ``T``.

    ``T`` is given through its square root and its trace, which are computed once per landmark draw. With
    :math:`M = T^{1/2} S T^{1/2} = V \mathrm{diag}(e) V^\top`,

    .. math::  \mathrm{Bures}^2(S, T) = \mathrm{tr}\,S + \mathrm{tr}\,T - 2 \sum_i e_i^{1/2},
               \qquad A = T^{1/2} V \mathrm{diag}(e^{-1/2}) V^\top T^{1/2}.

    Both covariances carry the ridge, so :math:`e_i \ge \gamma^2 > 0` and :math:`A` is bounded.
    """
    xp = array_module(S)
    M = T_sqrt @ S @ T_sqrt
    e, V = xp.linalg.eigh((M + M.T) / 2)
    e = xp.maximum(e, 1e-300)
    b2 = max(float(xp.trace(S)) + T_trace - 2 * float(xp.sqrt(e).sum()), 0.0)
    A = T_sqrt @ ((V / xp.sqrt(e)) @ V.T) @ T_sqrt if need_map else None
    return b2, A


class TargetLift:
    r"""The Gaussian lift of the data for one set of Nystrom features, and the LGT objective against it.

    Parameters
    ----------
    mean, cov : arrays
        Mean (r) and covariance (r x r) of the lifted data :math:`\psi(y_1), \dots, \psi(y_n)`.
    gamma : float
        Ridge added to both lifted covariances.
    """

    def __init__(self, mean, cov, gamma):
        xp = array_module(cov)
        self.gamma = float(gamma)
        cov = (cov + cov.T) / 2
        cov[xp.diag_indices_from(cov)] += self.gamma
        self.mean, self.cov = mean, cov
        self.cov_sqrt, self.trace = psd_sqrt(cov), float(xp.trace(cov))

    @classmethod
    def from_moments(cls, s1, s2, n, gamma, ridge=0.0):
        r"""Build the lift from the sums :math:`\sum_i \psi_i` and :math:`\sum_i \psi_i \psi_i^\top` over ``n`` points.

        The ridge is ``gamma + ridge * tr(cov)``: an absolute part for numerical safety, and an optional part relative
        to the total variance of the lifted data, which makes the regularisation independent of the scale of the
        features.
        """
        xp = array_module(s2)
        mean = s1 / n
        cov = s2 / n - xp.outer(mean, mean)
        cov = (cov + cov.T) / 2
        g = gamma + (ridge * float(xp.trace(cov)) if ridge else 0.0)
        return cls(mean, cov, g)

    def objective(self, Psi, need_map=False):
        r"""The objective for the lifted particles ``Psi`` (n x r),

        .. math::  F = \tfrac12\big(|m_P - m_1|^2 + \mathrm{Bures}^2(\Sigma_P + \gamma I, \Sigma_1 + \gamma I)\big),

        with the particles' lifted mean and the Bures map when ``need_map``."""
        xp = array_module(Psi)
        n = len(Psi)
        m = Psi.mean(0)
        C = Psi - m
        S = C.T @ C / n
        S[xp.diag_indices_from(S)] += self.gamma
        dm = m - self.mean
        b2, A = bures(S, self.cov_sqrt, self.trace, need_map)
        return 0.5 * (float(dm @ dm) + b2), (m, A)

    def feature_velocity(self, Psi, m, A):
        r"""The feature velocity :math:`v_P(\psi) = (m_1 - m_P) + (A - I)(\psi - m_P)` at every row of ``Psi``."""
        xp = array_module(Psi)
        B = A - xp.eye(len(A))
        return (self.mean - m)[None, :] + (Psi - m) @ B.T

    def coefficients(self, m, A, W):
        r"""Landmark coefficients of the velocity field: :math:`\alpha(z) = a_0 + k_L(z)\, C` (as a row vector).

        Since :math:`\psi(z) = k_L(z) W`, the feature velocity at :math:`\psi(z)`, mapped back to landmark coordinates
        by :math:`W^\top`, is affine in :math:`k_L(z)` (the representer property, Section 3.2 of the paper):

        .. math::  a_0 = \big[(m_1 - m_P) - (A - I) m_P\big]^\top W^\top, \qquad C = W (A - I)^\top W^\top.

        Storing :math:`(a_0, C)` with the landmarks is all that is needed to evaluate the velocity at new points.
        """
        xp = array_module(W)
        B = A - xp.eye(len(A))
        return ((self.mean - m) - m @ B.T) @ W.T, W @ B.T @ W.T
