r"""Optimal transport between Gaussian lifts, in Nystrom coordinates.

The *Gaussian lift* of a law P is the Gaussian measure N_P = N(m_P, Σ_P) whose mean and covariance are those of the
features ψ(X), X ~ P. Between two Gaussians the 2-Wasserstein distance and the optimal map are explicit:

    W_2²(N_P, N_1) = |m_P - m_1|² + tr Σ_P + tr Σ_1 - 2 tr (Σ_1^(1/2) Σ_P Σ_1^(1/2))^(1/2),
    T(w) = m_1 + A (w - m_P),

where the *Bures map* A = Σ_1^(1/2) (Σ_1^(1/2) Σ_P Σ_1^(1/2))^(-1/2) Σ_1^(1/2) is the positive solution of
A Σ_P A = Σ_1. LGT decreases F(P) = ½ W_2²(N_P, N_1), and the initial velocity of the geodesic from N_P to N_1 is the
*feature velocity*

    v_P(w) = (m_1 - m_P) + (A - I)(w - m_P).

A ridge γ is added to both covariances (Σ ↦ Σ + γ I): this keeps the Bures map well defined and smooth when the
covariances are singular, and is the Tikhonov regularisation of Section 4 of the paper.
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
    M = T^(1/2) S T^(1/2) = V diag(e) Vᵀ,

        Bures²(S, T) = tr S + tr T - 2 Σ_i e_i^(1/2),     A = T^(1/2) V diag(e^(-1/2)) Vᵀ T^(1/2).

    Both covariances carry the ridge, so e_i ≥ γ² > 0 and A is bounded.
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
        Mean (r) and covariance (r x r) of the lifted data ψ(y_1), …, ψ(y_n).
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
        r"""Build the lift from the sums Σ_i ψ_i and Σ_i ψ_i ψ_iᵀ over ``n`` points.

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

            F = ½(|m_P - m_1|² + Bures²(Σ_P + γ I, Σ_1 + γ I)),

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
        r"""The feature velocity v_P(ψ) = (m_1 - m_P) + (A - I)(ψ - m_P) at every row of ``Psi``."""
        xp = array_module(Psi)
        B = A - xp.eye(len(A))
        return (self.mean - m)[None, :] + (Psi - m) @ B.T

    def coefficients(self, m, A, W):
        r"""Landmark coefficients of the velocity field: α(z) = a_0 + k_L(z) C (as a row vector).

        Since ψ(z) = k_L(z) W, the feature velocity at ψ(z), mapped back to landmark coordinates by Wᵀ, is affine in
        k_L(z) (the representer property, Section 3.2 of the paper):

            a_0 = [(m_1 - m_P) - (A - I) m_P]ᵀ Wᵀ,     C = W (A - I)ᵀ Wᵀ.

        Storing (a_0, C) with the landmarks is all that is needed to evaluate the velocity at new points.
        """
        xp = array_module(W)
        B = A - xp.eye(len(A))
        return ((self.mean - m) - m @ B.T) @ W.T, W @ B.T @ W.T
