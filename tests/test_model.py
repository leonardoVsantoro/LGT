"""The LGT flow: first variation and dissipation, and an end-to-end fit on a 2-D target."""
import numpy as np
import pytest

import lgt
from lgt.kernels import nystrom_weights
from lgt.transport import TargetLift

from custom_kernel import LinearMapKernel


def ring(n, seed):
    """Eight Gaussian blobs on a circle of radius 2."""
    rng = np.random.default_rng(seed)
    angle = 2 * np.pi * rng.integers(0, 8, n) / 8
    return 2 * np.stack([np.cos(angle), np.sin(angle)], 1) + 0.15 * rng.standard_normal((n, 2))


def lifted_objective(kernel, sigma, L, Y, gamma):
    """F(X) and the LGT velocity V(X) for fixed landmarks, built from the package's pieces."""
    f = kernel.features(L, sigma)
    W = nystrom_weights(f, L, len(L))
    PY = f.kx(f.block(Y)) @ W
    target = TargetLift.from_moments(PY.sum(0), PY.T @ PY, len(Y), gamma)

    def F(X):
        return target.objective(f.kx(f.block(X)) @ W)[0]

    def V(X):
        K = f.kx(f.block(X))
        _, (m, A) = target.objective(K @ W, need_map=True)
        a0, C = target.coefficients(m, A, W)
        return f.pullback(X, a0[None, :] + K @ C, f.block(X))

    return f, F, V


@pytest.mark.parametrize("kernel, make", [
    (lgt.GaussianKernel(), lambda rng, n: rng.standard_normal((n, 3))),
    (lgt.PatchKernel(3, 2, image_shape=(5, 5)), lambda rng, n: rng.uniform(0, 1, (n, 25))),
])
def test_first_variation_and_dissipation(kernel, make):
    """The velocity is minus the Wasserstein gradient of F in the metric G:
    d/dt F(X + t U) = -mean_i <G V(x_i), U(x_i)>, and for U = V this is -mean |V|_G^2 (the dissipation identity)."""
    rng = np.random.default_rng(0)
    Y, X = make(rng, 60) + 0.5, make(rng, 40)
    f, F, V = lifted_objective(kernel, 1.2, Y[:25], Y, gamma=1e-3)
    Vx = V(X)
    GV = Vx / f.sigma ** 2 if isinstance(kernel, lgt.GaussianKernel) else Vx * f.gdiag[None, :]
    h = 1e-5
    for U in (rng.standard_normal(X.shape), Vx):
        fd = (F(X + h * U) - F(X - h * U)) / (2 * h)
        assert np.isclose(fd, -(GV * U).sum(1).mean(), rtol=1e-5)
    assert np.isclose(-(GV * Vx).sum(1).mean(), -f.metric_norm2(Vx, X, f.block(X)).mean())


def test_fit_and_sample_ring():
    Y, Yheld = ring(1500, seed=1), ring(1500, seed=2)
    model = lgt.LGT(n_stages=4, steps_per_stage=8, n_landmarks=200).fit(Y)
    Z = model.sample(1000, seed=3)
    source_score = lgt.energy_distance(model.source_.sample(1000, seed=3), Yheld)
    assert lgt.energy_distance(Z, Yheld) < 0.1 * source_score
    assert len(model.history_) == 32 and len(model.steps_) == model.stop_ <= 32
    assert all(-1e-9 <= h["lifting_ratio"] <= 1 + 1e-9 for h in model.history_)
    assert np.all(np.diff(model.bandwidths_) < 0)                       # coarse to fine


def test_stored_steps_reproduce_fitted_cloud_and_determinism():
    Y = ring(400, seed=4)
    X0 = lgt.GaussianSource(Y).sample(400, seed=5)
    a = lgt.LGT(n_stages=3, steps_per_stage=4, n_landmarks=80, seed=7, early_stopping=False).fit(Y, X0)
    b = lgt.LGT(n_stages=3, steps_per_stage=4, n_landmarks=80, seed=7, early_stopping=False).fit(Y, X0)
    assert np.array_equal(a.X_, b.X_)
    assert np.allclose(a.transport(X0), a.X_, atol=1e-12)                # generation applies the fitted steps
    assert np.allclose(a.transport(X0, n_steps=5), a.steps_[4](a.transport(X0, n_steps=4)), atol=1e-12)


def test_chunking_does_not_change_results():
    Y = ring(300, seed=6)
    a = lgt.LGT(n_stages=2, steps_per_stage=3, n_landmarks=50, early_stopping=False).fit(Y)
    b = lgt.LGT(n_stages=2, steps_per_stage=3, n_landmarks=50, early_stopping=False)
    b.chunk_bytes, b.cache_bytes = 8 * 50 * 17, 0                       # 17 rows per chunk, no cache
    b.fit(Y)
    assert np.allclose(a.X_, b.X_, atol=1e-10)


def test_fit_iter_and_stage_schedules():
    Y = ring(300, seed=8)
    stages = [lgt.Stage(bandwidth=2.0, steps=1), lgt.Stage(steps=2), lgt.Stage(bandwidth=0.5, steps=3, n_landmarks=30)]
    model = lgt.LGT(stages=stages, n_landmarks=40, keep_steps=False, early_stopping=False)
    steps = list(model.fit_iter(Y))
    assert [s.stage for s in steps] == [0, 1, 1, 2, 2, 2]
    auto = lgt.geometric(lgt.median_distance(Y), 1.0 * lgt.median_nn_distance(Y), 3)[1]
    assert np.allclose(model.bandwidths_, [2.0, auto, 0.5])                 # stage 2 set from the data
    assert [len(s.L) for s in steps] == [40, 40, 40, 30, 30, 30]
    assert model.history_[0]["kernel"] == "GaussianKernel()"
    with pytest.raises(RuntimeError):
        model.transport(Y)
    with pytest.raises(ValueError):
        lgt.LGT(stages=stages, kernel=lgt.GaussianKernel())
    with pytest.raises(TypeError):
        lgt.LGT(kernel=[lgt.GaussianKernel()] * 2).fit(Y)


def test_mixed_representations_and_custom_kernel():
    """A schedule may change the representation from stage to stage, including user-written kernels."""
    Y, Yheld = ring(800, seed=10), ring(800, seed=11)
    custom = LinearMapKernel(np.array([[1.0, 0.5], [0.0, 1.5]]))
    model = lgt.LGT(stages=[lgt.Stage(custom, steps=6), lgt.Stage(custom, steps=6),
                            lgt.Stage(lgt.GaussianKernel(), steps=6), lgt.Stage(lgt.GaussianKernel(), steps=6)],
                    n_landmarks=150, early_stopping=False).fit(Y)
    Z = model.sample(800, seed=1)
    assert lgt.energy_distance(Z, Yheld) < 0.1 * lgt.energy_distance(model.source_.sample(800, seed=1), Yheld)


def test_early_stopping_with_the_copy_rule():
    """fit() keeps the steps up to the last step that passes the copy rule, or the best-scoring one with a score."""
    Y, Yh = ring(600, seed=13), ring(300, seed=14)
    X0 = lgt.GaussianSource(Y).sample(600, seed=5)
    kw = {"n_stages": 4, "steps_per_stage": 6, "n_landmarks": 200, "final_bandwidth": 0.3}
    model = lgt.LGT(**kw).fit(Y, X0, heldout=Yh)
    H = model.history_
    assert model.stop_ == 1 + max(i for i, h in enumerate(H) if h["passes"]) and "score" not in H[0]
    assert not H[-1]["passes"]                                  # run to the end at a fine bandwidth, it copies
    assert len(model.steps_) == model.stop_ < len(H) == 24
    assert np.allclose(model.transport(X0), model.X_, atol=1e-12)   # X_ is the cloud at the selected step
    scored = lgt.LGT(score=lgt.energy_distance, **kw).fit(Y, X0, heldout=Yh)
    H = scored.history_
    assert scored.stop_ == 1 + min((i for i, h in enumerate(H) if h["passes"]), key=lambda i: H[i]["score"])
    unconstrained = lgt.LGT(copy_rule=None, score=lgt.energy_distance, **kw).fit(Y, X0, heldout=Yh)
    assert unconstrained.stop_ == 1 + int(np.argmin([h["score"] for h in unconstrained.history_]))
    with pytest.raises(ValueError):
        lgt.LGT(copy_rule=None)
    everything = lgt.LGT(early_stopping=False, **kw).fit(Y, X0)
    assert everything.stop_ == len(everything.steps_) == 24 and "passes" not in everything.history_[0]
    split = lgt.LGT(n_stages=2, steps_per_stage=2, n_landmarks=50).fit(Y)   # holds out 10% of Y itself
    assert np.isclose(split.source_.mean, Y[np.random.default_rng(0).permutation(600)[60:]].mean(0)).all()


def test_sources():
    """The source can be the moment-matched Gaussian (default), white noise, or any object with a sample method."""
    Y = ring(400, seed=21)
    kw = {"n_stages": 2, "steps_per_stage": 2, "n_landmarks": 50, "early_stopping": False}
    default = lgt.LGT(**kw).fit(Y)
    assert np.allclose(default.source_.mean, Y.mean(0)) and np.allclose(
        default.source_.factor @ default.source_.factor.T, np.cov(Y.T, bias=True))
    white = lgt.LGT(source="standard", **kw).fit(Y)
    assert np.allclose(white.source_.mean, 0) and np.allclose(white.source_.factor @ white.source_.factor.T, np.eye(2))
    assert np.allclose(white.X_, white.transport(np.random.default_rng(10_000).standard_normal((400, 2))))

    class Uniform:
        def sample(self, n, seed=None):
            return np.random.default_rng(seed).uniform(-1, 1, size=(n, 2))

    custom = lgt.LGT(source=Uniform(), **kw).fit(Y)
    assert np.allclose(custom.sample(5, seed=3), custom.transport(Uniform().sample(5, seed=3)))
    with pytest.raises(ValueError):
        lgt.LGT(source="uniform")
    with pytest.raises(TypeError):
        lgt.LGT(source=np.zeros((3, 2)))
    with pytest.raises(ValueError):                      # wrong dimension
        lgt.LGT(source=lgt.GaussianSource(mean=np.zeros(3), cov=np.eye(3)), **kw).fit(Y)


def test_copy_statistics():
    rng = np.random.default_rng(12)
    train, held = rng.standard_normal((500, 3)), rng.standard_normal((500, 3))
    stats = lgt.CopyStatistics(train, held)
    fresh = stats(rng.standard_normal((500, 3)))
    assert 0.85 < fresh["nn"] < 1.15 and fresh["close"] < 0.12 and fresh["passes"]
    copies = stats(train[:400] + 1e-3 * rng.standard_normal((400, 3)))
    assert copies["nn"] < 0.1 and copies["close"] > 0.9 and copies["memorised"] > 0.9 and not copies["passes"]


def test_gpu_matches_cpu():
    cupy = pytest.importorskip("cupy")
    try:
        cupy.zeros(1)
    except Exception:  # pragma: no cover
        pytest.skip("no usable GPU")
    Y = ring(500, seed=9)
    a = lgt.LGT(n_stages=2, steps_per_stage=3, n_landmarks=60).fit(Y)
    b = lgt.LGT(n_stages=2, steps_per_stage=3, n_landmarks=60, device="cuda").fit(Y)
    assert np.allclose(a.X_, b.X_, atol=1e-8)


def test_line_search_does_not_oscillate():
    """At a coarse bandwidth, eight blobs look like a circle; the flow converges to it instead of bouncing across it."""
    model = lgt.LGT(stages=[lgt.Stage(bandwidth=2.8, steps=10)], early_stopping=False).fit(ring(2000, seed=0))
    F = [h["objective"] for h in model.history_]
    assert F[-1] < 0.25 * F[3]                  # with the Armijo constant 1e-4, F stalls from the fourth step on
