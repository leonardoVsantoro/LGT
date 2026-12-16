# API reference

Everything is in the `lgt` package; the learned representations, which need PyTorch, are in `lgt.latent`. Arrays are
NumPy arrays, one point per row; with `device="cuda"` the computations run on the GPU through CuPy, and CuPy arrays
can be passed and returned as well.

## The model

### `lgt.LGT`

```python
lgt.LGT(stages=None, kernel=None, source="gaussian", n_stages=8, steps_per_stage=10, n_landmarks=500,
        final_bandwidth=1.0, ridge=0.0, early_stopping=True, copy_rule=(0.95, 0.10), holdout=0.1, n_probe=2000,
        score=None, seed=0, device="cpu", keep_steps=True, verbose=False)
```

| Argument | Meaning |
|---|---|
| `stages` | the schedule: a list of `lgt.Stage`. Without it, `n_stages` stages of `kernel` with `steps_per_stage` steps |
| `kernel` | the kernel of every stage when `stages` is not given (default `lgt.GaussianKernel()`) |
| `source` | the source distribution: `"gaussian"` (default; the Gaussian with the mean and covariance of the training data), `"standard"` (N(0, I)), or any object with a `sample(n, seed=None)` method returning an n × d array ([below](#the-source-distribution)) |
| `n_landmarks` | Nyström landmarks drawn from the data before every step (a stage may override it) |
| `final_bandwidth` | for bandwidths set from the data: the last one, as a multiple of the median nearest-neighbour distance |
| `ridge` | ridge on both lifted covariances, as a fraction of the trace of the data's lifted covariance |
| `early_stopping` | select the stopping step on held-out data with the copy rule (below); `False`: use the whole schedule |
| `copy_rule` | `(nn_min, close_max)`: a step passes when its nn-ratio is at least `nn_min` and its rate of close copies at most `close_max`; `None`: select on the score alone (needs a `score`) |
| `holdout` | fraction of the data set aside for early stopping when `fit` gets no held-out data |
| `n_probe` | number of draws from the source pushed through the flow and scored after every step |
| `score` | `score(Z, heldout) -> float`, lower is better, recorded at every step; if given, the passing step with the lowest score is kept instead of the last passing step (default `None`) |
| `seed` | seed of the landmark draws and of the held-out split; the default training cloud is drawn from the source with seed `10000 + seed`, the probe with seed `20000 + seed` |
| `device` | `"cpu"` (NumPy) or `"cuda"` (CuPy) |
| `keep_steps` | store the fitted steps, which `sample` and `transport` need (each holds the landmarks and an M × M matrix) |
| `verbose` | print one line per step |

Methods:

* `fit(Y, X0=None, heldout=None)`: fit on the data `Y` (n × d), moving the cloud `X0` (default: n draws from the
  source, the Gaussian with the mean and covariance of the training data). With early stopping, `heldout` holds data
  from the same distribution, not used for training (default: a fraction `holdout` of `Y`, drawn at random). Returns
  the model.
* `fit_iter(Y, X0=None, heldout=None)`: the same, as a generator that yields each `Step` as soon as it is fitted, for
  monitoring or custom stopping rules; once it is exhausted the model is the same as after `fit`. Time spent in the
  caller's loop is not counted in the recorded fitting time.
* `sample(n, seed=None, n_steps=None)`: `n` draws from the source pushed through the first `n_steps` stored steps
  (all by default).
* `transport(Z, n_steps=None)`: the same for given points `Z`.

Attributes after fitting:

* `schedule_`: the stages actually used, with every bandwidth and landmark count filled in; `bandwidths_`: their
  bandwidths.
* `steps_`: the stored steps, up to the selected one; `stop_`: their number.
* `history_`: one dict per fitted step, including those after `stop_`, with `stage`, `step`, `kernel`, `sigma`,
  `objective` (the transport objective before the step, at the current landmarks), `lifting_ratio` (the fraction of
  the prescribed feature displacement that the step realises), `tau` (step length), `rank` (of the Nyström features)
  and `time` (cumulative seconds of fitting, without the monitoring). With early stopping, also `nn` (nn-ratio),
  `close` (rate of close copies), `memorised` and `passes` for the probe after the step, and `score` if a score is
  given.
* `source_`: the source used, with a `sample(n, seed=None)` method; `X_`: the fitted cloud after `stop_` steps.

Memory: kernel evaluations are processed in chunks, so memory stays bounded for large clouds and patch kernels. The
budgets are the attributes `chunk_bytes` and `cache_bytes` (by default 0.5 GB and 2 GB on a CPU, and fractions of the
free memory on a GPU).

### The source distribution

The flow starts from draws of the source: `n` draws (seed `10000 + seed`) for the training cloud, unless `fit` gets
`X0`, and fresh draws for `sample`. The options:

```python
lgt.LGT()                                    # source="gaussian": mean and covariance of the training data
lgt.LGT(source="standard")                   # N(0, I)
lgt.LGT(source=lgt.GaussianSource(mean=m, cov=S))
lgt.LGT(source=my_source)                    # my_source.sample(n, seed=None) -> n x d array
```

Since the velocity at a point is a kernel-weighted combination over the landmarks, points far from the data relative
to the bandwidth hardly move: with `"standard"` or a custom source, the data should be on a comparable scale, or the
first bandwidths large enough.

### Early stopping

Run long enough, the flow reproduces its training points, as other generative models fitted to an empirical distribution
do, flow matching among them. Besides the explicit regularisation (the representation, the last bandwidth
`final_bandwidth`, the number of landmarks `n_landmarks`, the `ridge`), the stopping step is chosen on held-out data
with the *copy rule* of the paper.

The probe, `n_probe` draws from the source, is pushed through every step as it is fitted and compared with the
held-out data (`heldout`, or a fraction `holdout` of the data). A step passes the rule when

* its *nn-ratio*, the median distance from a sample to its nearest training point over the same median for held-out
  points, is at least `copy_rule[0]` (default 0.95; about 1 for new draws from the data), and
* its rate of *close copies*, samples nearer to a training point than 95% of held-out points are, is at most
  `copy_rule[1]` (default 0.10; about 5% for new draws from the data).

The model keeps the steps up to the last step that passes or, with a `score`, up to the passing step with the lowest
score; if none passes, it keeps all the steps and warns. The flow still runs through the whole schedule, so that
`history_` shows where copying sets in. `copy_rule=None` selects on the score alone, and `early_stopping=False` runs
the whole schedule on all the data.

A score, `score(Z, heldout) -> float` with lower better, is also a convergence diagnostic. `lgt.energy_distance` works
in low dimension; in high dimension, generic distances between samples mostly compare means and covariances and can
rank the Gaussian source above later steps, so for images use a distance in the features of a classifier, as the
paper does (the Fréchet distance). The objective and the lifting ratio in `history_` are measured in each stage's own
representation, so they jump at stage boundaries; the score and the copy statistics are measured in data space and
can be compared across the whole flow. `lgt.CopyStatistics` (below) computes the same statistics for any samples. A companion paper on
memorisation and generalisation in LGT is in preparation.

### `lgt.Stage`

```python
lgt.Stage(kernel=None, bandwidth=None, steps=10, n_landmarks=None)
```

One stage of the schedule: a representation (`kernel`, default `GaussianKernel()`), a `bandwidth`, a number of
`steps`, and optionally its own number of landmarks. A stage without a bandwidth gets one from the data: stage `j` of
`J` takes position `j` of the geometric schedule from the kernel's coarse scale (the median distance between data
points, as the kernel measures them) down to `final_bandwidth` times its fine scale (the median nearest-neighbour
distance). Kernels of different types or parameters therefore get bandwidths on their own scales. Reuse one kernel
object across stages, so that its scales are estimated once.

### `lgt.Step`

A fitted step, the map `z ↦ z + tau * b(z)`: calling `step(Z)` applies it, `step.velocity(Z)` gives `b`, and
`step.info` holds its record in `history_`. It stores the landmarks `L`, the coefficients `a0` and `C` of the velocity
field, the step length `tau`, its `kernel` and its bandwidth `sigma`.

## Kernels

* `lgt.GaussianKernel()`: $k(x, y) = \exp(-\lVert x - y\rVert^2 / 2\sigma^2)$ on whole vectors.
* `lgt.PatchKernel(size, stride, image_shape=(28, 28))`: the average of Gaussian kernels on overlapping
  `size × size` patches, placed every `stride` pixels with the last ones flush with the border, each compared with the
  same position in the other image. Images are stored one per row, row-major, with `image_shape` either `(H, W)` or
  `(H, W, C)`. `PatchKernel(28, 28)` on 28 × 28 images is the Gaussian kernel on whole images. Its scales are
  estimated on patches that are not identically zero.
* `lgt.latent.EncoderKernel(encoder, data_weight=0.1, data_bandwidth=1.0)`: experimental, see below.

### Writing your own kernel

A kernel is two small classes. A `lgt.Kernel` describes the representation up to its bandwidth; its
`features(L, sigma)` method returns a `lgt.FeatureMap`, the kernel at bandwidth `sigma` against the landmarks `L`,
which is what a step uses. A `FeatureMap` implements four methods:

| Method | Returns |
|---|---|
| `block(X)` | kernel data for the rows of `X`, computed once per chunk and passed to the three methods below |
| `kx(block)` | the n × M kernel values $k(x_i, \ell_l)$ |
| `pullback(X, A, block)` | the n × d velocities $G(x_i)^{-1} \sum_l A_{il} \nabla_x k(x_i, \ell_l)$, for coefficients `A` (n × M) |
| `metric_norm2(V, X, block)` | $v_i^\top G(x_i)\, v_i$ for every row of `V` |

and sets two attributes: `length`, the displacement that changes a point's feature by about one unit (it caps the
step length), and `row_bytes`, the memory taken by one row of `block`. Here
$G(x) = \partial_x \partial_y k(x, y)|_{y=x}$ is the metric that the kernel induces; `pullback` is the only place
where the kernel's gradient and metric enter. `Kernel.scales(Y)` returns the two ends of the default bandwidth
schedule; by default the median distance and the median nearest-neighbour distance of `Y`.

For instance, a Gaussian kernel after a fixed invertible linear map $P$:

```python
import numpy as np
import lgt
from lgt.utils import sqdist

class LinearMapKernel(lgt.Kernel):
    """k(x, y) = exp(-|P(x - y)|^2 / 2 sigma^2)."""
    def __init__(self, P):
        self.P = np.asarray(P, dtype=float)

    def scales(self, Y):                                   # bandwidths from distances in the mapped coordinates
        Z = np.asarray(Y) @ self.P.T
        return lgt.median_distance(Z), lgt.median_nn_distance(Z)

    def features(self, L, sigma):
        return LinearMapFeatures(self.P, L, sigma)

class LinearMapFeatures(lgt.FeatureMap):
    def __init__(self, P, L, sigma):
        self.P, self.L, self.sigma, self.PL = P, L, float(sigma), L @ P.T
        self.length = self.sigma / np.linalg.norm(P, 2)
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

model = lgt.LGT(kernel=LinearMapKernel(P)).fit(Y)
```

A correct `FeatureMap` satisfies $\langle G\, \mathrm{pullback}(X, A), U\rangle = \frac{d}{dt} \sum_l A_l k(x + tU, \ell_l)$
for every direction $U$. The test suite checks this by finite differences for every kernel of the package and for
this example (`tests/test_kernels.py`), and the same test can be pointed at a new kernel.

## Learned representations (`lgt.latent`, needs PyTorch)

* `train_autoencoder(X, latent_dim=16, image_shape=None, width=32, val_fraction=0.1, max_epochs=300, patience=15,
  batch_size=128, lr=1e-3, code_noise=0.05, seed=0, device=None, verbose=False)`: trains an autoencoder by
  reconstruction, with early stopping on a random validation split. Images (`image_shape` given, sides divisible by
  4) get a small convolutional network, other data a fully connected one. Data in [0, 1] are fitted with the binary
  cross-entropy, other data are standardised and fitted with the squared error. During training, a little noise on the
  codes keeps the decoder smooth between training codes.
* `Autoencoder`: the returned network, with NumPy methods `encode(X)` and `decode(Z)`. To fit LGT in its latent space:
  `ae.decode(lgt.LGT().fit(ae.encode(X)).sample(n))`.
* `EncoderKernel(encoder, data_weight=0.1, data_bandwidth=1.0, batch_size=1000)` (experimental, not in the paper's
  experiments): the kernel
  $k(x, y) = \exp(-\lVert\psi(x) - \psi(y)\rVert^2 / 2\sigma^2) + \lambda \exp(-\lVert x - y\rVert^2 / 2\sigma_0^2)$,
  with $\psi$ the encoder of an `Autoencoder` (or any torch module mapping rows to codes). The particles stay in data
  space; the encoder only decides what counts as similar. The data-space term (weight $\lambda$ = `data_weight`,
  bandwidth $\sigma_0$ = `data_bandwidth` times the median distance between landmarks) keeps the kernel
  characteristic and its metric $G = J^\top J/\sigma^2 + (\lambda/\sigma_0^2) I$ invertible, where $J$ is the
  encoder's Jacobian; the solve with $G$ is reduced to the code dimension by the Woodbury identity. The stage
  bandwidth $\sigma$ applies to the codes. Each step computes the encoder's Jacobian at every particle (one backward
  pass per code dimension).

## Utilities

* `lgt.CopyStatistics(train, heldout, nn_min=0.95, close_max=0.10)`: calling it on samples `Z` returns `nn` (median
  distance from a sample to its nearest training point, divided by the same median for the held-out points), `close`
  (fraction of samples closer to a training point than 95% of held-out points are), `memorised` (fraction with
  $d_1 < d_2/3$, $d_1 \le d_2$ the distances to the two nearest training points), and `passes`, the copy rule of the
  paper with the thresholds `nn_min` and `close_max`.
* `lgt.sliced_wasserstein(X, Y, n_projections=200, n_quantiles=1000, seed=0)`: sliced 2-Wasserstein distance between
  two samples (of possibly different sizes).
* `lgt.energy_distance(X, Y)`: unbiased energy distance (it can be slightly negative for two samples of one law).
* `lgt.median_distance(Y)`, `lgt.median_nn_distance(Y)`, `lgt.geometric(first, last, n)`: the scales and the
  geometric spacing of the default schedule.

## Development

```
lgt/            model.py (LGT, Stage, Step, GaussianSource), kernels.py (Kernel, FeatureMap, Gaussian and patch
                kernels, Nyström features), transport.py (Gaussian lifts, Bures map), latent.py (autoencoder,
                encoder kernel), utils.py (scales, two-sample scores, copy statistics), backend.py (NumPy / CuPy)
examples/       toy_2d.py, qmnist.py, minimal.py (the algorithm from scratch in NumPy)
tests/          the mathematics (Bures map, transport identities, pull-back against finite differences, first
                variation of the objective), the kernels, schedules, end-to-end fits, the learned representations
```

```bash
pip install -e ".[test]"
pytest     # the GPU test runs when CuPy finds a GPU; the lgt.latent tests when PyTorch is installed
```
