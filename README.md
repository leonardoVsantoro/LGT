# Lifted Gaussian Transport

*Generative flows from kernel embeddings and Gaussian optimal transport.*

Lifted Gaussian Transport (LGT) is a framework for generative modelling based on kernel embeddings and Gaussian optimal
transport. It lifts the empirical distribution of the data and the current state of the flow (initially a
reference noise distribution), to Gaussian measures in a reproducing kernel Hilbert space. An explicit transport between these
measures induces a velocity field in the data space, which defines the flow.

The updates are available in closed form and require only kernel evaluations and linear algebra. The kernel
representation can vary across the flow, so that different kernels and feature maps are combined within a single
generative process.

> Luca Raffo, Leonardo V. Santoro and Victor M. Panaretos. *Generative Flows via Lifted Gaussian Transport.* 2026.
> [arXiv:2612.06580](https://arxiv.org/abs/2612.06580)

<p align="center"><img src="figures/lgt_overview.jpg" width="900" alt="One step of LGT: lift, transport, pull back, repeat"></p>

## Installation

```bash
git clone https://github.com/leonardoVsantoro/LGT.git
cd LGT
pip install -e .                  # core: NumPy only
pip install -e ".[gpu]"           # optional: CuPy for CUDA 12 (for CUDA 11: pip install cupy-cuda11x instead)
pip install -e ".[latent]"        # optional: PyTorch, for the learned representations in lgt.latent
```

## Quick start

```python
import lgt

model = lgt.LGT().fit(Y)               # Y: n x d array
samples = model.sample(1000, seed=0)
```

By default, the flow uses 8 stages of 10 steps with a Gaussian kernel, with bandwidths decreasing geometrically from
the median pairwise distance to the median nearest-neighbour distance, and 10% of the data is held out for
[early stopping](#early-stopping). The flow starts from the Gaussian with the mean and covariance of the training data;
`source="standard"` (N(0, I)) or any object with a `sample(n, seed)` method can replace it
([source distribution](docs/api.md#the-source-distribution)). `LGT(device="cuda")` runs on a GPU through CuPy.

## Representations and schedules

A flow is specified by a schedule of *stages*, each defining a kernel, its hyperparameters, and the number of steps:

```python
from lgt.latent import EncoderKernel, train_autoencoder

ae = train_autoencoder(images, image_shape=(28, 28))
p14, p7 = lgt.PatchKernel(14, 7), lgt.PatchKernel(7, 3)

stages = [
    lgt.Stage(EncoderKernel(ae), steps=10),
    lgt.Stage(p14, steps=10),
    lgt.Stage(p7, steps=20),
]
model = lgt.LGT(stages=stages, device="cuda").fit(images)
```

Unless specified in `lgt.Stage(kernel, bandwidth=...)`, the bandwidth of stage $j$ of $J$ is chosen automatically as
position $j$ of a geometric sequence between the coarse and fine scales of that stage's kernel (median pairwise and
nearest-neighbour distances). Available representations:

* `lgt.GaussianKernel()`: Gaussian kernel on whole vectors.
* `lgt.PatchKernel(size, stride)`: average of Gaussian kernels between corresponding overlapping image patches.
* `lgt.latent.EncoderKernel(autoencoder)`: Gaussian kernel on the codes of a trained encoder (experimental; requires
  PyTorch).
* User-defined kernels: see [Writing your own kernel](docs/api.md#writing-your-own-kernel).

A flow on autoencoder codes: `ae.decode(lgt.LGT().fit(ae.encode(images)).sample(1000))`.

## Image generation

[`examples/qmnist.py`](examples/qmnist.py) runs LGT on QMNIST digits in pixel space:

```bash
python examples/qmnist.py --device cuda --schedule coarse-to-fine        # ten digits
python examples/qmnist.py --device cuda --schedule patches --digit 3     # the digit 3
```

The figure shows the first 64 samples, uncurated, of seed 0 of the paper's runs with these two schedules and their
settings: the coarse-to-fine patch kernel (a Gaussian kernel on whole images, then 14 x 14, 10 x 10 and 7 x 7 patches)
on 20,000 images of the ten digits, and 5 x 5 patches on 9,000 images of the digit 3. No neural network is involved.
The paper selects the stopping step with the copy rule and the Fréchet distance in the features of a classifier
(here steps 76 and 80 of 80); without such a score, the script keeps the last step that passes the copy rule.
Fréchet distances and comparisons with neural networks are in the paper.

<p align="center"><img src="figures/qmnist.png" width="900" alt="Uncurated LGT samples of QMNIST digits"></p>

The script also implements `encoder` (the schedule above) and `latent` (a flow on autoencoder codes).

## Tuning

Each step uses a Nyström approximation with $M$ landmarks drawn from the data. With $n$ particles and $N$ data points,
a step costs $O((n + N) M)$ kernel evaluations and $O(M^3)$ linear algebra.

| Argument | Default | Effect |
|---|---|---|
| `n_landmarks` | `500` | Number of landmarks $M$, redrawn at every step. Larger $M$: higher-rank approximation, at higher cost. Smaller $M$: stronger implicit regularisation. Can be set per stage. |
| `ridge` | `0` | Ridge added to both lifted covariances, as a fraction of the trace of the lifted data covariance. Regularises the Bures map; large values reduce the update to mean matching (an MMD flow). |
| `final_bandwidth` | `1.0` | Final bandwidth, in units of the median nearest-neighbour distance. Smaller values: less smoothing, earlier memorisation. |
| `n_stages`, `steps_per_stage` | `8`, `10` | Length of the default schedule. |

## Early stopping

With fine bandwidths, the flow eventually reproduces the training points. By default `fit` holds out 10% of the data
and stops at the last step that passes the copy rule of the paper, which compares the nearest-neighbour distances of
generated and held-out samples to the training set.

```python
model = lgt.LGT(copy_rule=(0.95, 0.10)).fit(Y, heldout=Y_val)
model.stop_                            # selected step; per-step statistics in model.history_
```

`early_stopping=False` runs the full schedule. Definitions and further options:
[API reference](docs/api.md#early-stopping).

## More examples

[`examples/toy_2d.py`](examples/toy_2d.py): the default flow on three two-dimensional targets. Columns: data; samples
at the selected step; samples at the end of the schedule; energy distance to held-out data and nn-ratio at every step
(grey: stage boundaries; dotted: threshold 0.95). At the final step, approximately one third of the samples are
classified as close copies.

<p align="center"><img src="figures/toy_2d.png" width="900" alt="LGT on three two-dimensional targets"></p>

## Documentation

* [`docs/api.md`](docs/api.md): API reference, early stopping, custom kernels.
* [`docs/theory.md`](docs/theory.md): the construction and the resulting algorithm.
* [`examples/minimal.py`](examples/minimal.py): a minimal NumPy implementation (Gaussian kernel, Nyström features,
  ridge).

Tests: `pip install -e ".[test]" && pytest`.

## Citation

```bibtex
@article{raffo2026lgt,
  title   = {Generative Flows via Lifted Gaussian Transport},
  author  = {Raffo, Luca and Santoro, Leonardo V. and Panaretos, Victor M.},
  journal = {arXiv preprint arXiv:2612.06580},
  year    = {2026}
}
```

## Licence

MIT (see [LICENSE](LICENSE)).
