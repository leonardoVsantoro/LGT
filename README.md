# Lifted Gaussian Transport

<p align="center"><img src="figures/digits.gif" width="200" alt="LGT turning noise into handwritten digits, one at a time"></p>

*Generative flows from kernel embeddings and Gaussian optimal transport.*

Lifted Gaussian Transport (LGT) is a framework for generative modelling based on kernel embeddings and Gaussian optimal
transport. It lifts the empirical distribution of the data and the current state of the flow (initially a
reference noise distribution), to Gaussian measures in a reproducing kernel Hilbert space. An explicit transport between these
measures induces a velocity field in the data space, which defines the flow.

The updates are available in closed form and require only kernel evaluations and linear algebra (no optimisation/training is required!). The kernel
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

[`examples/qmnist.py`](examples/qmnist.py) fits LGT to QMNIST digits:

```bash
python examples/qmnist.py --device cuda --schedule coarse-to-fine     # pixel space
python examples/qmnist.py --device cuda --schedule latent             # autoencoder codes
```

The figure shows the first 64 samples, uncurated, of seed 0 of the paper's runs on 20,000 images of the ten digits:
in pixel space with the coarse-to-fine patch kernel (a Gaussian kernel on whole images, then 14 x 14, 10 x 10 and
7 x 7 patches), and on the codes of an autoencoder with a Gaussian kernel.

<p align="center"><img src="figures/qmnist.png" width="900" alt="Uncurated LGT samples of QMNIST digits"></p>

Results of the paper on the ten digits, over five seeds, with wall-clock fitting times on one NVIDIA H100:

| | Test FD | Precision | Recall | Close copies | Fit |
|---|---|---|---|---|---|
| LGT, pixel space | 8.5 ± 0.5 | 0.89 | 0.97 | 8.6% | 38 s |
| LGT, autoencoder codes | 6.5 ± 1.0 | 0.93 | 0.96 | 6.9% | 25 s, of which 19 s for the autoencoder |
| Real training images | 5.6 | 0.95 | 0.95 | | |

FD is the Fréchet distance in the features of a LeNet classifier (lower is better); fresh samples from the data
distribution give about 5% close copies. In the paper, flow-matching and diffusion U-Nets reach a test FD of about 6
in pixel space, after 36 to 78 minutes of training on the same GPU. The script also implements the schedules
`patches` and `encoder`.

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

Run long enough, the flow reproduces its training points (i.e. LGT suffers from the usual memorisation problem typical of generative flows). Regularisation and early stopping prevent this. By default `fit` holds out 10% of the data
and stops at the last step that passes the copy rule of the paper: samples must be no closer to the training points than
held-out data are. Precisely, the median distance from a sample to its nearest training point must be at least 0.95
times the same median for held-out points, and at most 10% of the samples may be nearer to a training point than 95% of
held-out points are.

```python
model = lgt.LGT(copy_rule=(0.95, 0.10)).fit(Y, heldout=Y_val)
model.stop_                            # selected step; per-step statistics in model.history_
```

`early_stopping=False` runs the full schedule. Definitions and further options:
[API reference](docs/api.md#early-stopping).

## More examples

[`examples/toy_2d.py`](examples/toy_2d.py): the default flow on three two-dimensional targets. Columns: data; fresh
noise moving through the fitted steps up to the step selected by early stopping (interpolated between steps for
display); energy distance to held-out data and nn-ratio at every step of the schedule (grey: stage boundaries;
dotted: threshold 0.95; dashed: the selected step). Past the selected step, the nn-ratio keeps falling as the flow
starts to reproduce training points.

<p align="center"><img src="figures/toy_2d.gif" width="860" alt="LGT on three two-dimensional targets, animated"></p>

## Documentation

* [`docs/api.md`](docs/api.md): API reference, early stopping, custom kernels.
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
