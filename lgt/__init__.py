"""Lifted Gaussian Transport (LGT): generative flows with closed-form velocity fields, from kernel embeddings and
Gaussian optimal transport.

    import lgt
    model = lgt.LGT().fit(Y)          # Y: n x d training data
    samples = model.sample(1000)      # fresh noise pushed through the fitted flow

Use ``LGT(device="cuda")`` to run on an NVIDIA GPU (needs CuPy), and ``lgt.latent`` (needs PyTorch) to fit LGT in the
latent space of an autoencoder. See README.md for the method and the examples, and the paper: Raffo, Santoro and
Panaretos (2026), "Generative Flows via Lifted Gaussian Transport".
"""
from .kernels import FeatureMap, GaussianKernel, Kernel, PatchKernel
from .model import LGT, GaussianSource, Stage, Step
from .transport import TargetLift, bures
from .utils import (CopyStatistics, energy_distance, geometric, median_distance, median_nn_distance,
                    sliced_wasserstein)

__version__ = "0.1.0"

__all__ = ["LGT", "Stage", "Step", "GaussianSource", "Kernel", "FeatureMap", "GaussianKernel", "PatchKernel",
           "CopyStatistics", "sliced_wasserstein", "energy_distance", "TargetLift", "bures", "geometric",
           "median_distance", "median_nn_distance"]
