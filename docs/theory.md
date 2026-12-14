# The construction behind LGT

This note summarises the mathematical construction implemented in `lgt`, and how it becomes a finite algorithm. Proofs,
assumptions and the experiments are in the paper (Raffo, Santoro and Panaretos, 2026,
[arXiv:2612.06580](https://arxiv.org/abs/2612.06580)).

## Setting

Let $\mathbb P_1$ be the target, known through a training sample $y_1, \dots, y_n \in \mathbb R^d$, and let $P$ be the
current law of a cloud of particles, initially drawn from a source $\mathbb P_0$ (in `lgt`, the Gaussian with the mean
and covariance of the data). Let $k$ be a kernel on $\mathbb R^d$ with RKHS $\mathcal H$ and feature map
$\varphi(x) = k(x, \cdot)$.

## 1. Lift

A law $P$ is represented by the mean $m_P$ and covariance operator $\Sigma_P$ of its features $\varphi(X)$,
$X \sim P$, that is, its kernel mean and covariance embeddings. Together they define a Gaussian measure on
$\mathcal H$, the *Gaussian lift* $\mathcal N_P = \mathcal N(m_P, \Sigma_P)$. For a characteristic kernel,
$W_2(\mathcal N_P, \mathcal N_{\mathbb P_1}) = 0$ only if $P = \mathbb P_1$.

## 2. Transport the lifts

Optimal transport between Gaussian measures is explicit. The optimal map from $\mathcal N_P$ to
$\mathcal N_{\mathbb P_1} = \mathcal N(m_1, \Sigma_1)$ is $\phi \mapsto m_1 + A_P(\phi - m_P)$, where the *Bures map*
$A_P$ is the positive solution of $A \Sigma_P A = \Sigma_1$, and

```math
W_2^2(\mathcal N_P, \mathcal N_{\mathbb P_1}) = \lVert m_P - m_1\rVert^2 + \operatorname{tr}\Sigma_P + \operatorname{tr}\Sigma_1
- 2 \operatorname{tr}\big(\Sigma_1^{1/2}\Sigma_P\Sigma_1^{1/2}\big)^{1/2}.
```

The geodesic between the lifts starts with the *feature velocity*

```math
v_P(\phi) = (m_1 - m_P) + (A_P - I)(\phi - m_P),
```

an affine field on $\mathcal H$ that prescribes where every lifted point should move. The mean term shifts the cloud;
the covariance term moves different points differently, contracting or spreading the cloud where the data require it.

## 3. Pull back by forward matching

The particles live in $\mathbb R^d$. A particle moving with velocity $u$ moves its feature with velocity
$D\varphi(x)u$, so each particle takes the velocity whose effect on its feature best matches the prescribed one:

```math
b_P(x) = \arg\min_{u \in \mathbb R^d} \big\lVert D\varphi(x)\,u - v_P(\varphi(x)) \big\rVert^2 = G(x)^{-1} D\varphi(x)^{*}\, v_P(\varphi(x)),
\qquad G(x) = D\varphi(x)^{*} D\varphi(x).
```

<p align="center"><img src="../figures/forward_matching.png" width="820" alt="Forward matching and the lifting ratio"></p>

Geometrically, $D\varphi(x)\,b_P(x)$ is the orthogonal projection of $v_P(\varphi(x))$ on the tangent space of the
embedded data manifold $\varphi(\mathbb R^d)$, whose Riemannian metric is $G$: the tangential part of the prescribed
displacement is realised, the normal part is lost. The *lifting ratio*

```math
\eta_P(x) = \frac{\lVert b_P(x)\rVert_{G(x)}^2}{\lVert v_P(\varphi(x))\rVert^2} = \cos^2\theta_P(x) \in [0, 1]
```

is the fraction that is realised, $\theta_P(x)$ being the angle between the prescribed displacement and the tangent
space. A linear kernel has a flat feature manifold and lifting ratio one, but its lift only sees means and
covariances; a characteristic kernel sees the whole distribution, at the price of a curved manifold and a lifting
ratio below one.

## 4. Re-lift: a Wasserstein gradient flow

Since part of the prescribed displacement is lost, a single step does not reach the target. The particles take a small
step, the lift is recomputed, and so on. In continuous time, $\dot X_\tau = b_{P_\tau}(X_\tau)$ with
$P_\tau = \operatorname{Law}(X_\tau)$ is the Wasserstein gradient flow, in the metric $G$, of

```math
F(P) = \tfrac12 W_2^2\big(\mathcal N_P, \mathcal N_{\mathbb P_1}\big),
```

and along it

```math
\frac{d}{d\tau} F(P_\tau) = -\int \lVert b_{P_\tau}\rVert_G^2 \, dP_\tau = -2\,\bar\eta(P_\tau)\, F(P_\tau),
```

where $\bar\eta$ is the lifting ratio averaged over the particles, weighted by the squared length of their prescribed
displacements: the lifting ratio is the instantaneous rate of decay of the objective. This holds formally for the exact
flow; with a ridge $\gamma > 0$ on both covariances the paper proves the identity rigorously, with an explicit
correction factor.

## From the flow to the algorithm

**Nyström features.** Before every step, $M$ landmarks $\ell_1, \dots, \ell_M$ are drawn from the training data and
$\varphi$ is replaced by its projection on the span of their features, with coordinates
$\psi(x) = K_{LL}^{-1/2} k_L(x) \in \mathbb R^M$, $k_L(x) = (k(x, \ell_l))_l$. The lifts become means and covariances
in $\mathbb R^M$, and the Bures map an $M \times M$ matrix. With landmarks drawn afresh at every step, the expected step
is the steepest-descent direction of the objective averaged over landmark draws: a stochastic gradient method in the
Wasserstein sense, in which the landmarks play the role of a mini-batch.

**Explicit velocity.** The feature velocity, mapped back to landmark coordinates, is affine in $k_L(z)$, so the
velocity at any point is

```math
b(z) = G^{-1} \sum_{l=1}^M \alpha_l(z)\, \nabla_z k(z, \ell_l), \qquad \alpha(z) = a_0 + C\, k_L(z),
```

with $a_0 \in \mathbb R^M$ and $C \in \mathbb R^{M \times M}$ computed from the two lifts and the Bures map. For the
Gaussian kernel, $G = \sigma^{-2} I$ and a step of length $\tau$ is an explicit signed mixture of landmarks,
$z \mapsto (1 - \sum_l w_l(z))\, z + \sum_l w_l(z)\, \ell_l$ with $w_l(z) = \tau\, \alpha_l(z)\, k(z, \ell_l)$. Replacing
the Bures map by the identity gives back the MMD flow of the same kernel; the covariance part makes the weights depend
on $z$. For the patch kernel, $G$ is diagonal, proportional to the number of patches that cover each pixel.

**Steps.** A stored step is $(\ell, a_0, C, \tau)$: generation applies the stored steps to fresh noise, in order. The
step length is chosen by Armijo backtracking on the objective of the current landmarks, starting from twice the
previous length and capped so that no particle moves farther than the kernel's length scale.

**Coarse to fine.** The bandwidth decreases over stages, geometrically, from the median distance between data points
to a multiple of the median nearest-neighbour distance. Wide kernels place the cloud; narrow ones resolve detail. The
representation itself may also change between stages (for images, from whole images to patches): within a stage the
flow is the one above, for that stage's kernel and its metric, and each stage starts from where the previous one
left the cloud.

**Cost.** With $N$ particles and $n$ data points in $\mathbb R^d$, a step costs $O(M(N + n)d)$ kernel evaluations,
$O(M^2(N + n))$ for the two covariances and $O(M^3)$ for the eigendecompositions; evaluating a stored step at a new
point costs $O(Md + M^2)$.

## Memorisation and explicit regularisation

With a characteristic kernel the objective vanishes only at the empirical distribution of the training sample, so the
unregularised flow memorises it, much as the exact flow-matching field does. LGT is regularised explicitly, by choices
that can be interpreted and tuned: the finest bandwidth and the stopping step, the number of landmarks and the fact
that they are redrawn, a ridge or entropic penalty on the transport of the covariances (as the ridge grows, LGT tends to
the means-only MMD flow; `lgt` implements the ridge), and the kernel, that is, the representation on which the
transport acts. How these choices govern memorisation and generalisation is the subject of a companion paper in
preparation.
