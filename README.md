
# Physics-Informed Neural Networks for Inverse Problems

**Recovering unknown physical parameters from sparse, noisy data with PINNs**

---

## Overview

This repository is a small collection of **Physics-Informed Neural Networks (PINNs)** that solve **inverse problems**: given noisy "experimental" measurements and the *form* of a governing equation, the network simultaneously

1. learns the solution field, and
2. identifies an **unknown physical coefficient** hidden in the equation.

Each notebook follows the same recipe. Synthetic observations are generated from an analytical solution with a known "true" parameter and corrupted with Gaussian noise. A neural network is then trained to minimize a weighted sum of

- the **PDE/ODE residual**,
- the **initial / boundary condition** errors,
- the **data mismatch** at the measurement points,

while the unknown coefficient is treated as a trainable variable. Training is done in two stages: **Adam**, then **L-BFGS** for fine polishing.

Built with [DeepXDE](https://github.com/lululxvi/deepxde) on the **PyTorch** backend.

---

## Repository Structure

```
PINNs/
├── diffusion.ipynb     # 1D heat / diffusion equation  → identify D
├── poiseuille.ipynb    # Start-up plane Poiseuille flow → identify ν
├── langevin.ipynb      # Overdamped Langevin (drift) ODE → identify γ
└── README.md
```

---

## Problems

### 1. Diffusion equation — `diffusion.ipynb`

$$
\frac{\partial u}{\partial t} = D\,\frac{\partial^2 u}{\partial x^2},\qquad x\in[-1,1],\ t\in[0,1]
$$

| | |
|---|---|
| **BC** | $u(-1,t)=u(1,t)=0$ |
| **IC** | $u(x,0)=\sin(\pi x)$ |
| **Exact solution** | $u(x,t)=\sin(\pi x)\,e^{-\pi^2 D t}$ |
| **Unknown** | $D$ (true value $0.30$) |
| **Data** | 120 noisy points ($\sigma=0.1$), sampled more densely at early times and where $\lvert\sin\pi x\rvert$ is large |

### 2. Plane Poiseuille flow (start-up) — `poiseuille.ipynb`

$$
\frac{\partial u}{\partial t} = \nu\,\frac{\partial^2 u}{\partial y^2} + G,\qquad y\in[-H,H],\ t\in[0,T]
$$

| | |
|---|---|
| **BC / IC** | No-slip $u(\pm H,t)=0$, fluid initially at rest $u(y,0)=0$ |
| **Exact solution** | Steady parabolic profile minus a Fourier series of decaying transients |
| **Unknown** | Kinematic viscosity $\nu$ (true value $0.10$) |
| **Data** | 150 noisy points ($\sigma=0.01$), biased toward early times and the channel centre |

### 3. Overdamped Langevin dynamics (deterministic part) — `langevin.ipynb`

$$
\gamma\,\frac{dx}{dt} + k\,x = 0,\qquad x(0)=1
$$

| | |
|---|---|
| **Exact solution** | $x(t)=x_0\,e^{-kt/\gamma}$ |
| **Unknown** | Friction coefficient $\gamma$ (true value $2.0$, with $k=1$) |
| **Data** | 80 noisy points ($\sigma=0.05$) on $t\in[0.1,5]$ |

---

## Method

**Positivity-preserving parametrization.** Each unknown coefficient is learned in log-space, e.g. $D=\exp(\log D)$, so it can never become negative during optimization:

```python
log_D = dde.Variable(-1.0)

def diffusion_coef():
    return torch.exp(log_D)
```

**Composite loss.**

$$
\mathcal{L}=w_{\text{PDE}}\,\mathcal{L}_{\text{PDE}}+w_{\text{BC}}\,\mathcal{L}_{\text{BC}}+w_{\text{IC}}\,\mathcal{L}_{\text{IC}}+w_{\text{data}}\,\mathcal{L}_{\text{data}}
$$

**Training schedule.**

| Stage | Optimizer | Purpose |
|---|---|---|
| 1 | Adam, `lr=1e-3`, 10k–15k iterations | Fast, robust descent into a good basin |
| 2 | L-BFGS (`ftol=1e-14`, `gtol=1e-12`) | High-precision refinement |

**Architecture.** Fully connected `tanh` networks with Glorot-uniform initialization (e.g. `[2] + [128]*4 + [1]` for the space-time problems).

Each notebook also plots the total and per-term (unweighted) train/test loss curves, and logs the parameter trajectory through DeepXDE's `VariableValue` callback.

---

## Results

| Problem | Parameter | True | Recovered | Rel. error |
|---|:---:|:---:|:---:|:---:|
| Diffusion | $D$ | 0.3000 | 0.2709 | 9.71 % |
| Poiseuille | $\nu$ | 0.1000 | *run notebook* | — |
| Langevin | $\gamma$ | 2.0000 | *run notebook* | — |

> The diffusion run uses a large noise level ($\sigma=0.1$) and only 120 measurements, so a ~10 % error is a realistic outcome for such a hard setting. Results vary with the random seed, noise level, and loss weights.

---

## Getting Started

### 1. Clone

```bash
git clone https://github.com/MickTheMG/PINNs.git
cd PINNs
```

### 2. Create an environment

```bash
conda create -n pinn python=3.10
conda activate pinn
pip install deepxde torch numpy pandas matplotlib jupyter
```

### 3. Select the PyTorch backend

```bash
export DDE_BACKEND=pytorch      # Linux / macOS
set DDE_BACKEND=pytorch         # Windows (cmd)
```

### 4. Run

```bash
jupyter notebook
```

Open any notebook and choose **Run All**. Training on CPU takes several minutes per notebook; a GPU speeds it up considerably.

---

## Tips for Experimenting

- **Change the noise** (`sigma`) or the number of observations to study robustness of the parameter estimate.
- **Tune `loss_weights`**. The balance between PDE, boundary, and data terms strongly affects accuracy.
- **Reduce the L-BFGS budget** (`maxiter`) for quick tests.
- **Fix the seed** with `dde.config.set_random_seed(42)` and `np.random.default_rng(42)` for reproducibility.

---

## Tech Stack

- [DeepXDE](https://deepxde.readthedocs.io/) — PINN framework
- [PyTorch](https://pytorch.org/) — automatic differentiation and training
- NumPy / Pandas — data generation and handling
- Matplotlib — visualization

---

## References

- M. Raissi, P. Perdikaris, G. E. Karniadakis, *Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations*, J. Comput. Phys., 2019.
- L. Lu, X. Meng, Z. Mao, G. E. Karniadakis, *DeepXDE: A deep learning library for solving differential equations*, SIAM Review, 2021.

---


        ⭐ If you find this useful, consider starring the repository.