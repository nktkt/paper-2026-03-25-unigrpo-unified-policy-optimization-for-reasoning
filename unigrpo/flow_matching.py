"""Flow matching ODE/SDE for visual generation.

Implements the flow matching framework used in UniGRPO:
- ODE sampling (deterministic): dx/dt = v_θ(x_t, t)
- SDE sampling (stochastic, for RL exploration, Eq. 3):
    Δx = [v_θ + σ²/(2t)(x + (1-t)v_θ)]Δt + σ√Δt·ε
- Hybrid SDE-ODE (FlowGRPO-Fast): SDE for first fraction, ODE for rest

Based on "UniGRPO" (arXiv:2603.23500).
"""

import math
import torch
import torch.nn as nn
from typing import Callable, List, Optional, Tuple


def ode_step(
    x_t: torch.Tensor,
    t: float,
    dt: float,
    velocity_fn: Callable,
    **kwargs,
) -> torch.Tensor:
    """Single ODE step: x_{t-dt} = x_t + v_θ(x_t, t) * dt.

    Args:
        x_t: Current latent [batch, channels, h, w].
        t: Current timestep in [0, 1].
        dt: Step size (negative for reverse process).
        velocity_fn: v_θ(x, t) -> velocity field.

    Returns:
        x_{t+dt}: Updated latent.
    """
    v = velocity_fn(x_t, t, **kwargs)
    return x_t + v * dt


def sde_step(
    x_t: torch.Tensor,
    t: float,
    dt: float,
    sigma: float,
    velocity_fn: Callable,
    **kwargs,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single SDE step (Eq. 3 from paper).

    Δx = [v_θ + σ²/(2t)(x + (1-t)v_θ)]Δt + σ√|Δt|·ε

    Args:
        x_t: Current latent [batch, ...].
        t: Current timestep in (0, 1].
        dt: Step size (negative for reverse).
        sigma: Noise level σ_t.
        velocity_fn: v_θ(x, t) -> velocity.

    Returns:
        Tuple of (x_{t+dt}, noise_sample ε).
    """
    v = velocity_fn(x_t, t, **kwargs)
    t_clamped = max(t, 1e-6)

    # Drift: v_θ + σ²/(2t)(x + (1-t)v_θ)
    drift = v + (sigma ** 2 / (2 * t_clamped)) * (x_t + (1 - t) * v)
    # Diffusion
    noise = torch.randn_like(x_t)
    diffusion = sigma * math.sqrt(abs(dt)) * noise

    x_next = x_t + drift * dt + diffusion
    return x_next, noise


def get_sigma_schedule(t: float, sigma_max: float = 0.5) -> float:
    """Cosine noise schedule for SDE."""
    return sigma_max * math.sin(math.pi * t / 2)


def sample_ode(
    velocity_fn: Callable,
    x_init: torch.Tensor,
    num_steps: int = 20,
    **kwargs,
) -> torch.Tensor:
    """Full ODE sampling from noise to clean latent.

    Args:
        velocity_fn: v_θ(x, t) -> velocity.
        x_init: Initial noise x_1 ~ N(0, I).
        num_steps: Number of ODE steps.

    Returns:
        Clean latent x_0.
    """
    x = x_init
    dt = -1.0 / num_steps
    for i in range(num_steps):
        t = 1.0 - i / num_steps
        x = ode_step(x, t, dt, velocity_fn, **kwargs)
    return x


def sample_sde(
    velocity_fn: Callable,
    x_init: torch.Tensor,
    num_steps: int = 20,
    sigma_max: float = 0.5,
    **kwargs,
) -> Tuple[torch.Tensor, List[dict]]:
    """Full SDE sampling with trajectory recording.

    Args:
        velocity_fn: v_θ(x, t) -> velocity.
        x_init: Initial noise.
        num_steps: Number of steps.
        sigma_max: Maximum noise level.

    Returns:
        Tuple of (final latent, trajectory info list).
    """
    x = x_init
    dt = -1.0 / num_steps
    trajectory = []

    for i in range(num_steps):
        t = 1.0 - i / num_steps
        sigma = get_sigma_schedule(t, sigma_max)
        x_prev = x
        x, noise = sde_step(x, t, dt, sigma, velocity_fn, **kwargs)
        trajectory.append({
            "t": t, "sigma": sigma, "x_prev": x_prev,
            "x_next": x, "noise": noise,
        })

    return x, trajectory


def sample_hybrid(
    velocity_fn: Callable,
    x_init: torch.Tensor,
    num_steps: int = 20,
    sde_fraction: float = 0.3,
    sigma_max: float = 0.5,
    **kwargs,
) -> Tuple[torch.Tensor, List[dict]]:
    """FlowGRPO-Fast hybrid SDE-ODE sampling.

    First sde_fraction of steps use SDE (with gradients),
    remaining steps use ODE (no gradients needed).

    Args:
        velocity_fn: v_θ(x, t) -> velocity.
        x_init: Initial noise.
        num_steps: Total steps.
        sde_fraction: Fraction of steps using SDE.
        sigma_max: Maximum noise level.

    Returns:
        Tuple of (final latent, SDE trajectory info).
    """
    x = x_init
    dt = -1.0 / num_steps
    sde_steps = max(1, int(num_steps * sde_fraction))
    sde_trajectory = []

    for i in range(num_steps):
        t = 1.0 - i / num_steps
        if i < sde_steps:
            # SDE phase (with exploration + gradient tracking)
            sigma = get_sigma_schedule(t, sigma_max)
            x_prev = x
            x, noise = sde_step(x, t, dt, sigma, velocity_fn, **kwargs)
            sde_trajectory.append({
                "t": t, "sigma": sigma, "x_prev": x_prev,
                "x_next": x, "noise": noise,
            })
        else:
            # ODE phase (deterministic, no gradients)
            with torch.no_grad():
                x = ode_step(x, t, dt, velocity_fn, **kwargs)

    return x, sde_trajectory


def compute_flow_matching_loss(
    velocity_fn: Callable,
    x_0: torch.Tensor,
    t: Optional[torch.Tensor] = None,
    **kwargs,
) -> torch.Tensor:
    """Flow matching training loss: ||v_θ(x_t, t) - (x_0 - ε)||².

    Args:
        velocity_fn: v_θ(x, t) -> predicted velocity.
        x_0: Clean data [batch, ...].
        t: Timestep [batch]. Sampled uniformly if None.

    Returns:
        Scalar MSE loss.
    """
    B = x_0.shape[0]
    if t is None:
        t_vals = torch.rand(B, device=x_0.device)
    else:
        t_vals = t

    noise = torch.randn_like(x_0)
    # x_t = (1-t)*x_0 + t*noise (linear interpolation)
    t_expand = t_vals.view(B, *([1] * (x_0.dim() - 1)))
    x_t = (1 - t_expand) * x_0 + t_expand * noise

    # Target velocity: x_0 - noise (= dx/dt for linear path)
    target_v = x_0 - noise

    # Predicted velocity
    pred_v = velocity_fn(x_t, t_vals, **kwargs)

    return ((pred_v - target_v) ** 2).mean()
