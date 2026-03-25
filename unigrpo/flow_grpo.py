"""FlowGRPO for visual synthesis optimization.

Implements FlowGRPO with UniGRPO's modifications (Eq. 3-6, 8):
- SDE exploration for flow matching
- RatioNorm for importance ratio normalization (Eq. 5)
- Velocity-field MSE regularization instead of latent KL (Eq. 8)
- FlowGRPO-Fast hybrid SDE-ODE strategy

Based on "UniGRPO" (arXiv:2603.23500), Sections 3.2 and 4.2.
"""

import math
import torch
import torch.nn.functional as F
from typing import Callable, List, Optional, Tuple


def compute_flow_importance_ratio(
    v_new: torch.Tensor,
    v_old: torch.Tensor,
    x_t: torch.Tensor,
    noise: torch.Tensor,
    sigma: float,
    dt: float,
    t: float,
) -> torch.Tensor:
    """Compute importance ratio for a single SDE step (Eq. 4).

    The SDE transition is Gaussian, so the ratio is:
    r = p_θ(x_{t-dt} | x_t) / p_θ_old(x_{t-dt} | x_t)

    Args:
        v_new: Velocity from current policy [batch, ...].
        v_old: Velocity from old policy [batch, ...].
        x_t: Current latent [batch, ...].
        noise: Sampled noise ε [batch, ...].
        sigma: Noise level σ_t.
        dt: Step size.
        t: Current timestep.

    Returns:
        Log importance ratio [batch].
    """
    t_clamped = max(t, 1e-6)

    # Mean of transition under each policy
    def compute_mean(v):
        drift = v + (sigma ** 2 / (2 * t_clamped)) * (x_t + (1 - t) * v)
        return x_t + drift * dt

    mu_new = compute_mean(v_new)
    mu_old = compute_mean(v_old)

    # Gaussian log-ratio: -1/(2σ²Δt) * (||x-μ_new||² - ||x-μ_old||²)
    x_next = mu_old + sigma * math.sqrt(abs(dt)) * noise
    var = sigma ** 2 * abs(dt)
    var = max(var, 1e-10)

    diff_new = ((x_next - mu_new) ** 2).flatten(1).sum(1)
    diff_old = ((x_next - mu_old) ** 2).flatten(1).sum(1)

    log_ratio = -0.5 * (diff_new - diff_old) / var
    return log_ratio


def ratio_norm(
    log_ratio: torch.Tensor,
    v_new: torch.Tensor,
    v_old: torch.Tensor,
    sigma: float,
    dt: float,
) -> torch.Tensor:
    """Apply RatioNorm to standardize log importance ratios (Eq. 5).

    log r̃ = σ√Δt · [log r + ||Δμ||²/(2σ²Δt)]

    Args:
        log_ratio: Raw log importance ratios [batch].
        v_new: Current velocity [batch, ...].
        v_old: Old velocity [batch, ...].
        sigma: Noise level.
        dt: Step size.

    Returns:
        Normalized log ratios [batch].
    """
    delta_v = v_old - v_new
    delta_sq = (delta_v ** 2).flatten(1).sum(1)

    var = sigma ** 2 * abs(dt)
    var = max(var, 1e-10)

    correction = delta_sq / (2 * var)
    log_ratio_norm = sigma * math.sqrt(abs(dt)) * (log_ratio + correction)
    return log_ratio_norm


def compute_velocity_mse(
    v_theta: torch.Tensor,
    v_ref: torch.Tensor,
) -> torch.Tensor:
    """Velocity-field MSE regularization (Eq. 8).

    L_MSE = ||v_θ(x_t, t, y) - v_ref(x_t, t, y)||²

    Replaces latent KL for more uniform regularization across timesteps.

    Args:
        v_theta: Current policy velocity [batch, ...].
        v_ref: Reference policy velocity [batch, ...].

    Returns:
        MSE penalty [batch].
    """
    return ((v_theta - v_ref) ** 2).flatten(1).mean(1)


def compute_flow_grpo_step_loss(
    v_new: torch.Tensor,
    v_old: torch.Tensor,
    v_ref: torch.Tensor,
    x_t: torch.Tensor,
    noise: torch.Tensor,
    sigma: float,
    dt: float,
    t: float,
    advantage: float,
    epsilon: float = 0.2,
    beta_img: float = 0.01,
) -> torch.Tensor:
    """Compute FlowGRPO loss for a single SDE timestep within Eq. 6.

    Args:
        v_new: Velocity from current policy [batch, ...].
        v_old: Velocity from old policy [batch, ...].
        v_ref: Velocity from reference policy [batch, ...].
        x_t: Latent at timestep t [batch, ...].
        noise: Sampled noise [batch, ...].
        sigma: Noise level.
        dt: Step size.
        t: Current timestep.
        advantage: Group-relative advantage.
        epsilon: PPO clipping.
        beta_img: Velocity MSE coefficient.

    Returns:
        Scalar loss for this timestep.
    """
    batch_size = v_new.shape[0]

    # Importance ratio with RatioNorm
    log_ratio = compute_flow_importance_ratio(
        v_new, v_old, x_t, noise, sigma, dt, t,
    )
    log_ratio_norm = ratio_norm(log_ratio, v_new, v_old, sigma, dt)
    ratio = torch.exp(log_ratio_norm)

    adv = torch.tensor(advantage, device=ratio.device, dtype=ratio.dtype)

    # Clipped surrogate
    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1.0 - epsilon, 1.0 + epsilon) * adv
    policy_obj = torch.min(surr1, surr2)

    # Velocity MSE regularization (Eq. 8)
    vel_mse = compute_velocity_mse(v_new, v_ref)

    # Per-sample objective
    per_sample = policy_obj - beta_img * vel_mse
    return -per_sample.mean()


def compute_flow_grpo_loss(
    step_losses: List[torch.Tensor],
) -> torch.Tensor:
    """Average FlowGRPO loss over SDE timesteps and group (Eq. 6).

    J_Flow = 1/G Σ_i 1/|T_SDE| Σ_{t∈T_SDE} loss_{i,t}

    Args:
        step_losses: List of per-step losses.

    Returns:
        Average loss over all SDE steps.
    """
    if not step_losses:
        return torch.tensor(0.0)
    return torch.stack(step_losses).mean()
