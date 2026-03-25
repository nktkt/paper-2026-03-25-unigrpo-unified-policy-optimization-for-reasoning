"""Text GRPO for reasoning optimization.

Implements standard GRPO for the autoregressive text component (Eq. 1-2):
- Group-relative advantage estimation
- PPO-style clipped surrogate objective
- KL penalty against reference policy

Based on "UniGRPO" (arXiv:2603.23500), Section 3.1.
"""

import math
import torch
import torch.nn.functional as F
from typing import List, Tuple


def compute_group_advantages(rewards: List[float]) -> List[float]:
    """Compute group-relative advantages (Eq. 1).

    A_i = (R_i - mean(R)) / std(R)

    Args:
        rewards: Terminal rewards for G rollouts.

    Returns:
        Normalized advantages.
    """
    G = len(rewards)
    if G <= 1:
        return [0.0] * G
    mean_r = sum(rewards) / G
    var_r = sum((r - mean_r) ** 2 for r in rewards) / G
    std_r = max(math.sqrt(var_r), 1e-8)
    return [(r - mean_r) / std_r for r in rewards]


def compute_text_grpo_loss(
    log_probs_new: torch.Tensor,
    log_probs_old: torch.Tensor,
    log_probs_ref: torch.Tensor,
    advantage: float,
    mask: torch.Tensor,
    epsilon: float = 0.2,
    beta_txt: float = 0.03,
) -> torch.Tensor:
    """Compute Text GRPO loss for a single rollout (Eq. 2).

    J = 1/|y| Σ_k [min(r_k · A, clip(r_k) · A) - β · KL]

    Args:
        log_probs_new: Log probs under current policy [seq_len].
        log_probs_old: Log probs under old policy [seq_len].
        log_probs_ref: Log probs under reference policy [seq_len].
        advantage: Group-relative advantage for this rollout.
        mask: Valid token mask [seq_len] (1=valid, 0=pad).
        epsilon: PPO clipping parameter.
        beta_txt: KL penalty coefficient.

    Returns:
        Scalar loss (negated for maximization via gradient descent).
    """
    # Importance ratios
    log_ratio = log_probs_new - log_probs_old
    ratio = torch.exp(log_ratio)

    adv = torch.tensor(advantage, device=ratio.device, dtype=ratio.dtype)

    # Clipped surrogate
    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1.0 - epsilon, 1.0 + epsilon) * adv
    policy_loss = torch.min(surr1, surr2)

    # KL penalty: approx KL = log_prob_new - log_prob_ref
    kl = log_probs_new - log_probs_ref

    # Per-token objective
    per_token = policy_loss - beta_txt * kl

    # Average over valid tokens
    num_valid = mask.sum().clamp(min=1)
    loss = -(per_token * mask).sum() / num_valid

    return loss


def compute_text_grpo_batch_loss(
    all_log_probs_new: List[torch.Tensor],
    all_log_probs_old: List[torch.Tensor],
    all_log_probs_ref: List[torch.Tensor],
    advantages: List[float],
    masks: List[torch.Tensor],
    epsilon: float = 0.2,
    beta_txt: float = 0.03,
) -> torch.Tensor:
    """Compute Text GRPO loss over a full group of G rollouts.

    J_Text = 1/G Σ_i loss_i

    Args:
        all_log_probs_new: Per-rollout new log probs [G x seq_len].
        all_log_probs_old: Per-rollout old log probs.
        all_log_probs_ref: Per-rollout reference log probs.
        advantages: Group advantages [G].
        masks: Token masks [G x seq_len].
        epsilon: PPO clipping.
        beta_txt: KL coefficient.

    Returns:
        Average loss over the group.
    """
    G = len(all_log_probs_new)
    if G == 0:
        return torch.tensor(0.0)

    total_loss = torch.tensor(0.0, device=all_log_probs_new[0].device)
    for i in range(G):
        total_loss = total_loss + compute_text_grpo_loss(
            all_log_probs_new[i], all_log_probs_old[i],
            all_log_probs_ref[i], advantages[i], masks[i],
            epsilon, beta_txt,
        )

    return total_loss / G
