"""Reward functions for UniGRPO.

The paper uses a differentiable reward model (InternVL-finetuned) that
measures text-image alignment. We provide:
1. A placeholder reward (random) for testing
2. A simple CLIP-like cosine similarity reward
3. An interface for plugging in external reward models

Based on "UniGRPO" (arXiv:2603.23500), Section 5.1.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Callable, Optional

from .mdp import Trajectory


def random_reward(trajectory: Trajectory) -> float:
    """Random reward for testing."""
    return torch.rand(1).item()


def latent_norm_reward(trajectory: Trajectory) -> float:
    """Reward based on latent norm (simple proxy for quality).

    Lower norm = more structured = higher reward.
    """
    norm = trajectory.image_latent.flatten().norm().item()
    return max(0, 1.0 - norm / 10.0)


class CosineSimilarityReward(nn.Module):
    """Simple text-image alignment reward using cosine similarity.

    Projects text embedding and image latent to a shared space
    and computes cosine similarity.
    """

    def __init__(self, text_dim: int = 256, image_dim: int = 256, shared_dim: int = 128):
        super().__init__()
        self.text_proj = nn.Linear(text_dim, shared_dim)
        self.image_proj = nn.Linear(image_dim, shared_dim)

    def forward(
        self,
        text_embedding: torch.Tensor,
        image_latent: torch.Tensor,
    ) -> torch.Tensor:
        """Compute alignment reward.

        Args:
            text_embedding: Text features [batch, text_dim].
            image_latent: Flattened image latent [batch, image_dim].

        Returns:
            Reward scores [batch].
        """
        t = F.normalize(self.text_proj(text_embedding), dim=-1)
        i = F.normalize(self.image_proj(image_latent), dim=-1)
        return (t * i).sum(dim=-1)


class RewardWrapper:
    """Wraps a reward model for use with UniGRPO.

    Handles the conversion between Trajectory objects and tensor inputs.
    """

    def __init__(
        self,
        reward_fn: Optional[Callable] = None,
        differentiable: bool = False,
    ):
        self.reward_fn = reward_fn or random_reward
        self.differentiable = differentiable

    def __call__(self, trajectory: Trajectory) -> float:
        return self.reward_fn(trajectory)

    def batch_compute(self, trajectories: list) -> list:
        """Compute rewards for a batch of trajectories."""
        return [self(traj) for traj in trajectories]
