"""UniGRPO: Unified framework for joint text + image optimization.

Combines Text GRPO (Eq. 2) and FlowGRPO (Eq. 6) into a single
optimization loop with joint objective (Eq. 7):

    J = J_Text + λ · J_Flow

Key modifications over standard FlowGRPO:
1. No CFG during training (linear rollouts)
2. Velocity MSE regularization (Eq. 8) instead of latent KL

Based on "UniGRPO" (arXiv:2603.23500), Section 4.2.
"""

import copy
import torch
import torch.nn as nn
from typing import Callable, List, Optional, Tuple

from .config import UniGRPOConfig
from .text_grpo import compute_group_advantages, compute_text_grpo_batch_loss
from .flow_grpo import compute_flow_grpo_step_loss, compute_flow_grpo_loss
from .flow_matching import sample_hybrid, get_sigma_schedule
from .mdp import Trajectory


class UniGRPOTrainer:
    """Unified GRPO trainer for reasoning-driven image generation.

    Manages the full training loop:
    1. Rollout: generate G (reasoning, image) pairs
    2. Reward: compute terminal rewards
    3. Advantage: compute group-relative advantages
    4. Update: jointly optimize text + image policies
    """

    def __init__(
        self,
        text_model: nn.Module,
        flow_model: nn.Module,
        reward_fn: Callable,
        config: Optional[UniGRPOConfig] = None,
    ):
        self.config = config or UniGRPOConfig()
        self.text_model = text_model
        self.flow_model = flow_model
        self.reward_fn = reward_fn

        # Reference models (frozen copies)
        self.text_ref = copy.deepcopy(text_model)
        self.flow_ref = copy.deepcopy(flow_model)
        for p in self.text_ref.parameters():
            p.requires_grad = False
        for p in self.flow_ref.parameters():
            p.requires_grad = False

        # Old models (updated each step)
        self.text_old = copy.deepcopy(text_model)
        self.flow_old = copy.deepcopy(flow_model)
        for p in self.text_old.parameters():
            p.requires_grad = False
        for p in self.flow_old.parameters():
            p.requires_grad = False

        # Optimizer over both models
        self.optimizer = torch.optim.AdamW(
            list(text_model.parameters()) + list(flow_model.parameters()),
            lr=config.learning_rate if config else 1e-5,
            weight_decay=config.weight_decay if config else 0.01,
        )

    def _sync_old_models(self):
        """Copy current weights to old models."""
        self.text_old.load_state_dict(self.text_model.state_dict())
        self.flow_old.load_state_dict(self.flow_model.state_dict())

    def compute_text_loss(
        self,
        token_ids_list: List[torch.Tensor],
        advantages: List[float],
    ) -> torch.Tensor:
        """Compute text GRPO loss over G rollouts.

        Args:
            token_ids_list: List of G token sequences.
            advantages: Group-relative advantages.

        Returns:
            Text GRPO loss.
        """
        G = len(token_ids_list)
        all_new, all_old, all_ref, masks = [], [], [], []

        for i in range(G):
            ids = token_ids_list[i].unsqueeze(0)
            mask = torch.ones(ids.shape[1] - 1, device=ids.device)

            lp_new = self.text_model.get_log_probs(ids).squeeze(0)
            with torch.no_grad():
                lp_old = self.text_old.get_log_probs(ids).squeeze(0)
                lp_ref = self.text_ref.get_log_probs(ids).squeeze(0)

            all_new.append(lp_new)
            all_old.append(lp_old)
            all_ref.append(lp_ref)
            masks.append(mask)

        return compute_text_grpo_batch_loss(
            all_new, all_old, all_ref, advantages, masks,
            self.config.text.epsilon, self.config.text.beta_txt,
        )

    def compute_flow_loss(
        self,
        sde_trajectories: List[List[dict]],
        advantages: List[float],
        condition: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute FlowGRPO loss over G rollouts.

        Args:
            sde_trajectories: SDE trajectory info per rollout.
            advantages: Group-relative advantages.
            condition: Optional conditioning tensor.

        Returns:
            FlowGRPO loss.
        """
        all_step_losses = []

        for i, traj in enumerate(sde_trajectories):
            for step_info in traj:
                t = step_info["t"]
                sigma = step_info["sigma"]
                x_prev = step_info["x_prev"]
                noise = step_info["noise"]
                dt = -1.0 / self.config.flow.num_timesteps

                # Velocities from each policy
                v_new = self.flow_model(x_prev, t, condition)
                with torch.no_grad():
                    v_old = self.flow_old(x_prev, t, condition)
                    v_ref = self.flow_ref(x_prev, t, condition)

                step_loss = compute_flow_grpo_step_loss(
                    v_new, v_old, v_ref, x_prev, noise,
                    sigma, dt, t, advantages[i],
                    self.config.flow.epsilon, self.config.flow.beta_img,
                )
                all_step_losses.append(step_loss)

        return compute_flow_grpo_loss(all_step_losses)

    def train_step(
        self,
        prompt_tokens: torch.Tensor,
        rewards: List[float],
        token_ids_list: List[torch.Tensor],
        sde_trajectories: List[List[dict]],
        condition: Optional[torch.Tensor] = None,
    ) -> dict:
        """Execute one UniGRPO training step.

        J = J_Text + λ · J_Flow

        Args:
            prompt_tokens: Prompt token IDs [prompt_len].
            rewards: Terminal rewards for G rollouts.
            token_ids_list: G reasoning token sequences.
            sde_trajectories: G SDE trajectory infos.
            condition: Optional conditioning.

        Returns:
            Training metrics dict.
        """
        # Compute advantages
        advantages = compute_group_advantages(rewards)

        # Text loss (Eq. 2)
        text_loss = self.compute_text_loss(token_ids_list, advantages)

        # Flow loss (Eq. 6 with Eq. 8)
        flow_loss = self.compute_flow_loss(sde_trajectories, advantages, condition)

        # Unified loss (Eq. 7)
        total_loss = text_loss + self.config.lambda_flow * flow_loss

        # Update
        self.optimizer.zero_grad()
        total_loss.backward()
        nn.utils.clip_grad_norm_(
            list(self.text_model.parameters()) + list(self.flow_model.parameters()),
            self.config.max_grad_norm,
        )
        self.optimizer.step()

        # Sync old models
        self._sync_old_models()

        return {
            "total_loss": total_loss.item(),
            "text_loss": text_loss.item(),
            "flow_loss": flow_loss.item(),
            "mean_reward": sum(rewards) / len(rewards),
            "mean_advantage": sum(advantages) / len(advantages),
        }
