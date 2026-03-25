"""UniGRPO: Unified Policy Optimization for Reasoning-Driven Visual Generation.

Unofficial implementation of "UniGRPO" (arXiv:2603.23500).
"""

from .config import UniGRPOConfig, TextGRPOConfig, FlowGRPOConfig, TextModelConfig, FlowModelConfig
from .text_grpo import compute_group_advantages, compute_text_grpo_loss, compute_text_grpo_batch_loss
from .flow_grpo import (
    compute_flow_importance_ratio, ratio_norm,
    compute_velocity_mse, compute_flow_grpo_step_loss, compute_flow_grpo_loss,
)
from .flow_matching import ode_step, sde_step, sample_ode, sample_sde, sample_hybrid
from .mdp import TextState, ImageState, Trajectory, MultimodalMDP
from .rewards import RewardWrapper, CosineSimilarityReward
from .models import SimpleTextModel, SimpleFlowModel
from .unigrpo import UniGRPOTrainer
from .train import train, rollout
from .inference import generate

__version__ = "0.1.0"
