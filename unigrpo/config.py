"""Configuration for UniGRPO."""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class TextGRPOConfig:
    """Text GRPO hyperparameters (Eq. 2)."""
    group_size: int = 4
    epsilon: float = 0.2          # PPO clipping
    beta_txt: float = 0.03        # KL penalty coefficient
    max_seq_len: int = 512
    temperature: float = 0.7


@dataclass
class FlowGRPOConfig:
    """FlowGRPO hyperparameters (Eq. 3-6)."""
    group_size: int = 4
    epsilon: float = 0.2          # PPO clipping
    beta_img: float = 0.01        # Velocity MSE coefficient
    num_timesteps: int = 20       # Total denoising steps
    sde_fraction: float = 0.3     # Fraction of steps using SDE (FlowGRPO-Fast)
    sigma_max: float = 0.5        # Maximum noise level for SDE
    use_cfg: bool = False         # CFG disabled per paper
    latent_dim: int = 16          # Latent spatial dim (simplified)
    latent_channels: int = 4      # Latent channels


@dataclass
class UniGRPOConfig:
    """UniGRPO unified framework configuration (Eq. 7)."""
    lambda_flow: float = 1.0      # Weight for J_Flow (paper uses 1.0)
    learning_rate: float = 1e-5
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    num_train_steps: int = 1000
    log_interval: int = 10
    save_interval: int = 200

    text: TextGRPOConfig = field(default_factory=TextGRPOConfig)
    flow: FlowGRPOConfig = field(default_factory=FlowGRPOConfig)


@dataclass
class TextModelConfig:
    """Simple text model for testing."""
    vocab_size: int = 1024
    hidden_dim: int = 256
    num_layers: int = 2
    num_heads: int = 4
    max_seq_len: int = 512


@dataclass
class FlowModelConfig:
    """Simple flow model for testing."""
    latent_dim: int = 16
    latent_channels: int = 4
    hidden_dim: int = 256
    num_layers: int = 4
    condition_dim: int = 256
