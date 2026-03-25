"""Training pipeline for UniGRPO.

Implements the full training loop:
1. Sample prompts
2. Generate G (reasoning, image) rollouts
3. Compute rewards
4. Compute group advantages
5. Joint policy update via UniGRPO
"""

import time
import torch
import torch.nn as nn
from typing import List, Optional

from .config import UniGRPOConfig, TextModelConfig, FlowModelConfig
from .models import SimpleTextModel, SimpleFlowModel
from .flow_matching import sample_hybrid
from .unigrpo import UniGRPOTrainer
from .rewards import random_reward


def create_models(
    text_config: Optional[TextModelConfig] = None,
    flow_config: Optional[FlowModelConfig] = None,
):
    """Create text and flow models."""
    text_config = text_config or TextModelConfig()
    flow_config = flow_config or FlowModelConfig()
    return SimpleTextModel(text_config), SimpleFlowModel(flow_config)


def rollout(
    text_model: nn.Module,
    flow_model: nn.Module,
    prompt_ids: torch.Tensor,
    G: int = 4,
    max_reasoning_tokens: int = 64,
    num_flow_steps: int = 20,
    sde_fraction: float = 0.3,
    sigma_max: float = 0.5,
    latent_shape: tuple = (1, 4, 16, 16),
    device: str = "cpu",
):
    """Generate G (reasoning, image) rollouts.

    Args:
        text_model: Autoregressive text model.
        flow_model: Flow matching model.
        prompt_ids: Prompt token IDs [prompt_len].
        G: Group size.
        max_reasoning_tokens: Max reasoning tokens.
        num_flow_steps: Flow denoising steps.
        sde_fraction: Fraction of steps using SDE.
        sigma_max: SDE noise level.
        latent_shape: Image latent shape.
        device: Device.

    Returns:
        Dict with token_ids_list, sde_trajectories, image_latents.
    """
    text_model.eval()
    flow_model.eval()

    token_ids_list = []
    sde_trajectories = []
    image_latents = []

    for _ in range(G):
        # 1. Generate reasoning tokens
        with torch.no_grad():
            gen_ids = text_model.generate(
                prompt_ids.unsqueeze(0).to(device),
                max_new_tokens=max_reasoning_tokens,
            )
        token_ids_list.append(gen_ids.squeeze(0))

        # 2. Get text condition (mean pool last hidden)
        with torch.no_grad():
            logits = text_model(gen_ids)
        # Simple: use mean of logits as condition
        condition = logits.mean(dim=(0, 1)).unsqueeze(0)
        # Project to flow model condition dim
        cond = condition[:, :flow_model.config.condition_dim]
        if cond.shape[-1] < flow_model.config.condition_dim:
            pad = torch.zeros(
                1, flow_model.config.condition_dim - cond.shape[-1],
                device=device,
            )
            cond = torch.cat([cond, pad], dim=-1)

        # 3. Generate image via flow matching (hybrid SDE-ODE)
        x_init = torch.randn(*latent_shape, device=device)

        def velocity_fn(x, t, **kw):
            t_tensor = torch.tensor([t], device=x.device) if isinstance(t, float) else t
            return flow_model(x, t_tensor, condition=cond)

        x_0, sde_traj = sample_hybrid(
            velocity_fn, x_init, num_flow_steps, sde_fraction, sigma_max,
        )

        sde_trajectories.append(sde_traj)
        image_latents.append(x_0.detach())

    return {
        "token_ids_list": token_ids_list,
        "sde_trajectories": sde_trajectories,
        "image_latents": image_latents,
    }


def train(
    config: Optional[UniGRPOConfig] = None,
    text_config: Optional[TextModelConfig] = None,
    flow_config: Optional[FlowModelConfig] = None,
    num_steps: int = 50,
    device: str = "cpu",
):
    """Run UniGRPO training.

    Args:
        config: UniGRPO config.
        text_config: Text model config.
        flow_config: Flow model config.
        num_steps: Training steps.
        device: Device.

    Returns:
        Tuple of (text_model, flow_model, metrics_list).
    """
    config = config or UniGRPOConfig()
    text_config = text_config or TextModelConfig()
    flow_config = flow_config or FlowModelConfig()

    text_model, flow_model = create_models(text_config, flow_config)
    text_model = text_model.to(device)
    flow_model = flow_model.to(device)

    trainer = UniGRPOTrainer(text_model, flow_model, random_reward, config)

    all_metrics = []
    G = config.text.group_size
    prompt_ids = torch.randint(2, text_config.vocab_size, (8,), device=device)

    latent_shape = (1, flow_config.latent_channels,
                    flow_config.latent_dim, flow_config.latent_dim)

    print(f"Training UniGRPO for {num_steps} steps (G={G})")
    t0 = time.time()

    for step in range(num_steps):
        # Rollout
        rollout_data = rollout(
            text_model, flow_model, prompt_ids, G=G,
            max_reasoning_tokens=32,
            num_flow_steps=config.flow.num_timesteps,
            sde_fraction=config.flow.sde_fraction,
            sigma_max=config.flow.sigma_max,
            latent_shape=latent_shape,
            device=device,
        )

        # Compute rewards
        rewards = [random_reward(None) for _ in range(G)]

        # Train step
        metrics = trainer.train_step(
            prompt_ids,
            rewards,
            rollout_data["token_ids_list"],
            rollout_data["sde_trajectories"],
        )
        metrics["step"] = step
        all_metrics.append(metrics)

        if step % config.log_interval == 0:
            elapsed = time.time() - t0
            print(
                f"Step {step}/{num_steps} | "
                f"Loss: {metrics['total_loss']:.4f} "
                f"(text: {metrics['text_loss']:.4f}, "
                f"flow: {metrics['flow_loss']:.4f}) | "
                f"Reward: {metrics['mean_reward']:.3f} | "
                f"{elapsed:.1f}s"
            )
            t0 = time.time()

    print("Training complete!")
    return text_model, flow_model, all_metrics
