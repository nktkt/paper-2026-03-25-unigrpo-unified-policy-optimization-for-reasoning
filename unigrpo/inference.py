"""Inference pipeline: reasoning-driven image generation."""

import torch
import torch.nn as nn
from typing import Optional

from .flow_matching import sample_ode


@torch.no_grad()
def generate(
    text_model: nn.Module,
    flow_model: nn.Module,
    prompt_ids: torch.Tensor,
    max_reasoning_tokens: int = 128,
    num_flow_steps: int = 50,
    cfg_scale: float = 7.5,
    temperature: float = 0.7,
    latent_shape: tuple = (1, 4, 16, 16),
    device: str = "cpu",
) -> dict:
    """Generate image with reasoning.

    Prompt -> Thinking -> Image pipeline.

    Args:
        text_model: Text reasoning model.
        flow_model: Flow matching model.
        prompt_ids: Prompt token IDs [prompt_len].
        max_reasoning_tokens: Max reasoning tokens to generate.
        num_flow_steps: ODE steps for image generation.
        cfg_scale: CFG scale (at inference, unlike training).
        temperature: Text sampling temperature.
        latent_shape: Image latent shape.
        device: Device.

    Returns:
        Dict with reasoning_ids, image_latent.
    """
    text_model.eval()
    flow_model.eval()

    # 1. Reasoning phase
    gen_ids = text_model.generate(
        prompt_ids.unsqueeze(0).to(device),
        max_new_tokens=max_reasoning_tokens,
        temperature=temperature,
    )

    # 2. Get condition from reasoning
    logits = text_model(gen_ids)
    condition = logits.mean(dim=(0, 1)).unsqueeze(0)
    cond = condition[:, :flow_model.config.condition_dim]
    if cond.shape[-1] < flow_model.config.condition_dim:
        pad = torch.zeros(
            1, flow_model.config.condition_dim - cond.shape[-1],
            device=device,
        )
        cond = torch.cat([cond, pad], dim=-1)

    # 3. Image generation via ODE (with optional CFG at inference)
    x_init = torch.randn(*latent_shape, device=device)

    if cfg_scale > 1.0:
        # CFG at inference (not training)
        uncond = torch.zeros_like(cond)

        def velocity_fn(x, t, **kw):
            t_t = torch.tensor([t], device=x.device) if isinstance(t, float) else t
            v_cond = flow_model(x, t_t, condition=cond)
            v_uncond = flow_model(x, t_t, condition=uncond)
            return v_uncond + cfg_scale * (v_cond - v_uncond)
    else:
        def velocity_fn(x, t, **kw):
            t_t = torch.tensor([t], device=x.device) if isinstance(t, float) else t
            return flow_model(x, t_t, condition=cond)

    x_0 = sample_ode(velocity_fn, x_init, num_flow_steps)

    return {
        "reasoning_ids": gen_ids.squeeze(0),
        "image_latent": x_0,
    }
