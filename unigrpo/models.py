"""Simple models for testing UniGRPO.

Provides lightweight text and flow models that implement the
interfaces needed by the UniGRPO training loop.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from .config import TextModelConfig, FlowModelConfig


class SimpleTextModel(nn.Module):
    """Minimal autoregressive text model for testing GRPO."""

    def __init__(self, config: TextModelConfig):
        super().__init__()
        self.config = config
        self.embed = nn.Embedding(config.vocab_size, config.hidden_dim)
        self.pos_embed = nn.Embedding(config.max_seq_len, config.hidden_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.hidden_dim, nhead=config.num_heads,
            dim_feedforward=config.hidden_dim * 4,
            batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, config.num_layers)
        self.head = nn.Linear(config.hidden_dim, config.vocab_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            input_ids: Token IDs [batch, seq_len].

        Returns:
            Logits [batch, seq_len, vocab_size].
        """
        B, T = input_ids.shape
        pos = torch.arange(T, device=input_ids.device).unsqueeze(0)
        h = self.embed(input_ids) + self.pos_embed(pos)

        # Causal mask
        mask = nn.Transformer.generate_square_subsequent_mask(T, device=input_ids.device)
        h = self.transformer(h, mask=mask, is_causal=True)
        return self.head(h)

    def get_log_probs(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Get per-token log probabilities.

        Args:
            input_ids: Token IDs [batch, seq_len].

        Returns:
            Log probs for each token given its prefix [batch, seq_len-1].
        """
        logits = self.forward(input_ids)
        log_probs = F.log_softmax(logits[:, :-1, :], dim=-1)
        targets = input_ids[:, 1:]
        token_log_probs = log_probs.gather(2, targets.unsqueeze(-1)).squeeze(-1)
        return token_log_probs

    @torch.no_grad()
    def generate(
        self, prompt_ids: torch.Tensor, max_new_tokens: int = 64,
        temperature: float = 0.7,
    ) -> torch.Tensor:
        """Autoregressive generation.

        Args:
            prompt_ids: Prompt token IDs [batch, prompt_len].
            max_new_tokens: Tokens to generate.
            temperature: Sampling temperature.

        Returns:
            Full sequence [batch, prompt_len + max_new_tokens].
        """
        ids = prompt_ids
        for _ in range(max_new_tokens):
            if ids.shape[1] >= self.config.max_seq_len:
                ids = ids[:, -self.config.max_seq_len:]
            logits = self.forward(ids)[:, -1, :] / max(temperature, 1e-8)
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, 1)
            ids = torch.cat([ids, next_token], dim=1)
        return ids


class SimpleFlowModel(nn.Module):
    """Minimal flow matching model (velocity predictor) for testing.

    Predicts velocity field v_θ(x_t, t, condition).
    """

    def __init__(self, config: FlowModelConfig):
        super().__init__()
        self.config = config
        flat_dim = config.latent_channels * config.latent_dim * config.latent_dim

        self.time_embed = nn.Sequential(
            nn.Linear(1, config.hidden_dim),
            nn.SiLU(),
            nn.Linear(config.hidden_dim, config.hidden_dim),
        )
        self.cond_proj = nn.Linear(config.condition_dim, config.hidden_dim)

        self.net = nn.Sequential(
            nn.Linear(flat_dim + config.hidden_dim * 2, config.hidden_dim),
            nn.SiLU(),
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.SiLU(),
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.SiLU(),
            nn.Linear(config.hidden_dim, flat_dim),
        )

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        condition: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Predict velocity field.

        Args:
            x_t: Noisy latent [batch, C, H, W] or [batch, flat_dim].
            t: Timestep [batch] or scalar.
            condition: Optional conditioning [batch, cond_dim].

        Returns:
            Velocity field, same shape as x_t.
        """
        original_shape = x_t.shape
        B = x_t.shape[0]

        x_flat = x_t.reshape(B, -1)

        if isinstance(t, (int, float)):
            t_tensor = torch.full((B, 1), t, device=x_t.device, dtype=x_t.dtype)
        else:
            t_tensor = t.reshape(B, 1).to(x_t.dtype)

        t_emb = self.time_embed(t_tensor)

        if condition is not None:
            c_emb = self.cond_proj(condition)
        else:
            c_emb = torch.zeros(B, self.config.hidden_dim, device=x_t.device)

        h = torch.cat([x_flat, t_emb, c_emb], dim=-1)
        v = self.net(h)
        return v.reshape(original_shape)
