"""MDP formulation for interleaved generation.

Models the "Prompt -> Thinking -> Image" sequence as a single MDP
(S, A, P, R) as described in Section 4.1:
- Text phase: s=(c, y_{<k}), a=token from vocab
- Image phase: s=(c, y, x_t, t), a=denoised latent x_{t-dt}
- Reward: sparse terminal R(x_0, c) after full denoising

Based on "UniGRPO" (arXiv:2603.23500), Section 4.1.
"""

from dataclasses import dataclass
from typing import List, Optional

import torch


@dataclass
class TextState:
    """State during text reasoning phase."""
    prompt: str
    generated_tokens: List[int]

    @property
    def context(self) -> List[int]:
        return self.generated_tokens


@dataclass
class ImageState:
    """State during image generation phase."""
    prompt: str
    reasoning_text: str
    x_t: torch.Tensor    # Noisy latent
    t: float             # Current flow timestep


@dataclass
class Trajectory:
    """Complete trajectory: text reasoning + image generation."""
    prompt: str
    reasoning_tokens: List[int]
    reasoning_text: str
    image_latent: torch.Tensor  # Final x_0
    reward: float = 0.0

    # For policy gradient computation
    text_log_probs: Optional[torch.Tensor] = None
    image_sde_info: Optional[List[dict]] = None


class MultimodalMDP:
    """MDP for reasoning-driven image generation.

    Manages transitions through text and image phases,
    and assigns sparse terminal rewards.
    """

    def __init__(self, reward_fn=None):
        self.reward_fn = reward_fn

    def text_transition(self, state: TextState, token: int) -> TextState:
        """Append a token to the text state."""
        return TextState(
            prompt=state.prompt,
            generated_tokens=state.generated_tokens + [token],
        )

    def image_transition(
        self, state: ImageState, x_next: torch.Tensor, t_next: float,
    ) -> ImageState:
        """Advance image latent to next timestep."""
        return ImageState(
            prompt=state.prompt,
            reasoning_text=state.reasoning_text,
            x_t=x_next,
            t=t_next,
        )

    def compute_reward(self, trajectory: Trajectory) -> float:
        """Compute sparse terminal reward on the completed trajectory.

        Args:
            trajectory: Complete text+image trajectory.

        Returns:
            Reward value (higher = better).
        """
        if self.reward_fn is not None:
            return self.reward_fn(trajectory)
        # Default: random reward for testing
        return 0.0

    def create_trajectories(
        self,
        prompt: str,
        reasoning_texts: List[str],
        reasoning_token_lists: List[List[int]],
        image_latents: List[torch.Tensor],
        text_log_probs: Optional[List[torch.Tensor]] = None,
        image_sde_infos: Optional[List[List[dict]]] = None,
    ) -> List[Trajectory]:
        """Create G complete trajectories from rollout results.

        Args:
            prompt: Input prompt.
            reasoning_texts: G reasoning chains.
            reasoning_token_lists: G token ID lists.
            image_latents: G final image latents.
            text_log_probs: Optional log probs per trajectory.
            image_sde_infos: Optional SDE trajectory info.

        Returns:
            List of G Trajectory objects with rewards.
        """
        G = len(reasoning_texts)
        trajectories = []

        for i in range(G):
            traj = Trajectory(
                prompt=prompt,
                reasoning_tokens=reasoning_token_lists[i],
                reasoning_text=reasoning_texts[i],
                image_latent=image_latents[i],
                text_log_probs=text_log_probs[i] if text_log_probs else None,
                image_sde_info=image_sde_infos[i] if image_sde_infos else None,
            )
            traj.reward = self.compute_reward(traj)
            trajectories.append(traj)

        return trajectories
