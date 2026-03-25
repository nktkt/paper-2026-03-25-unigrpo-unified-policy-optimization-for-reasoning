# Implementation Plan: UniGRPO

## Summary

UniGRPO formulates reasoning-driven image generation (Prompt -> Thinking -> Image)
as a single Markov Decision Process and jointly optimizes text (AR next-token)
and image (flow matching) generation policies via GRPO with sparse terminal rewards.

Key innovations:
1. Unified MDP across text + image modalities
2. Standard GRPO for text reasoning + FlowGRPO for visual synthesis
3. CFG-free training for linear, unbranched rollouts
4. Velocity-field MSE regularization instead of latent KL

## MVP Scope

### Included
1. **MDP formulation** - State/action/transition/reward for text+image phases
2. **Text GRPO** - Group advantages, PPO clipping, KL penalty (Eq. 1-2)
3. **Flow matching** - ODE/SDE sampling, velocity field prediction (Eq. 3)
4. **FlowGRPO** - SDE exploration, RatioNorm, FlowGRPO-Fast hybrid (Eq. 4-6)
5. **UniGRPO** - Joint objective J = J_Text + λ·J_Flow (Eq. 7)
6. **Velocity MSE** regularization (Eq. 8)
7. **Reward functions** - Differentiable and black-box reward interfaces
8. **Training pipeline** - Full training loop with rollout, advantage, update
9. **Inference pipeline** - Text reasoning + image generation
10. **Comprehensive tests** for all components

### Explicitly NOT included (Non-goals)
- Bagel pretrained model weights
- InternVL reward model
- Full GenEval / TA benchmark evaluation
- Multi-round interleaved generation
- Real image generation at 1024px

## Key Equations

- **Advantage (Eq. 1):** A_i = (R_i - mean(R)) / std(R)
- **Text GRPO (Eq. 2):** J_Text = 1/G Σ_i 1/|y_i| Σ_k [min(r·A, clip(r)·A) - β_txt·KL]
- **SDE sampling (Eq. 3):** Δx = [v_θ + σ²/(2t)(x+(1-t)v_θ)]Δt + σ√Δt·ε
- **RatioNorm (Eq. 5):** log r̃ = σ√Δt · [log r + ||Δμ||²/(2σ²Δt)]
- **Flow GRPO (Eq. 6):** J_Flow over T_SDE timesteps with normalized ratios
- **Unified (Eq. 7):** J = J_Text + λ·J_Flow
- **Velocity MSE (Eq. 8):** L_MSE = ||v_θ(x,t,y) - v_ref(x,t,y)||²

## File Plan

| File | Purpose |
|------|---------|
| `unigrpo/config.py` | All configuration dataclasses |
| `unigrpo/flow_matching.py` | Flow matching ODE/SDE, velocity field |
| `unigrpo/text_grpo.py` | Text GRPO (Eq. 1-2) |
| `unigrpo/flow_grpo.py` | FlowGRPO (Eq. 3-6) + RatioNorm + velocity MSE |
| `unigrpo/unigrpo.py` | Unified framework (Eq. 7-8) + joint optimization |
| `unigrpo/mdp.py` | MDP formulation (states, actions, rewards) |
| `unigrpo/rewards.py` | Reward function interfaces |
| `unigrpo/models.py` | Simple text + flow models for testing |
| `unigrpo/train.py` | Full training pipeline |
| `unigrpo/inference.py` | Inference: reasoning + generation |

## Test Plan
1. Flow matching: ODE/SDE integration, velocity shapes
2. Text GRPO: advantages, loss, clipping, KL
3. FlowGRPO: SDE exploration, RatioNorm, velocity MSE
4. UniGRPO: joint loss, gradient flow
5. MDP: state transitions, reward assignment
6. Integration: end-to-end training step

## Risks
- SDE numerical stability at small timesteps
- RatioNorm with zero variance
- Joint optimization balance between text/image
