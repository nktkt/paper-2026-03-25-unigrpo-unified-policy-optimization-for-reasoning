# UniGRPO: Unified Policy Optimization for Reasoning-Driven Visual Generation

**Unofficial** PyTorch implementation of [UniGRPO](https://arxiv.org/abs/2603.23500) (arXiv:2603.23500) by Liu et al. (CUHK & ByteDance Seed, 2026).

> **Disclaimer**: This is an independent reimplementation for educational purposes. Not affiliated with the original authors.

## What This Implements

UniGRPO formulates reasoning-driven image generation (**Prompt -> Thinking -> Image**) as a single Markov Decision Process and jointly optimizes text reasoning (via GRPO) and visual synthesis (via FlowGRPO) using sparse terminal rewards.

| Component | Paper Reference | Status |
|-----------|----------------|--------|
| Group-relative advantages | Eq. 1 | Implemented |
| Text GRPO (PPO clipping + KL) | Eq. 2 | Implemented |
| SDE exploration for flow matching | Eq. 3 | Implemented |
| Importance ratio computation | Eq. 4 | Implemented |
| RatioNorm normalization | Eq. 5 | Implemented |
| FlowGRPO-Fast (hybrid SDE-ODE) | Eq. 6 | Implemented |
| Joint objective J = J_Text + λ·J_Flow | Eq. 7 | Implemented |
| Velocity MSE regularization | Eq. 8 | Implemented |
| CFG-free training | Section 4.2 | Implemented |
| MDP formulation | Section 4.1 | Implemented |
| Full training pipeline | Section 5 | Implemented |
| Inference with CFG at test time | - | Implemented |

## Intentionally Omitted

- Bagel pretrained model backbone
- InternVL reward model
- GenEval / TA benchmark evaluation
- Multi-round interleaved generation
- Real image generation at 1024px

## Project Structure

```
unigrpo/
├── config.py           # All hyperparameter configs
├── flow_matching.py    # ODE/SDE sampling, flow matching loss
├── text_grpo.py        # Text GRPO: advantages, clipped loss, KL (Eq. 1-2)
├── flow_grpo.py        # FlowGRPO: RatioNorm, velocity MSE (Eq. 3-8)
├── unigrpo.py          # Unified trainer: joint optimization (Eq. 7)
├── mdp.py              # MDP formulation: states, actions, rewards
├── models.py           # Simple text + flow models for testing
├── rewards.py          # Reward function interfaces
├── train.py            # Full training pipeline with rollouts
└── inference.py        # Reasoning + image generation
```

## Installation

```bash
pip install -e ".[dev]"
```

## Quick Start

```python
from unigrpo import UniGRPOConfig, SimpleTextModel, SimpleFlowModel, UniGRPOTrainer
from unigrpo.config import TextModelConfig, FlowModelConfig
from unigrpo.rewards import random_reward

# Create models
text_model = SimpleTextModel(TextModelConfig())
flow_model = SimpleFlowModel(FlowModelConfig())

# Create trainer
trainer = UniGRPOTrainer(text_model, flow_model, random_reward, UniGRPOConfig())

# Train step (after rollout)
metrics = trainer.train_step(prompt_ids, rewards, token_ids_list, sde_trajectories)
```

## Key Equations

**Advantage** (Eq. 1): `A_i = (R_i - mean(R)) / std(R)`

**Text GRPO** (Eq. 2): `J_Text = 1/G Σ 1/|y| Σ [min(r·A, clip(r)·A) - β·KL]`

**SDE Step** (Eq. 3): `Δx = [v_θ + σ²/(2t)(x+(1-t)v_θ)]Δt + σ√Δt·ε`

**Velocity MSE** (Eq. 8): `L_MSE = ||v_θ(x,t,y) - v_ref(x,t,y)||²`

**Unified** (Eq. 7): `J = J_Text + λ · J_Flow`

## Testing

```bash
pytest tests/ -v   # 48 tests
```

## Example

```bash
python examples/demo.py
```

## Limitations

1. No real image generation (needs pretrained flow model)
2. Simple test models, not Bagel backbone
3. Random reward, not InternVL-based
4. Cannot reproduce paper's TA/GenEval scores

## Citation

```bibtex
@misc{liu2026unigrpo,
    title={UniGRPO: Unified Policy Optimization for Reasoning-Driven Visual Generation},
    author={Jie Liu and Zilyu Ye and others},
    year={2026},
    eprint={2603.23500},
    archivePrefix={arXiv},
}
```

## License

MIT - Unofficial implementation.
