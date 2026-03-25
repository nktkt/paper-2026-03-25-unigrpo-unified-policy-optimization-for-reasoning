"""Demo: UniGRPO components end-to-end."""
import torch
from unigrpo import (
    UniGRPOConfig, TextModelConfig, FlowModelConfig,
    SimpleTextModel, SimpleFlowModel, UniGRPOTrainer,
    compute_group_advantages, compute_velocity_mse,
    sample_hybrid, sample_ode,
)
from unigrpo.rewards import random_reward
from unigrpo.train import rollout


def main():
    print("=" * 60)
    print("UniGRPO Demo: Reasoning-Driven Visual Generation")
    print("=" * 60)

    text_cfg = TextModelConfig(vocab_size=128, hidden_dim=64, num_layers=1, num_heads=2, max_seq_len=64)
    flow_cfg = FlowModelConfig(latent_dim=4, latent_channels=2, hidden_dim=64, condition_dim=64)
    config = UniGRPOConfig(learning_rate=1e-4, log_interval=1)
    config.text.group_size = 2
    config.flow.num_timesteps = 10

    text_model = SimpleTextModel(text_cfg)
    flow_model = SimpleFlowModel(flow_cfg)

    print(f"\nText model params: {sum(p.numel() for p in text_model.parameters()):,}")
    print(f"Flow model params: {sum(p.numel() for p in flow_model.parameters()):,}")

    # 1. Group advantages
    print("\n--- Group Advantages (Eq. 1) ---")
    rewards = [0.9, 0.3, 0.7, 0.1]
    advs = compute_group_advantages(rewards)
    print(f"Rewards:    {rewards}")
    print(f"Advantages: {[f'{a:.2f}' for a in advs]}")

    # 2. Flow matching sampling
    print("\n--- Flow Matching Sampling ---")
    x_init = torch.randn(1, 2, 4, 4)
    def v_fn(x, t, **kw):
        return flow_model(x, t)
    x_ode = sample_ode(v_fn, x_init.clone(), num_steps=10)
    x_hybrid, sde_traj = sample_hybrid(v_fn, x_init.clone(), num_steps=10, sde_fraction=0.3)
    print(f"ODE output norm: {x_ode.norm():.4f}")
    print(f"Hybrid output norm: {x_hybrid.norm():.4f}")
    print(f"SDE steps recorded: {len(sde_traj)}")

    # 3. Velocity MSE (Eq. 8)
    print("\n--- Velocity MSE Regularization (Eq. 8) ---")
    v1 = torch.randn(2, 4, 8, 8)
    v2 = v1 + torch.randn_like(v1) * 0.1
    mse = compute_velocity_mse(v1, v2)
    print(f"Velocity MSE: {mse.tolist()}")

    # 4. Training step
    print("\n--- UniGRPO Training (3 steps) ---")
    trainer = UniGRPOTrainer(text_model, flow_model, random_reward, config)

    prompt_ids = torch.randint(2, text_cfg.vocab_size, (8,))
    for step in range(3):
        rollout_data = rollout(
            text_model, flow_model, prompt_ids, G=2,
            max_reasoning_tokens=16, num_flow_steps=10,
            sde_fraction=0.3, latent_shape=(1, 2, 4, 4),
        )
        rewards = [random_reward(None) for _ in range(2)]
        metrics = trainer.train_step(
            prompt_ids, rewards,
            rollout_data["token_ids_list"],
            rollout_data["sde_trajectories"],
        )
        print(f"  Step {step}: total={metrics['total_loss']:.4f} "
              f"text={metrics['text_loss']:.4f} flow={metrics['flow_loss']:.4f}")

    # 5. Inference
    print("\n--- Inference ---")
    from unigrpo.inference import generate
    result = generate(
        text_model, flow_model, prompt_ids,
        max_reasoning_tokens=16, num_flow_steps=20,
        latent_shape=(1, 2, 4, 4),
    )
    print(f"Reasoning tokens: {result['reasoning_ids'].shape}")
    print(f"Image latent: {result['image_latent'].shape}")

    print("\n" + "=" * 60)
    print("Demo complete!")


if __name__ == "__main__":
    main()
