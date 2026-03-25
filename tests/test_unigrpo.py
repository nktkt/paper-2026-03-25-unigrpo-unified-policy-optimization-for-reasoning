"""Tests for UniGRPO unified trainer."""
import pytest
import torch
from unigrpo.config import UniGRPOConfig, TextModelConfig, FlowModelConfig
from unigrpo.models import SimpleTextModel, SimpleFlowModel
from unigrpo.unigrpo import UniGRPOTrainer
from unigrpo.rewards import random_reward
from unigrpo.flow_matching import sample_hybrid


@pytest.fixture
def trainer():
    text_cfg = TextModelConfig(vocab_size=64, hidden_dim=32, num_layers=1, num_heads=2, max_seq_len=32)
    flow_cfg = FlowModelConfig(latent_dim=4, latent_channels=2, hidden_dim=32, condition_dim=32)
    config = UniGRPOConfig(learning_rate=1e-4)
    config.text.group_size = 2
    config.flow.num_timesteps = 5
    config.flow.sde_fraction = 0.4

    text_model = SimpleTextModel(text_cfg)
    flow_model = SimpleFlowModel(flow_cfg)
    return UniGRPOTrainer(text_model, flow_model, random_reward, config)


class TestUniGRPOTrainer:
    def test_train_step(self, trainer):
        G = 2
        prompt = torch.randint(2, 64, (8,))
        token_ids = [torch.randint(2, 64, (16,)) for _ in range(G)]
        rewards = [0.8, 0.2]

        # Generate SDE trajectories
        sde_trajs = []
        for _ in range(G):
            x_init = torch.randn(1, 2, 4, 4)
            def v_fn(x, t, **kw):
                return trainer.flow_model(x, t)
            _, traj = sample_hybrid(v_fn, x_init, num_steps=5, sde_fraction=0.4)
            sde_trajs.append(traj)

        metrics = trainer.train_step(prompt, rewards, token_ids, sde_trajs)
        assert "total_loss" in metrics
        assert "text_loss" in metrics
        assert "flow_loss" in metrics
        assert torch.isfinite(torch.tensor(metrics["total_loss"]))

    def test_text_loss(self, trainer):
        token_ids = [torch.randint(2, 64, (12,)) for _ in range(2)]
        advs = [1.0, -1.0]
        loss = trainer.compute_text_loss(token_ids, advs)
        assert loss.ndim == 0
        assert torch.isfinite(loss)

    def test_sync_old_models(self, trainer):
        # Modify current model
        with torch.no_grad():
            for p in trainer.text_model.parameters():
                p.add_(1.0)
        trainer._sync_old_models()
        for p1, p2 in zip(trainer.text_model.parameters(), trainer.text_old.parameters()):
            assert torch.equal(p1.data, p2.data)
