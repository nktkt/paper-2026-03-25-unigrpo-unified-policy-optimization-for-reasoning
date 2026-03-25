"""Tests for simple models."""
import pytest
import torch
from unigrpo.models import SimpleTextModel, SimpleFlowModel
from unigrpo.config import TextModelConfig, FlowModelConfig


class TestSimpleTextModel:
    def test_forward_shape(self):
        cfg = TextModelConfig(vocab_size=100, hidden_dim=64, num_layers=1, num_heads=2, max_seq_len=32)
        model = SimpleTextModel(cfg)
        ids = torch.randint(0, 100, (2, 16))
        logits = model(ids)
        assert logits.shape == (2, 16, 100)

    def test_log_probs(self):
        cfg = TextModelConfig(vocab_size=100, hidden_dim=64, num_layers=1, num_heads=2)
        model = SimpleTextModel(cfg)
        ids = torch.randint(0, 100, (1, 10))
        lp = model.get_log_probs(ids)
        assert lp.shape == (1, 9)
        assert (lp <= 0).all()

    def test_generate(self):
        cfg = TextModelConfig(vocab_size=100, hidden_dim=64, num_layers=1, num_heads=2, max_seq_len=32)
        model = SimpleTextModel(cfg)
        prompt = torch.randint(0, 100, (1, 4))
        out = model.generate(prompt, max_new_tokens=8)
        assert out.shape == (1, 12)


class TestSimpleFlowModel:
    def test_forward_4d(self):
        cfg = FlowModelConfig(latent_dim=8, latent_channels=4, hidden_dim=64, condition_dim=32)
        model = SimpleFlowModel(cfg)
        x = torch.randn(2, 4, 8, 8)
        t = torch.tensor([0.5, 0.3])
        cond = torch.randn(2, 32)
        v = model(x, t, condition=cond)
        assert v.shape == x.shape

    def test_forward_no_cond(self):
        cfg = FlowModelConfig(latent_dim=8, latent_channels=4, hidden_dim=64)
        model = SimpleFlowModel(cfg)
        x = torch.randn(1, 4, 8, 8)
        v = model(x, 0.5)
        assert v.shape == x.shape

    def test_gradient(self):
        cfg = FlowModelConfig(latent_dim=8, latent_channels=4, hidden_dim=64)
        model = SimpleFlowModel(cfg)
        x = torch.randn(1, 4, 8, 8, requires_grad=True)
        v = model(x, 0.5)
        v.sum().backward()
        assert x.grad is not None
