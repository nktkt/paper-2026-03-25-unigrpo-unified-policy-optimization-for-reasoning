"""Tests for FlowGRPO."""
import math
import pytest
import torch
from unigrpo.flow_grpo import (
    compute_flow_importance_ratio, ratio_norm,
    compute_velocity_mse, compute_flow_grpo_step_loss, compute_flow_grpo_loss,
)


class TestImportanceRatio:
    def test_same_policy_ratio_zero(self):
        v = torch.randn(2, 4, 8, 8)
        x = torch.randn(2, 4, 8, 8)
        noise = torch.randn(2, 4, 8, 8)
        lr = compute_flow_importance_ratio(v, v, x, noise, 0.3, -0.05, 0.5)
        assert torch.allclose(lr, torch.zeros_like(lr), atol=1e-4)

    def test_shape(self):
        B = 3
        v1 = torch.randn(B, 4, 8, 8)
        v2 = torch.randn(B, 4, 8, 8)
        x = torch.randn(B, 4, 8, 8)
        noise = torch.randn(B, 4, 8, 8)
        lr = compute_flow_importance_ratio(v1, v2, x, noise, 0.3, -0.05, 0.5)
        assert lr.shape == (B,)


class TestRatioNorm:
    def test_shape(self):
        lr = torch.randn(4)
        v1 = torch.randn(4, 4, 8, 8)
        v2 = torch.randn(4, 4, 8, 8)
        rn = ratio_norm(lr, v1, v2, 0.3, -0.05)
        assert rn.shape == (4,)

    def test_same_policy(self):
        v = torch.randn(2, 4, 8, 8)
        lr = torch.zeros(2)
        rn = ratio_norm(lr, v, v, 0.3, -0.05)
        assert torch.allclose(rn, torch.zeros_like(rn), atol=1e-4)


class TestVelocityMSE:
    def test_same_zero(self):
        v = torch.randn(2, 4, 8, 8)
        mse = compute_velocity_mse(v, v)
        assert torch.allclose(mse, torch.zeros(2), atol=1e-6)

    def test_positive(self):
        v1 = torch.randn(2, 4, 8, 8)
        v2 = torch.randn(2, 4, 8, 8)
        mse = compute_velocity_mse(v1, v2)
        assert (mse > 0).all()

    def test_shape(self):
        mse = compute_velocity_mse(torch.randn(3, 4, 8, 8), torch.randn(3, 4, 8, 8))
        assert mse.shape == (3,)


class TestFlowGRPOStepLoss:
    def test_scalar(self):
        B = 2
        shape = (B, 4, 8, 8)
        loss = compute_flow_grpo_step_loss(
            torch.randn(shape, requires_grad=True),
            torch.randn(shape), torch.randn(shape),
            torch.randn(shape), torch.randn(shape),
            sigma=0.3, dt=-0.05, t=0.5, advantage=1.0,
        )
        assert loss.ndim == 0
        assert torch.isfinite(loss)

    def test_gradient(self):
        v_new = torch.randn(1, 4, 8, 8, requires_grad=True)
        loss = compute_flow_grpo_step_loss(
            v_new, torch.randn_like(v_new), torch.randn_like(v_new),
            torch.randn_like(v_new), torch.randn_like(v_new),
            0.3, -0.05, 0.5, 1.0,
        )
        loss.backward()
        assert v_new.grad is not None


class TestFlowGRPOLoss:
    def test_empty(self):
        assert compute_flow_grpo_loss([]).item() == 0.0

    def test_average(self):
        losses = [torch.tensor(1.0), torch.tensor(3.0)]
        assert compute_flow_grpo_loss(losses).item() == 2.0
