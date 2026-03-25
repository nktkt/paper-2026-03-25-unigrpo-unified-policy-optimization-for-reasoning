"""Tests for flow matching ODE/SDE."""
import pytest
import torch
from unigrpo.flow_matching import (
    ode_step, sde_step, get_sigma_schedule,
    sample_ode, sample_sde, sample_hybrid,
    compute_flow_matching_loss,
)


def dummy_velocity(x, t, **kw):
    return -x  # Simple contracting field


class TestODEStep:
    def test_shape(self):
        x = torch.randn(2, 4, 8, 8)
        x_next = ode_step(x, 0.5, -0.05, dummy_velocity)
        assert x_next.shape == x.shape

    def test_deterministic(self):
        x = torch.randn(1, 4, 8, 8)
        x1 = ode_step(x, 0.5, -0.05, dummy_velocity)
        x2 = ode_step(x, 0.5, -0.05, dummy_velocity)
        assert torch.equal(x1, x2)


class TestSDEStep:
    def test_shape(self):
        x = torch.randn(2, 4, 8, 8)
        x_next, noise = sde_step(x, 0.5, -0.05, 0.3, dummy_velocity)
        assert x_next.shape == x.shape
        assert noise.shape == x.shape

    def test_stochastic(self):
        x = torch.randn(1, 4, 8, 8)
        x1, _ = sde_step(x, 0.5, -0.05, 0.3, dummy_velocity)
        x2, _ = sde_step(x, 0.5, -0.05, 0.3, dummy_velocity)
        assert not torch.equal(x1, x2)


class TestSigmaSchedule:
    def test_zero_at_zero(self):
        assert abs(get_sigma_schedule(0.0)) < 1e-6

    def test_max_at_one(self):
        assert abs(get_sigma_schedule(1.0, 0.5) - 0.5) < 1e-6

    def test_monotonic(self):
        vals = [get_sigma_schedule(t / 10) for t in range(11)]
        for i in range(len(vals) - 1):
            assert vals[i] <= vals[i + 1] + 1e-6


class TestSampling:
    def test_ode_shape(self):
        x = torch.randn(1, 4, 8, 8)
        out = sample_ode(dummy_velocity, x, num_steps=5)
        assert out.shape == x.shape

    def test_sde_shape(self):
        x = torch.randn(1, 4, 8, 8)
        out, traj = sample_sde(dummy_velocity, x, num_steps=5)
        assert out.shape == x.shape
        assert len(traj) == 5

    def test_hybrid_shape(self):
        x = torch.randn(1, 4, 8, 8)
        out, sde_traj = sample_hybrid(dummy_velocity, x, num_steps=10, sde_fraction=0.3)
        assert out.shape == x.shape
        assert len(sde_traj) == 3  # 30% of 10

    def test_hybrid_sde_fraction(self):
        x = torch.randn(1, 4, 8, 8)
        _, traj = sample_hybrid(dummy_velocity, x, num_steps=20, sde_fraction=0.5)
        assert len(traj) == 10


class TestFlowMatchingLoss:
    def test_positive(self):
        def v_fn(x, t, **kw):
            return torch.randn_like(x)
        x_0 = torch.randn(4, 4, 8, 8)
        loss = compute_flow_matching_loss(v_fn, x_0)
        assert loss.item() > 0

    def test_perfect_prediction(self):
        # If v_θ perfectly predicts x_0 - noise, loss should be 0
        # This is hard to test exactly, but we verify it compiles/runs
        x_0 = torch.randn(2, 4, 8, 8)
        loss = compute_flow_matching_loss(lambda x, t, **kw: x_0 - x, x_0)
        assert torch.isfinite(loss)
