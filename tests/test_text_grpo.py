"""Tests for Text GRPO."""
import math
import pytest
import torch
from unigrpo.text_grpo import compute_group_advantages, compute_text_grpo_loss, compute_text_grpo_batch_loss


class TestGroupAdvantages:
    def test_normalization(self):
        advs = compute_group_advantages([1.0, 0.0, 0.0, 1.0])
        assert abs(sum(advs) / len(advs)) < 1e-6

    def test_single(self):
        assert compute_group_advantages([5.0]) == [0.0]

    def test_empty(self):
        assert compute_group_advantages([]) == []

    def test_equal(self):
        advs = compute_group_advantages([1.0, 1.0, 1.0])
        for a in advs:
            assert abs(a) < 1e-6

    def test_ordering(self):
        advs = compute_group_advantages([0.0, 1.0])
        assert advs[0] < 0 and advs[1] > 0


class TestTextGRPOLoss:
    def test_scalar_output(self):
        T = 8
        lp_new = torch.randn(T, requires_grad=True)
        lp_old = torch.randn(T)
        lp_ref = torch.randn(T)
        mask = torch.ones(T)
        loss = compute_text_grpo_loss(lp_new, lp_old, lp_ref, 1.0, mask)
        assert loss.ndim == 0
        assert torch.isfinite(loss)

    def test_gradient_flows(self):
        T = 8
        lp_new = torch.randn(T, requires_grad=True)
        loss = compute_text_grpo_loss(
            lp_new, torch.randn(T), torch.randn(T), 1.0, torch.ones(T),
        )
        loss.backward()
        assert lp_new.grad is not None

    def test_mask_respected(self):
        T = 8
        lp = torch.randn(T, requires_grad=True)
        mask_full = torch.ones(T)
        mask_half = torch.cat([torch.ones(4), torch.zeros(4)])
        loss_full = compute_text_grpo_loss(lp, torch.zeros(T), torch.zeros(T), 1.0, mask_full)
        lp2 = lp.detach().clone().requires_grad_(True)
        loss_half = compute_text_grpo_loss(lp2, torch.zeros(T), torch.zeros(T), 1.0, mask_half)
        assert not torch.allclose(loss_full, loss_half)


class TestBatchLoss:
    def test_average(self):
        G = 3
        T = 6
        all_new = [torch.randn(T, requires_grad=True) for _ in range(G)]
        all_old = [torch.randn(T) for _ in range(G)]
        all_ref = [torch.randn(T) for _ in range(G)]
        advs = [1.0, -1.0, 0.0]
        masks = [torch.ones(T) for _ in range(G)]
        loss = compute_text_grpo_batch_loss(all_new, all_old, all_ref, advs, masks)
        assert loss.ndim == 0

    def test_empty(self):
        loss = compute_text_grpo_batch_loss([], [], [], [], [])
        assert loss.item() == 0.0
