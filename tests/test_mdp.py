"""Tests for MDP formulation."""
import pytest
import torch
from unigrpo.mdp import TextState, ImageState, Trajectory, MultimodalMDP


class TestTextState:
    def test_context(self):
        s = TextState("hello", [1, 2, 3])
        assert s.context == [1, 2, 3]


class TestTrajectory:
    def test_default_reward(self):
        t = Trajectory("prompt", [1, 2], "reasoning", torch.randn(4, 8, 8))
        assert t.reward == 0.0


class TestMDP:
    def test_text_transition(self):
        mdp = MultimodalMDP()
        s = TextState("prompt", [1, 2])
        s2 = mdp.text_transition(s, 3)
        assert s2.generated_tokens == [1, 2, 3]

    def test_image_transition(self):
        mdp = MultimodalMDP()
        s = ImageState("p", "r", torch.randn(4, 8, 8), 1.0)
        x_next = torch.randn(4, 8, 8)
        s2 = mdp.image_transition(s, x_next, 0.9)
        assert s2.t == 0.9

    def test_create_trajectories(self):
        mdp = MultimodalMDP(lambda t: 0.5)
        trajs = mdp.create_trajectories(
            "prompt", ["think1", "think2"], [[1], [2]],
            [torch.randn(4, 8, 8), torch.randn(4, 8, 8)],
        )
        assert len(trajs) == 2
        assert trajs[0].reward == 0.5
