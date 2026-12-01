"""Unit tests for PPOAgent, ActorCriticNetwork, and RolloutBuffer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.agents.ppo_agent import (
    ActorCriticNetwork,
    PPOAgent,
    PPOConfig,
    RolloutBuffer,
)


def test_actor_critic_network_shapes_and_probabilities() -> None:
    """Verify ActorCriticNetwork outputs valid probabilities, log_probs, entropy, and V(s)."""
    net = ActorCriticNetwork(state_dim=7, action_dim=6, hidden_dim=32, value_scale=10.0)

    # Batch input
    batch = torch.randn(8, 7, dtype=torch.float32)
    actions, log_probs, entropy, values, probs = net.get_action_and_value(batch)
    assert actions.shape == (8,)
    assert log_probs.shape == (8,)
    assert entropy.shape == (8,)
    assert values.shape == (8,)
    assert probs.shape == (8, 6)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(8), atol=1e-5)
    assert torch.isfinite(values).all()

    # Single 1D input
    single = batch[0]
    act1, lp1, ent1, val1, p1 = net.get_action_and_value(single, deterministic=True)
    assert act1.ndim == 0
    assert lp1.ndim == 0
    assert ent1.ndim == 0
    assert val1.ndim == 0
    assert p1.shape == (6,)
    assert int(act1.item()) == int(torch.argmax(p1).item())


def test_rollout_buffer_exact_gae_and_episode_boundaries() -> None:
    """Verify exact GAE(lambda) calculation and episode terminal boundary masking."""
    buf = RolloutBuffer(capacity=4, state_dim=7, device=torch.device("cpu"))
    assert len(buf) == 0

    with pytest.raises(ValueError, match="Cannot compute GAE"):
        buf.compute_returns_and_advantages(last_value=0.0)

    s = np.zeros(7, dtype=np.float32)
    # Step 0: non-terminal, r=-1, V(s0)=-10
    buf.add(s, action=0, log_prob=-1.0, reward=-1.0, done=False, value=-10.0)
    # Step 1: terminal (done=True), r=+20, V(s1)=+15 -> bootstrap must be masked to 0!
    buf.add(s, action=0, log_prob=-1.0, reward=20.0, done=True, value=15.0)
    # Step 2: new episode, non-terminal, r=-2, V(s2)=-8
    buf.add(s, action=1, log_prob=-1.0, reward=-2.0, done=False, value=-8.0)
    # Step 3: non-terminal, r=-3, V(s3)=-6, last_value=-4
    buf.add(s, action=1, log_prob=-1.0, reward=-3.0, done=False, value=-6.0)

    assert buf.is_full
    with pytest.raises(RuntimeError, match="RolloutBuffer is full"):
        buf.add(s, action=0, log_prob=-1.0, reward=0.0, done=False, value=0.0)

    gamma = 0.99
    lam = 0.95
    last_val = -4.0
    buf.compute_returns_and_advantages(last_value=last_val, gamma=gamma, gae_lambda=lam)

    # Hand-computed GAE backwards:
    # t=3: delta_3 = -3 + 0.99 * (-4) - (-6) = -0.96; A_3 = -0.96
    d3 = -3.0 + gamma * last_val - (-6.0)
    a3 = d3
    # t=2: delta_2 = -2 + 0.99 * (-6) - (-8) = 0.06; A_2 = d2 + 0.99*0.95*A_3
    d2 = -2.0 + gamma * (-6.0) - (-8.0)
    a2 = d2 + gamma * lam * a3
    # t=1 (done=True!): delta_1 = 20 + 0 - 15 = 5.0; A_1 = 5.0 (no leakage from t=2!)
    a1 = 20.0 - 15.0
    # t=0: delta_0 = -1 + 0.99 * 15 - (-10) = 23.85; A_0 = d0 + 0.99*0.95*A_1
    d0 = -1.0 + gamma * 15.0 - (-10.0)
    a0 = d0 + gamma * lam * a1

    np.testing.assert_allclose(buf.advantages, [a0, a1, a2, a3], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        buf.returns,
        buf.advantages + buf.values,
        rtol=1e-5,
        atol=1e-5,
    )

    batches = list(buf.get_minibatches(minibatch_size=2, rng=np.random.default_rng(0)))
    assert len(batches) == 2
    all_adv = torch.cat([b[3] for b in batches])
    assert float(all_adv.mean().item()) == pytest.approx(0.0, abs=1e-5)
    assert float(all_adv.std(unbiased=False).item()) == pytest.approx(1.0, abs=1e-4)


def test_ppo_agent_update_schedules_and_save_load(tmp_path: Path) -> None:
    """Verify PPO optimization step, linear schedule annealing, and checkpoint I/O."""
    cfg = PPOConfig(
        hidden_dim=32,
        rollout_steps=16,
        ppo_epochs=3,
        minibatch_size=8,
        lr=3e-4,
        lr_end=1e-5,
        entropy_coef=0.01,
        entropy_coef_end=0.002,
    )
    agent = PPOAgent(config=cfg, seed=42, device="cpu")

    lr_mid, ent_mid = agent.update_schedules(0.5)
    assert lr_mid == pytest.approx(0.5 * (3e-4 + 1e-5))
    assert ent_mid == pytest.approx(0.5 * (0.01 + 0.002))

    rng = np.random.default_rng(7)
    for i in range(16):
        s = rng.random(7, dtype=np.float32)
        act, lp, val, probs = agent.act(s)
        assert probs.shape == (6,)
        agent.store_transition(s, act, lp, reward=-1.5, done=(i == 15), value=val)

    metrics = agent.update(last_value=0.0)
    assert len(agent.buffer) == 0
    for key in ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction"):
        assert key in metrics
        assert np.isfinite(metrics[key])

    probe_states = rng.random((8, 7), dtype=np.float32)
    actions_before = [agent.select_action(s, eval_mode=True) for s in probe_states]

    ckpt_path = tmp_path / "ppo_ckpt.pt"
    agent.save(ckpt_path, metadata={"episode": 100, "mean_eval_reward": -58.0})
    assert ckpt_path.exists()

    restored = PPOAgent(config=cfg, seed=999, device="cpu")
    meta = restored.load(ckpt_path)
    assert meta == {"episode": 100, "mean_eval_reward": -58.0}
    actions_after = [restored.select_action(s, eval_mode=True) for s in probe_states]
    assert actions_before == actions_after
