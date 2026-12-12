"""Smoke / unit tests for the vectorized v1 agents and training pipeline."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

import src.envs  # noqa: F401
from src.agents.dqn_v1 import DQNAgentV1, DQNV1Config
from src.agents.ppo_v1 import PPOAgentV1, PPOV1Config
from src.envs import RaceStrategyV1Env
from src.evaluation.race_runner_v1 import AgentPolicy, run_race
from src.training.vec_env import (
    TEST_SEEDS,
    TRAIN_SEED_START,
    VALIDATION_SEEDS,
    VecRaceEnv,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_seed_ranges_are_disjoint():
    assert not set(TEST_SEEDS) & set(VALIDATION_SEEDS)
    assert len(TEST_SEEDS) == 50
    assert max(max(TEST_SEEDS), max(VALIDATION_SEEDS)) < TRAIN_SEED_START


def test_vec_env_autoreset_and_unique_seeds():
    vec = VecRaceEnv(4, seed_start=TRAIN_SEED_START)
    obs = vec.reset()
    assert obs.shape == (4, 13)
    seeds: list[int] = []
    for _ in range(120):
        obs, next_obs, rewards, dones, finished = vec.step(np.ones(4, dtype=np.int64))
        assert obs.shape == next_obs.shape == (4, 13)
        seeds.extend(rec.seed for rec in finished)
    assert len(seeds) >= 4 and len(seeds) == len(set(seeds))
    assert all(s >= TRAIN_SEED_START for s in seeds)


def test_ppo_agent_acts_updates_and_roundtrips(tmp_path):
    cfg = replace(PPOV1Config(), n_envs=4, rollout_len=16, minibatch_size=32, ppo_epochs=2)
    agent = PPOAgentV1(cfg, seed=0)
    vec = VecRaceEnv(4, seed_start=TRAIN_SEED_START)
    obs = vec.reset()
    for _ in range(cfg.rollout_len):
        actions, logp, values = agent.act_batch(obs)
        assert actions.shape == (4,) and np.all((actions >= 0) & (actions < 8))
        next_obs, _, rewards, dones, _ = vec.step(actions)
        agent.store(obs, actions, logp, rewards, dones, values)
        obs = next_obs
    assert agent.rollout_full
    stats = agent.update(obs)
    assert not agent.rollout_full
    assert all(np.isfinite(v) for v in stats.values())

    path = tmp_path / "ppo.pt"
    agent.save(path, {"x": 1})
    clone = PPOAgentV1(cfg, seed=1)
    assert clone.load(path) == {"x": 1}
    o = obs[0]
    assert clone.select_action(o) == agent.select_action(o)
    probs = agent.action_probs(o)
    assert probs.shape == (8,) and probs.sum() == pytest.approx(1.0, abs=1e-5)


def test_ppo_gae_matches_manual_computation():
    cfg = replace(PPOV1Config(), n_envs=1, rollout_len=3, gamma=0.9, gae_lambda=0.5)
    agent = PPOAgentV1(cfg)
    rewards = [1.0, 2.0, 3.0]
    values = [0.5, 0.4, 0.3]
    dones = [False, False, True]
    for r, v, d in zip(rewards, values, dones):
        agent.store(
            np.zeros((1, 13), np.float32),
            np.zeros(1, np.int64),
            np.zeros(1, np.float32),
            np.array([r], np.float32),
            np.array([d]),
            np.array([v], np.float32),
        )
    adv, ret = agent._compute_gae(np.array([9.9], np.float32))
    d2 = 3.0 - 0.3  # terminal: no bootstrap
    d1 = 2.0 + 0.9 * 0.3 - 0.4
    d0 = 1.0 + 0.9 * 0.4 - 0.5
    a2 = d2
    a1 = d1 + 0.9 * 0.5 * a2
    a0 = d0 + 0.9 * 0.5 * a1
    np.testing.assert_allclose(adv[:, 0], [a0, a1, a2], rtol=1e-5)
    np.testing.assert_allclose(ret[:, 0], np.array([a0, a1, a2]) + np.array(values), rtol=1e-5)


def test_dqn_agent_double_dqn_learning_step_and_roundtrip(tmp_path):
    cfg = replace(DQNV1Config(), batch_size=32, warmup_steps=64, hidden_dim=32, buffer_capacity=2000)
    agent = DQNAgentV1(cfg, seed=0)
    vec = VecRaceEnv(4, seed_start=TRAIN_SEED_START)
    obs = vec.reset()
    losses = []
    for _ in range(60):
        actions = agent.act_batch(obs, epsilon=1.0)
        next_obs, true_next, rewards, dones, _ = vec.step(actions)
        agent.store_batch(obs, actions, rewards, true_next, dones)
        loss = agent.learn()
        if loss is not None:
            losses.append(loss)
        obs = next_obs
    assert losses and all(np.isfinite(losses))
    # Polyak: target moved but did not jump to the online weights
    online = torch.cat([p.flatten() for p in agent.online_net.parameters()])
    target = torch.cat([p.flatten() for p in agent.target_net.parameters()])
    assert not torch.equal(online, target)

    path = tmp_path / "dqn.pt"
    agent.save(path, {"k": "v"})
    clone = DQNAgentV1(cfg, seed=3)
    assert clone.load(path) == {"k": "v"}
    np.testing.assert_allclose(clone.q_values(obs[0]), agent.q_values(obs[0]), rtol=1e-5)


def test_dqn_exploration_pace_vs_pit_split():
    agent = DQNAgentV1(replace(DQNV1Config(), pit_explore_prob=0.1), seed=0)
    obs = np.zeros((4000, 13), dtype=np.float32)
    actions = agent.act_batch(obs, epsilon=1.0)
    pit_frac = float(np.mean(actions >= 3))
    assert 0.06 < pit_frac < 0.14
    assert set(np.unique(actions)) <= set(range(8))
    assert agent.epsilon_at(0) == 1.0 and agent.epsilon_at(10**9) == pytest.approx(
        agent.config.epsilon_end
    )


def test_benchmark_table_and_highlight_discovery():
    from src.evaluation.benchmark_v1 import (
        build_benchmark_table,
        find_highlights,
        format_markdown_table,
        timeline,
    )
    from src.evaluation.race_runner_v1 import BotPolicy, RandomPolicy, run_many

    env = RaceStrategyV1Env()
    seeds = list(range(12))
    heur = run_many(env, BotPolicy(), seeds, keep_log=True)
    rnd = run_many(env, RandomPolicy(), seeds, keep_log=True)
    results = {"ppo": heur, "ddqn": heur, "heuristic": heur, "random": rnd}
    table = build_benchmark_table(results)
    assert table["overall"]["heuristic"]["n"] == 12
    assert table["overall"]["ppo"]["time_saved_vs_heuristic"] == pytest.approx(0.0)
    md = format_markdown_table(table)
    assert "PPO-Clip + GAE" in md and "ReactiveHeuristicBot" in md

    # Check highlight ranking and timeline formatting when agent beats heuristic
    highlights = find_highlights(heur, rnd, top_k=2, min_drama=0.0)
    assert len(highlights) >= 1
    tl = timeline(heur[0], rnd[0], "PPO")
    assert isinstance(tl, list)


def test_ppo_training_pipeline_smoke(tmp_path):
    from scripts.train_ppo_v1 import train_ppo_v1

    cfg = replace(PPOV1Config(), n_envs=4, rollout_len=25, minibatch_size=50, ppo_epochs=1, hidden_dim=32)
    summary = train_ppo_v1(
        episodes=16, seed=1, config=cfg, eval_every=1, checkpoint_path=tmp_path / "p.pt", verbose=False
    )
    assert (tmp_path / "p.pt").exists() and summary["episodes"] >= 16


def test_dqn_training_pipeline_smoke(tmp_path):
    from scripts.train_dqn_v1 import train_dqn_v1

    cfg = replace(DQNV1Config(), hidden_dim=32, warmup_steps=100, batch_size=32, updates_per_vec_step=1)
    summary = train_dqn_v1(
        episodes=10,
        seed=1,
        config=cfg,
        n_envs=4,
        eval_every_episodes=5,
        checkpoint_path=tmp_path / "d.pt",
        verbose=False,
    )
    assert (tmp_path / "d.pt").exists() and summary["episodes"] >= 10


@pytest.mark.skipif(
    not (PROJECT_ROOT / "checkpoints" / "v1_ppo.pt").exists(),
    reason="v1 PPO checkpoint not trained yet",
)
def test_trained_ppo_checkpoint_beats_heuristic_on_50_unseen_seeds():
    from src.evaluation.race_runner_v1 import BotPolicy, run_many

    env = RaceStrategyV1Env()
    agent = PPOAgentV1()
    agent.load(PROJECT_ROOT / "checkpoints" / "v1_ppo.pt")
    ppo_res = run_many(env, AgentPolicy(agent, "ppo"), TEST_SEEDS, keep_log=False)
    heur_res = run_many(env, BotPolicy(), TEST_SEEDS, keep_log=False)
    assert np.mean([r.total_reward for r in ppo_res]) > np.mean([r.total_reward for r in heur_res])
    assert np.mean([r.fia_ok for r in ppo_res]) >= 0.95
    assert np.mean([r.dnf for r in ppo_res]) <= 0.05


@pytest.mark.skipif(
    not (PROJECT_ROOT / "checkpoints" / "v1_ddqn.pt").exists(),
    reason="v1 DDQN checkpoint not trained yet",
)
def test_trained_ddqn_checkpoint_beats_heuristic_on_50_unseen_seeds():
    from src.evaluation.race_runner_v1 import BotPolicy, run_many

    env = RaceStrategyV1Env()
    agent = DQNAgentV1()
    agent.load(PROJECT_ROOT / "checkpoints" / "v1_ddqn.pt")
    ddqn_res = run_many(env, AgentPolicy(agent, "ddqn"), TEST_SEEDS, keep_log=False)
    heur_res = run_many(env, BotPolicy(), TEST_SEEDS, keep_log=False)
    assert np.mean([r.total_reward for r in ddqn_res]) > np.mean([r.total_reward for r in heur_res])
    assert np.mean([r.fia_ok for r in ddqn_res]) >= 0.95
    assert np.mean([r.dnf for r in ddqn_res]) <= 0.05
