"""Vectorized Double-DQN agent for RaceStrategy-v1.

Keeps the v0 recipe: online + target networks, Double-DQN targets
(argmax with the online net, evaluation with the target net), Polyak soft
target updates, Huber (SmoothL1) loss and gradient clipping. Additions for the
stochastic 8-action MDP:

* reward scaling (returns span roughly [-1500, +20]);
* batched epsilon-greedy over parallel environments with domain-aware
  exploration (pace actions vs. pit actions sampled separately);
* step-based epsilon schedule (episodes are collected in parallel).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
import torch.nn as nn
import torch.optim as optim

from src.agents.dqn_agent import ReplayBuffer


@dataclass(frozen=True)
class DQNV1Config:
    """Immutable hyperparameters of the RaceStrategy-v1 Double-DQN agent."""

    state_dim: int = 13
    action_dim: int = 8
    hidden_dim: int = 256
    gamma: float = 0.995
    lr: float = 5e-4
    batch_size: int = 256
    buffer_capacity: int = 300_000
    target_update_tau: float = 0.005
    epsilon_start: float = 1.0
    epsilon_end: float = 0.03
    epsilon_decay_steps: int = 250_000
    max_grad_norm: float = 10.0
    warmup_steps: int = 5_000
    updates_per_vec_step: int = 4
    reward_scale: float = 0.05
    pit_explore_prob: float = 0.06
    first_pit_action: int = 3


class QNetworkV1(nn.Module):
    """MLP Q-network: Linear(13,H) -> ReLU -> Linear(H,H) -> ReLU -> Linear(H,8)."""

    def __init__(self, cfg: DQNV1Config) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.state_dim, cfg.hidden_dim),
            nn.ReLU(),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.ReLU(),
            nn.Linear(cfg.hidden_dim, cfg.action_dim),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)


class DQNAgentV1:
    """Double-DQN with Polyak target updates and vectorized acting."""

    def __init__(
        self,
        config: DQNV1Config | None = None,
        seed: int = 42,
        device: str | torch.device | None = None,
    ) -> None:
        self.config = config or DQNV1Config()
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        torch.manual_seed(self.seed)
        self.device = torch.device(device) if device is not None else torch.device("cpu")

        self.online_net = QNetworkV1(self.config).to(self.device)
        self.target_net = QNetworkV1(self.config).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()
        self.optimizer = optim.Adam(self.online_net.parameters(), lr=self.config.lr)
        self.criterion = nn.SmoothL1Loss()
        self.memory = ReplayBuffer(self.config.buffer_capacity, self.config.state_dim, self.device)

        self.epsilon = self.config.epsilon_start
        self.total_steps = 0
        self.total_updates = 0
        self.last_loss = 0.0

    # ------------------------------------------------------------------ #
    def epsilon_at(self, env_steps: int) -> float:
        cfg = self.config
        frac = min(1.0, env_steps / max(1, cfg.epsilon_decay_steps))
        return float(cfg.epsilon_start + frac * (cfg.epsilon_end - cfg.epsilon_start))

    def act_batch(
        self, obs: npt.NDArray[np.float32], epsilon: float = 0.0
    ) -> npt.NDArray[np.int64]:
        """Epsilon-greedy actions for a batch (epsilon=0 -> greedy)."""
        cfg = self.config
        with torch.no_grad():
            q = self.online_net(torch.as_tensor(obs, dtype=torch.float32, device=self.device))
            actions = q.argmax(dim=1).cpu().numpy().astype(np.int64)
        if epsilon > 0.0:
            n = len(actions)
            explore = self.rng.random(n) < epsilon
            if explore.any():
                is_pit = self.rng.random(n) < cfg.pit_explore_prob
                pace = self.rng.integers(0, cfg.first_pit_action, size=n)
                pit = self.rng.integers(cfg.first_pit_action, cfg.action_dim, size=n)
                random_actions = np.where(is_pit, pit, pace)
                actions = np.where(explore, random_actions, actions)
        return actions

    def select_action(self, obs: npt.NDArray[np.float32], eval_mode: bool = True) -> int:
        eps = 0.0 if eval_mode else self.epsilon
        return int(self.act_batch(obs[None, :], epsilon=eps)[0])

    def q_values(self, obs: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
        with torch.no_grad():
            state = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            return self.online_net(state).squeeze(0).cpu().numpy()

    # ------------------------------------------------------------------ #
    def store_batch(
        self,
        obs: npt.NDArray[np.float32],
        actions: npt.NDArray[np.int64],
        rewards: npt.NDArray[np.float32],
        next_obs: npt.NDArray[np.float32],
        dones: npt.NDArray[np.bool_],
    ) -> None:
        for i in range(len(actions)):
            self.memory.push(
                obs[i],
                int(actions[i]),
                float(rewards[i]) * self.config.reward_scale,
                next_obs[i],
                bool(dones[i]),
            )
        self.total_steps += len(actions)

    def learn(self) -> float | None:
        """Run ``updates_per_vec_step`` Double-DQN gradient steps (if warmed up)."""
        cfg = self.config
        if len(self.memory) < max(cfg.batch_size, cfg.warmup_steps):
            return None
        loss = 0.0
        for _ in range(cfg.updates_per_vec_step):
            loss = self._optimize()
            self._soft_update()
        self.last_loss = loss
        return loss

    def _optimize(self) -> float:
        cfg = self.config
        s, a, r, s2, d = self.memory.sample(cfg.batch_size, rng=self.rng)
        q = self.online_net(s).gather(1, a)
        with torch.no_grad():
            best = self.online_net(s2).argmax(dim=1, keepdim=True)
            next_q = self.target_net(s2).gather(1, best)
            target = r + (1.0 - d) * cfg.gamma * next_q
        loss = self.criterion(q, target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_net.parameters(), cfg.max_grad_norm)
        self.optimizer.step()
        self.total_updates += 1
        return float(loss.item())

    def _soft_update(self) -> None:
        tau = self.config.target_update_tau
        with torch.no_grad():
            for tp, op in zip(self.target_net.parameters(), self.online_net.parameters()):
                tp.data.mul_(1.0 - tau).add_(op.data, alpha=tau)

    # ------------------------------------------------------------------ #
    def save(self, path: str | Path, metadata: dict[str, Any] | None = None) -> None:
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "online_state_dict": self.online_net.state_dict(),
                "target_state_dict": self.target_net.state_dict(),
                "config": self.config,
                "metadata": metadata or {},
            },
            save_path,
        )

    def load(self, path: str | Path) -> dict[str, Any]:
        ckpt = torch.load(Path(path), map_location=self.device, weights_only=False)
        saved: DQNV1Config | None = ckpt.get("config")
        if saved is not None and saved != self.config:
            self.config = saved
            self.online_net = QNetworkV1(saved).to(self.device)
            self.target_net = QNetworkV1(saved).to(self.device)
        self.online_net.load_state_dict(ckpt["online_state_dict"])
        self.target_net.load_state_dict(ckpt["target_state_dict"])
        self.online_net.eval()
        self.target_net.eval()
        return ckpt.get("metadata", {})
