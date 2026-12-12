"""Vectorized PPO-Clip + GAE agent for RaceStrategy-v1.

Same algorithmic recipe as the v0 agent (separate Actor / Critic MLPs,
orthogonal init, Tanh, Huber critic loss, entropy + LR annealing, split
gradient clipping) but:

* dimensions are 13 -> 8 (observations are already normalized to [0, 1]);
* rollouts are collected from ``N`` parallel environments into a ``(T, N)``
  buffer with per-environment GAE (episodes terminate with true terminals, so no
  time-limit bootstrapping is needed: ``lap_progress`` is part of the state);
* the actor's logits for the five pit actions start with a negative bias so the
  initial policy does not pit every other lap.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
import torch.nn as nn
from torch.distributions import Categorical
import torch.optim as optim


@dataclass(frozen=True)
class PPOV1Config:
    """Immutable hyperparameters of the RaceStrategy-v1 PPO agent."""

    state_dim: int = 13
    action_dim: int = 8
    hidden_dim: int = 256
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    lr: float = 3e-4
    lr_end: float = 2e-5
    n_envs: int = 32
    rollout_len: int = 64
    ppo_epochs: int = 8
    minibatch_size: int = 512
    value_coef: float = 0.5
    entropy_coef: float = 0.03
    entropy_coef_end: float = 0.003
    max_grad_norm: float = 0.5
    value_scale: float = 25.0
    pit_logit_bias: float = 0.0
    first_pit_action: int = 3


def _orthogonal_init(layer: nn.Linear, std: float = math.sqrt(2.0), bias: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain=std)
    nn.init.constant_(layer.bias, bias)
    return layer


class ActorCriticV1(nn.Module):
    """Decoupled Actor-Critic MLPs (Tanh, orthogonal init)."""

    def __init__(self, cfg: PPOV1Config) -> None:
        super().__init__()
        self.value_scale = float(cfg.value_scale)
        head = _orthogonal_init(nn.Linear(cfg.hidden_dim, cfg.action_dim), std=0.01)
        with torch.no_grad():
            head.bias[cfg.first_pit_action :] = float(cfg.pit_logit_bias)
        self.actor = nn.Sequential(
            _orthogonal_init(nn.Linear(cfg.state_dim, cfg.hidden_dim)),
            nn.Tanh(),
            _orthogonal_init(nn.Linear(cfg.hidden_dim, cfg.hidden_dim)),
            nn.Tanh(),
            head,
        )
        self.critic = nn.Sequential(
            _orthogonal_init(nn.Linear(cfg.state_dim, cfg.hidden_dim)),
            nn.Tanh(),
            _orthogonal_init(nn.Linear(cfg.hidden_dim, cfg.hidden_dim)),
            nn.Tanh(),
            _orthogonal_init(nn.Linear(cfg.hidden_dim, 1), std=1.0),
        )

    def forward(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.actor(state)
        value = self.critic(state).squeeze(-1) * self.value_scale
        return logits, value

    def evaluate(
        self, state: torch.Tensor, action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value = self.forward(state)
        dist = Categorical(logits=logits)
        return dist.log_prob(action), dist.entropy(), value


class PPOAgentV1:
    """Vectorized PPO-Clip + GAE agent."""

    def __init__(
        self,
        config: PPOV1Config | None = None,
        seed: int = 42,
        device: str | torch.device | None = None,
    ) -> None:
        self.config = config or PPOV1Config()
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        torch.manual_seed(self.seed)
        self.device = torch.device(device) if device is not None else torch.device("cpu")
        self.network = ActorCriticV1(self.config).to(self.device)
        self.optimizer = optim.Adam(self.network.parameters(), lr=self.config.lr, eps=1e-5)
        self.value_criterion = nn.SmoothL1Loss()
        self.current_lr = self.config.lr
        self.current_entropy_coef = self.config.entropy_coef
        self.total_updates = 0

        T, N, D = self.config.rollout_len, self.config.n_envs, self.config.state_dim
        self._obs = np.zeros((T, N, D), dtype=np.float32)
        self._actions = np.zeros((T, N), dtype=np.int64)
        self._logp = np.zeros((T, N), dtype=np.float32)
        self._rewards = np.zeros((T, N), dtype=np.float32)
        self._dones = np.zeros((T, N), dtype=np.float32)
        self._values = np.zeros((T, N), dtype=np.float32)
        self._ptr = 0

    # ------------------------------------------------------------------ #
    # Acting
    # ------------------------------------------------------------------ #
    def act_batch(
        self, obs: npt.NDArray[np.float32], deterministic: bool = False
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float32], npt.NDArray[np.float32]]:
        """Return (actions, log_probs, values) for a batch of observations."""
        with torch.no_grad():
            state = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
            logits, value = self.network(state)
            if deterministic:
                action = torch.argmax(logits, dim=-1)
                logp = Categorical(logits=logits).log_prob(action)
            else:
                dist = Categorical(logits=logits)
                action = dist.sample()
                logp = dist.log_prob(action)
        return (
            action.cpu().numpy().astype(np.int64),
            logp.cpu().numpy().astype(np.float32),
            value.cpu().numpy().astype(np.float32),
        )

    def select_action(self, obs: npt.NDArray[np.float32], eval_mode: bool = True) -> int:
        """Single-observation action (greedy by default) for evaluation."""
        action, _, _ = self.act_batch(obs[None, :], deterministic=eval_mode)
        return int(action[0])

    def action_probs(self, obs: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
        with torch.no_grad():
            state = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            logits, _ = self.network(state)
            return torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

    def state_value(self, obs: npt.NDArray[np.float32]) -> float:
        with torch.no_grad():
            state = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            return float(self.network(state)[1].item())

    # ------------------------------------------------------------------ #
    # Rollout storage
    # ------------------------------------------------------------------ #
    @property
    def rollout_full(self) -> bool:
        return self._ptr >= self.config.rollout_len

    def store(
        self,
        obs: npt.NDArray[np.float32],
        actions: npt.NDArray[np.int64],
        logp: npt.NDArray[np.float32],
        rewards: npt.NDArray[np.float32],
        dones: npt.NDArray[np.bool_],
        values: npt.NDArray[np.float32],
    ) -> None:
        if self.rollout_full:
            raise RuntimeError("Rollout buffer is full; call update().")
        i = self._ptr
        self._obs[i] = obs
        self._actions[i] = actions
        self._logp[i] = logp
        self._rewards[i] = rewards
        self._dones[i] = dones.astype(np.float32)
        self._values[i] = values
        self._ptr += 1

    def _compute_gae(self, last_values: npt.NDArray[np.float32]) -> tuple[np.ndarray, np.ndarray]:
        T = self._ptr
        adv = np.zeros((T, self.config.n_envs), dtype=np.float32)
        last_gae = np.zeros(self.config.n_envs, dtype=np.float32)
        gamma, lam = self.config.gamma, self.config.gae_lambda
        for t in range(T - 1, -1, -1):
            next_values = last_values if t == T - 1 else self._values[t + 1]
            non_terminal = 1.0 - self._dones[t]
            delta = self._rewards[t] + gamma * next_values * non_terminal - self._values[t]
            last_gae = delta + gamma * lam * non_terminal * last_gae
            adv[t] = last_gae
        returns = adv + self._values[:T]
        return adv, returns

    # ------------------------------------------------------------------ #
    # Learning
    # ------------------------------------------------------------------ #
    def update_schedules(self, progress: float) -> tuple[float, float]:
        frac = float(np.clip(progress, 0.0, 1.0))
        cfg = self.config
        self.current_lr = cfg.lr + frac * (cfg.lr_end - cfg.lr)
        self.current_entropy_coef = cfg.entropy_coef + frac * (
            cfg.entropy_coef_end - cfg.entropy_coef
        )
        for group in self.optimizer.param_groups:
            group["lr"] = self.current_lr
        return self.current_lr, self.current_entropy_coef

    def update(self, last_obs: npt.NDArray[np.float32]) -> dict[str, float]:
        """GAE + multi-epoch PPO-Clip optimization over the collected rollout."""
        cfg = self.config
        with torch.no_grad():
            last_values = (
                self.network(torch.as_tensor(last_obs, dtype=torch.float32, device=self.device))[1]
                .cpu()
                .numpy()
            )
        adv, returns = self._compute_gae(last_values)
        T = self._ptr
        n = T * cfg.n_envs

        dev = self.device
        b_obs = torch.as_tensor(self._obs[:T].reshape(n, -1), device=dev)
        b_act = torch.as_tensor(self._actions[:T].reshape(n), device=dev)
        b_logp = torch.as_tensor(self._logp[:T].reshape(n), device=dev)
        b_adv = torch.as_tensor(adv.reshape(n), device=dev)
        b_ret = torch.as_tensor(returns.reshape(n), device=dev)

        eps = cfg.clip_epsilon
        stats: dict[str, list[float]] = {
            k: [] for k in ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction")
        }
        for _ in range(cfg.ppo_epochs):
            perm = torch.as_tensor(self.rng.permutation(n), device=dev)
            for start in range(0, n, cfg.minibatch_size):
                idx = perm[start : start + cfg.minibatch_size]
                mb_adv = b_adv[idx]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                new_logp, entropy, new_value = self.network.evaluate(b_obs[idx], b_act[idx])
                log_ratio = new_logp - b_logp[idx]
                ratio = torch.exp(log_ratio)
                pg = torch.max(
                    -mb_adv * ratio, -mb_adv * torch.clamp(ratio, 1.0 - eps, 1.0 + eps)
                ).mean()
                v_loss = self.value_criterion(
                    new_value / cfg.value_scale, b_ret[idx] / cfg.value_scale
                )
                ent = entropy.mean()
                loss = pg + cfg.value_coef * v_loss - self.current_entropy_coef * ent

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.network.actor.parameters(), cfg.max_grad_norm)
                nn.utils.clip_grad_norm_(self.network.critic.parameters(), cfg.max_grad_norm)
                self.optimizer.step()

                with torch.no_grad():
                    stats["approx_kl"].append(float(((ratio - 1.0) - log_ratio).mean()))
                    stats["clip_fraction"].append(float((torch.abs(ratio - 1.0) > eps).float().mean()))
                stats["policy_loss"].append(float(pg.detach()))
                stats["value_loss"].append(float(v_loss.detach()))
                stats["entropy"].append(float(ent.detach()))

        self._ptr = 0
        self.total_updates += 1
        return {k: float(np.mean(v)) for k, v in stats.items()}

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def save(self, path: str | Path, metadata: dict[str, Any] | None = None) -> None:
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "network_state_dict": self.network.state_dict(),
                "config": self.config,
                "metadata": metadata or {},
            },
            save_path,
        )

    def load(self, path: str | Path) -> dict[str, Any]:
        ckpt = torch.load(Path(path), map_location=self.device, weights_only=False)
        saved: PPOV1Config | None = ckpt.get("config")
        if saved is not None and saved != self.config:
            self.config = saved
            self.network = ActorCriticV1(saved).to(self.device)
        self.network.load_state_dict(ckpt["network_state_dict"])
        self.network.eval()
        return ckpt.get("metadata", {})
