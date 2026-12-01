"""Proximal Policy Optimization (PPO-Clip + GAE) Agent for RaceStrategy-v0.

Implements a clean, defensive, SOLID Actor-Critic PPO agent featuring:
- Separate Actor and Critic MLPs with Tanh activations, orthogonal initialization,
  and in-graph state feature normalization matching QNetwork.
- Pre-allocated NumPy on-policy RolloutBuffer with Generalized Advantage Estimation (GAE).
- Clipped surrogate objective (PPO-Clip), SmoothL1 (Huber) scaled Critic loss,
  entropy bonus scheduling, linear learning rate decay, and separate gradient clipping.
"""

from __future__ import annotations

from collections.abc import Iterator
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
class PPOConfig:
    """Immutable hyperparameter configuration for the PPO-Clip + GAE agent."""

    state_dim: int = 7
    action_dim: int = 6
    hidden_dim: int = 128
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    lr: float = 3e-4
    lr_end: float = 1e-5
    rollout_steps: int = 2000
    ppo_epochs: int = 10
    minibatch_size: int = 200
    value_coef: float = 0.5
    entropy_coef: float = 0.015
    entropy_coef_end: float = 0.001
    max_grad_norm: float = 0.5
    value_scale: float = 10.0
    pit_logit_bias: float = -1.8


def _orthogonal_init(
    layer: nn.Linear,
    std: float = math.sqrt(2.0),
    bias_const: float = 0.0,
) -> nn.Linear:
    """Initialize a Linear layer with orthogonal weights and constant bias."""
    nn.init.orthogonal_(layer.weight, gain=std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class ActorCriticNetwork(nn.Module):
    """Decoupled Actor-Critic MLP with shared state normalization buffers.

    Separate hidden pathways prevent gradient interference between the stochastic
    policy head and the value estimator under large terminal rewards/penalties.

    Architectures:
        Actor:  Linear(7, 128) -> Tanh -> Linear(128, 128) -> Tanh -> Linear(128, 6)
        Critic: Linear(7, 128) -> Tanh -> Linear(128, 128) -> Tanh -> Linear(128, 1)
    """

    state_offset: torch.Tensor
    state_scale: torch.Tensor

    def __init__(
        self,
        state_dim: int = 7,
        action_dim: int = 6,
        hidden_dim: int = 128,
        value_scale: float = 10.0,
        pit_logit_bias: float = 0.0,
    ) -> None:
        """Initialize decoupled Actor and Critic networks and normalization buffers."""
        super().__init__()
        if value_scale <= 0.0:
            raise ValueError(f"value_scale must be positive, got {value_scale}.")

        self.value_scale = float(value_scale)

        self.register_buffer(
            "state_offset",
            torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=torch.float32),
        )
        self.register_buffer(
            "state_scale",
            torch.tensor([1.0, 1.0, 2.0, 1.0, 5.0, 30.0, 2.0], dtype=torch.float32),
        )

        actor_head = _orthogonal_init(nn.Linear(hidden_dim, action_dim), std=0.01)
        if pit_logit_bias != 0.0 and action_dim >= 6:
            with torch.no_grad():
                actor_head.bias[3:6] = float(pit_logit_bias)

        self.actor = nn.Sequential(
            _orthogonal_init(nn.Linear(state_dim, hidden_dim)),
            nn.Tanh(),
            _orthogonal_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
            actor_head,
        )

        self.critic = nn.Sequential(
            _orthogonal_init(nn.Linear(state_dim, hidden_dim)),
            nn.Tanh(),
            _orthogonal_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
            _orthogonal_init(nn.Linear(hidden_dim, 1), std=1.0),
        )

    def _normalize(self, state: torch.Tensor) -> torch.Tensor:
        """Normalize raw 7D state vector using fixed domain buffers."""
        return (state - self.state_offset) / self.state_scale

    def forward(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute policy logits and unscaled-to-real state values V(s)."""
        normalized = self._normalize(state)
        logits = self.actor(normalized)
        value = self.critic(normalized).squeeze(-1) * self.value_scale
        return logits, value

    def get_value(self, state: torch.Tensor) -> torch.Tensor:
        """Compute estimated state value V(s) in real return units."""
        normalized = self._normalize(state)
        return self.critic(normalized).squeeze(-1) * self.value_scale

    def get_action_and_value(
        self,
        state: torch.Tensor,
        action: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate or sample actions, log-probabilities, entropy, V(s), and probs.

        Args:
            state: Tensor of shape (batch, state_dim) or (state_dim,).
            action: Optional action tensor of shape (batch,) to evaluate.
            deterministic: When True and action is None, selects argmax_a pi(a|s).

        Returns:
            Tuple of (action, log_prob, entropy, value, action_probs).
        """
        single_input = state.ndim == 1
        if single_input:
            state = state.unsqueeze(0)

        logits, value = self.forward(state)
        dist = Categorical(logits=logits)
        action_probs = dist.probs

        if action is None:
            if deterministic:
                action = torch.argmax(logits, dim=-1)
            else:
                action = dist.sample()

        log_prob = dist.log_prob(action)
        entropy = dist.entropy()

        if single_input:
            return (
                action.squeeze(0),
                log_prob.squeeze(0),
                entropy.squeeze(0),
                value.squeeze(0),
                action_probs.squeeze(0),
            )
        return action, log_prob, entropy, value, action_probs


class RolloutBuffer:
    """Pre-allocated NumPy on-policy rollout buffer with GAE(lambda) computation."""

    def __init__(
        self,
        capacity: int,
        state_dim: int,
        device: torch.device,
    ) -> None:
        """Allocate contiguous NumPy buffers for a fixed rollout horizon."""
        if capacity <= 0:
            raise ValueError(f"RolloutBuffer capacity must be positive, got {capacity}.")

        self.capacity = int(capacity)
        self.state_dim = int(state_dim)
        self.device = device

        self.states = np.zeros((self.capacity, self.state_dim), dtype=np.float32)
        self.actions = np.zeros((self.capacity,), dtype=np.int64)
        self.log_probs = np.zeros((self.capacity,), dtype=np.float32)
        self.rewards = np.zeros((self.capacity,), dtype=np.float32)
        self.dones = np.zeros((self.capacity,), dtype=np.float32)
        self.values = np.zeros((self.capacity,), dtype=np.float32)

        self.advantages = np.zeros((self.capacity,), dtype=np.float32)
        self.returns = np.zeros((self.capacity,), dtype=np.float32)

        self._ptr: int = 0
        self._gae_ready: bool = False

    def __len__(self) -> int:
        """Return current number of stored transitions."""
        return self._ptr

    @property
    def is_full(self) -> bool:
        """Return True when the rollout buffer has reached capacity."""
        return self._ptr >= self.capacity

    def reset(self) -> None:
        """Reset pointer and readiness flag without reallocating arrays."""
        self._ptr = 0
        self._gae_ready = False

    def add(
        self,
        state: npt.NDArray[np.float32],
        action: int,
        log_prob: float,
        reward: float,
        done: bool,
        value: float,
    ) -> None:
        """Append one on-policy step (s_t, a_t, log pi(a_t|s_t), r_t, d_t, V(s_t))."""
        if self._ptr >= self.capacity:
            raise RuntimeError(
                f"RolloutBuffer is full (capacity={self.capacity}); call reset() after update."
            )

        self.states[self._ptr] = state
        self.actions[self._ptr] = int(action)
        self.log_probs[self._ptr] = float(log_prob)
        self.rewards[self._ptr] = float(reward)
        self.dones[self._ptr] = 1.0 if done else 0.0
        self.values[self._ptr] = float(value)

        self._ptr += 1
        self._gae_ready = False

    def compute_returns_and_advantages(
        self,
        last_value: float,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
    ) -> None:
        """Compute Generalized Advantage Estimation (GAE) and bootstrapped returns.

        Implements:
            delta_t = r_t + gamma * V(s_{t+1}) * (1 - d_t) - V(s_t)
            A_hat_t = delta_t + gamma * lambda * (1 - d_t) * A_hat_{t+1}
            R_hat_t = A_hat_t + V(s_t)
        """
        n = self._ptr
        if n == 0:
            raise ValueError("Cannot compute GAE on an empty RolloutBuffer.")

        next_values = np.empty(n, dtype=np.float32)
        if n > 1:
            next_values[:-1] = self.values[1:n]
        next_values[-1] = float(last_value)

        non_terminal = 1.0 - self.dones[:n]
        deltas = self.rewards[:n] + gamma * next_values * non_terminal - self.values[:n]

        gae = 0.0
        discount = float(gamma * gae_lambda)
        for t in range(n - 1, -1, -1):
            gae = float(deltas[t]) + discount * float(non_terminal[t]) * gae
            self.advantages[t] = gae

        self.returns[:n] = self.advantages[:n] + self.values[:n]
        self._gae_ready = True

    def get_minibatches(
        self,
        minibatch_size: int,
        rng: np.random.Generator | None = None,
    ) -> Iterator[
        tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ]
    ]:
        """Yield shuffled PyTorch minibatches with normalized advantages."""
        if not self._gae_ready:
            raise RuntimeError(
                "compute_returns_and_advantages() must be called before get_minibatches()."
            )
        if minibatch_size <= 0:
            raise ValueError(f"minibatch_size must be positive, got {minibatch_size}.")

        n = self._ptr
        adv = self.advantages[:n]
        adv_norm = (adv - float(np.mean(adv))) / (float(np.std(adv)) + 1e-8)

        indices = np.arange(n)
        if rng is not None:
            rng.shuffle(indices)
        else:
            np.random.shuffle(indices)

        states_t = torch.as_tensor(self.states[:n], dtype=torch.float32, device=self.device)
        actions_t = torch.as_tensor(self.actions[:n], dtype=torch.long, device=self.device)
        log_probs_t = torch.as_tensor(self.log_probs[:n], dtype=torch.float32, device=self.device)
        advantages_t = torch.as_tensor(adv_norm, dtype=torch.float32, device=self.device)
        returns_t = torch.as_tensor(self.returns[:n], dtype=torch.float32, device=self.device)
        values_t = torch.as_tensor(self.values[:n], dtype=torch.float32, device=self.device)

        for start in range(0, n, minibatch_size):
            mb_idx = indices[start : start + minibatch_size]
            mb_idx_t = torch.as_tensor(mb_idx, dtype=torch.long, device=self.device)
            yield (
                states_t[mb_idx_t],
                actions_t[mb_idx_t],
                log_probs_t[mb_idx_t],
                advantages_t[mb_idx_t],
                returns_t[mb_idx_t],
                values_t[mb_idx_t],
            )


class PPOAgent:
    """Proximal Policy Optimization (PPO-Clip + GAE) Agent."""

    def __init__(
        self,
        config: PPOConfig | None = None,
        seed: int = 42,
        device: str | torch.device | None = None,
    ) -> None:
        """Initialize Actor-Critic network, Adam optimizer, and RolloutBuffer."""
        self.config = config if config is not None else PPOConfig()
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.network = ActorCriticNetwork(
            state_dim=self.config.state_dim,
            action_dim=self.config.action_dim,
            hidden_dim=self.config.hidden_dim,
            value_scale=self.config.value_scale,
            pit_logit_bias=self.config.pit_logit_bias,
        ).to(self.device)

        self.optimizer = optim.Adam(
            self.network.parameters(),
            lr=self.config.lr,
            eps=1e-5,
        )
        self.value_criterion = nn.SmoothL1Loss()

        self.buffer = RolloutBuffer(
            capacity=self.config.rollout_steps,
            state_dim=self.config.state_dim,
            device=self.device,
        )

        self.current_lr: float = self.config.lr
        self.current_entropy_coef: float = self.config.entropy_coef
        self.total_steps: int = 0
        self.total_updates: int = 0

    def update_schedules(self, progress: float) -> tuple[float, float]:
        """Linearly anneal learning rate and entropy bonus coefficient.

        Args:
            progress: Training fraction in [0.0, 1.0].

        Returns:
            Tuple of (current_lr, current_entropy_coef).
        """
        frac = float(np.clip(progress, 0.0, 1.0))
        self.current_lr = float(
            self.config.lr + frac * (self.config.lr_end - self.config.lr)
        )
        self.current_entropy_coef = float(
            self.config.entropy_coef
            + frac * (self.config.entropy_coef_end - self.config.entropy_coef)
        )
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = self.current_lr
        return self.current_lr, self.current_entropy_coef

    def select_action(
        self,
        state: npt.NDArray[np.float32],
        eval_mode: bool = False,
    ) -> int:
        """Select action via stochastic policy (training) or argmax (eval_mode=True)."""
        state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            action, _, _, _, _ = self.network.get_action_and_value(
                state_t,
                deterministic=eval_mode,
            )
            return int(action.item())

    def act(
        self,
        state: npt.NDArray[np.float32],
        deterministic: bool = False,
    ) -> tuple[int, float, float, npt.NDArray[np.float32]]:
        """Sample/select an action and return (action, log_prob, value, action_probs)."""
        state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            action_t, log_prob_t, _, value_t, probs_t = self.network.get_action_and_value(
                state_t,
                deterministic=deterministic,
            )
            return (
                int(action_t.item()),
                float(log_prob_t.item()),
                float(value_t.item()),
                probs_t.detach().cpu().numpy().astype(np.float32),
            )

    def get_value(self, state: npt.NDArray[np.float32]) -> float:
        """Compute scalar critic value V(s) for a single state observation."""
        state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            return float(self.network.get_value(state_t).item())

    def store_transition(
        self,
        state: npt.NDArray[np.float32],
        action: int,
        log_prob: float,
        reward: float,
        done: bool,
        value: float,
    ) -> None:
        """Store one step in the on-policy RolloutBuffer."""
        self.buffer.add(
            state=state,
            action=action,
            log_prob=log_prob,
            reward=reward,
            done=done,
            value=value,
        )
        self.total_steps += 1

    def update(self, last_value: float = 0.0) -> dict[str, float]:
        """Run GAE(lambda) and execute multi-epoch PPO-Clip optimization."""
        self.buffer.compute_returns_and_advantages(
            last_value=last_value,
            gamma=self.config.gamma,
            gae_lambda=self.config.gae_lambda,
        )

        policy_losses: list[float] = []
        value_losses: list[float] = []
        entropies: list[float] = []
        approx_kls: list[float] = []
        clip_fractions: list[float] = []

        eps = self.config.clip_epsilon
        v_scale = self.config.value_scale

        for _ in range(self.config.ppo_epochs):
            for (
                mb_states,
                mb_actions,
                mb_old_log_probs,
                mb_advantages,
                mb_returns,
                _,
            ) in self.buffer.get_minibatches(self.config.minibatch_size, rng=self.rng):
                _, new_log_probs, entropy, new_values, _ = (
                    self.network.get_action_and_value(mb_states, action=mb_actions)
                )

                log_ratio = new_log_probs - mb_old_log_probs
                ratio = torch.exp(log_ratio)

                # PPO-Clip surrogate loss
                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1.0 - eps, 1.0 + eps)
                policy_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Scaled Huber (SmoothL1) Critic loss to handle [-600, +20] returns cleanly
                value_loss = self.value_criterion(
                    new_values / v_scale,
                    mb_returns / v_scale,
                )

                entropy_mean = entropy.mean()
                total_loss = (
                    policy_loss
                    + self.config.value_coef * value_loss
                    - self.current_entropy_coef * entropy_mean
                )

                self.optimizer.zero_grad()
                total_loss.backward()
                nn.utils.clip_grad_norm_(
                    self.network.actor.parameters(),
                    max_norm=self.config.max_grad_norm,
                )
                nn.utils.clip_grad_norm_(
                    self.network.critic.parameters(),
                    max_norm=self.config.max_grad_norm,
                )
                self.optimizer.step()

                with torch.no_grad():
                    approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
                    clipped = (torch.abs(ratio - 1.0) > eps).float().mean().item()

                policy_losses.append(float(policy_loss.item()))
                value_losses.append(float(value_loss.item()))
                entropies.append(float(entropy_mean.item()))
                approx_kls.append(approx_kl)
                clip_fractions.append(float(clipped))

        self.buffer.reset()
        self.total_updates += 1

        return {
            "policy_loss": float(np.mean(policy_losses)),
            "value_loss": float(np.mean(value_losses)),
            "entropy": float(np.mean(entropies)),
            "approx_kl": float(np.mean(approx_kls)),
            "clip_fraction": float(np.mean(clip_fractions)),
        }

    def save(self, path: str | Path, metadata: dict[str, Any] | None = None) -> None:
        """Save Actor-Critic state dict, configuration, and metadata to disk."""
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "network_state_dict": self.network.state_dict(),
            "config": self.config,
            "metadata": metadata or {},
        }
        torch.save(payload, save_path)

    def load(self, path: str | Path) -> dict[str, Any]:
        """Load Actor-Critic weights and optional architecture config from checkpoint."""
        load_path = Path(path)
        checkpoint = torch.load(load_path, map_location=self.device, weights_only=False)
        saved_cfg: PPOConfig | None = checkpoint.get("config")
        if saved_cfg is not None and (
            saved_cfg.hidden_dim != self.config.hidden_dim
            or saved_cfg.value_scale != self.config.value_scale
        ):
            self.config = saved_cfg
            self.network = ActorCriticNetwork(
                state_dim=self.config.state_dim,
                action_dim=self.config.action_dim,
                hidden_dim=self.config.hidden_dim,
                value_scale=self.config.value_scale,
                pit_logit_bias=self.config.pit_logit_bias,
            ).to(self.device)
        self.network.load_state_dict(checkpoint["network_state_dict"])
        self.network.eval()
        return checkpoint.get("metadata", {})
