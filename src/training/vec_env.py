"""Vectorized lock-step environment runner for RaceStrategy-v1 training.

A light, dependency-free ``SyncVectorEnv`` replacement with explicit
auto-reset semantics suited to on-policy / off-policy batched collection:

* ``step`` returns the *terminal* next-observation (for replay / bootstrapping)
  and keeps the freshly reset observation internally for the following step;
* every training episode gets a globally unique, strictly increasing seed
  (``seed_start + k``), so train / validation / test seed ranges never overlap
  as long as ``seed_start`` is chosen outside the evaluation ranges.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from src.envs.race_strategy_env_v1 import RaceStrategyV1Env
from src.envs.race_v1_config import RaceConfigV1

# Seed ranges (documented so that nothing leaks between phases)
TRAIN_SEED_START = 1_000_000
VALIDATION_SEEDS: tuple[int, ...] = tuple(range(10_000, 10_064))  # checkpoint selection
TEST_SEEDS: tuple[int, ...] = tuple(range(20_000, 20_050))  # final benchmark (50 unseen)


@dataclass
class EpisodeRecord:
    """Summary of one finished training episode."""

    seed: int
    total_reward: float
    race_time: float
    laps: int
    dnf: bool
    fia_ok: bool
    pit_stops: int


class VecRaceEnv:
    """N RaceStrategy-v1 environments stepped in lock-step with auto-reset."""

    def __init__(
        self,
        n_envs: int,
        seed_start: int = TRAIN_SEED_START,
        config: RaceConfigV1 | None = None,
    ) -> None:
        if n_envs <= 0:
            raise ValueError("n_envs must be positive.")
        self.n_envs = n_envs
        self.config = config or RaceConfigV1()
        self.envs = [RaceStrategyV1Env(self.config) for _ in range(n_envs)]
        self._next_seed = int(seed_start)
        self._returns = np.zeros(n_envs, dtype=np.float64)
        self._env_seed = [0] * n_envs
        self.obs = np.zeros((n_envs, self.config.obs_dim), dtype=np.float32)
        self.episodes_started = 0

    def _reset_one(self, i: int) -> npt.NDArray[np.float32]:
        self._env_seed[i] = self._next_seed
        obs, _ = self.envs[i].reset(seed=self._next_seed)
        self._next_seed += 1
        self.episodes_started += 1
        self._returns[i] = 0.0
        return obs

    def reset(self) -> npt.NDArray[np.float32]:
        for i in range(self.n_envs):
            self.obs[i] = self._reset_one(i)
        return self.obs.copy()

    def step(
        self, actions: npt.NDArray[np.int64]
    ) -> tuple[
        npt.NDArray[np.float32],  # observation to act on next (post auto-reset)
        npt.NDArray[np.float32],  # true next observation (terminal obs when done)
        npt.NDArray[np.float32],  # rewards
        npt.NDArray[np.bool_],  # dones
        list[EpisodeRecord],
    ]:
        n = self.n_envs
        next_obs = np.zeros_like(self.obs)
        rewards = np.zeros(n, dtype=np.float32)
        dones = np.zeros(n, dtype=np.bool_)
        finished: list[EpisodeRecord] = []
        for i in range(n):
            env = self.envs[i]
            obs, reward, terminated, truncated, info = env.step(int(actions[i]))
            self._returns[i] += reward
            next_obs[i] = obs
            rewards[i] = reward
            done = bool(terminated or truncated)
            dones[i] = done
            if done:
                finished.append(
                    EpisodeRecord(
                        seed=self._env_seed[i],
                        total_reward=float(self._returns[i]),
                        race_time=float(info["cumulative_time"]),
                        laps=int(info["current_lap"]),
                        dnf=bool(info["is_dnf"]),
                        fia_ok=bool(info["valid_strategy"]) and not bool(info["is_dnf"]),
                        pit_stops=int(info["pit_stops_count"]),
                    )
                )
                self.obs[i] = self._reset_one(i)
            else:
                self.obs[i] = obs
        return self.obs.copy(), next_obs, rewards, dones, finished
