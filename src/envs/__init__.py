"""Custom Gymnasium Environments package."""

from __future__ import annotations

import gymnasium as gym
from gymnasium.envs.registration import register

from src.envs.race_strategy_env import (
    PaceMode,
    RaceAction,
    RaceConfig,
    RaceStrategyEnv,
    TireCompound,
    TireProperties,
)
from src.envs.race_strategy_env_v1 import RaceStrategyV1Env
from src.envs.race_v1_config import (
    Climate,
    CompoundV1,
    RaceActionV1,
    RaceConfigV1,
    TrackStatus,
)

# Register the environments with Gymnasium's global environment registry
register(
    id="RaceStrategy-v0",
    entry_point="src.envs.race_strategy_env:RaceStrategyEnv",
    max_episode_steps=60,
)
register(
    id="RaceStrategy-v1",
    entry_point="src.envs.race_strategy_env_v1:RaceStrategyV1Env",
    max_episode_steps=60,
)

__all__ = [
    "RaceStrategyEnv",
    "RaceConfig",
    "TireCompound",
    "PaceMode",
    "RaceAction",
    "TireProperties",
    "RaceStrategyV1Env",
    "RaceConfigV1",
    "CompoundV1",
    "RaceActionV1",
    "TrackStatus",
    "Climate",
]
