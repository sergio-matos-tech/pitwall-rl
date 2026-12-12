"""Validation-only grid search for the forecast-aware heuristic."""

from dataclasses import asdict
from itertools import product
from typing import Any

from src.agents.forecast_heuristic_v1 import ForecastAwareHeuristicBot, ForecastHeuristicConfig
from src.envs.race_strategy_env_v1 import RaceStrategyV1Env
from src.evaluation.race_runner_v1 import BotPolicy, mean_return, run_many
from src.training.vec_env import VALIDATION_SEEDS


def calibrate_forecast() -> dict[str, Any]:
    """Maximize mean simulator return with deterministic grid-order tie-breaking."""
    grid = {
        "inter_entry": (0.24, 0.32, 0.40),
        "slick_exit": (0.17, 0.23),
        "wet_entry": (0.60, 0.69),
        "dry_stop_wear": (0.66, 0.77),
        "neutral_stop_wear": (0.38, 0.53),
    }
    env = RaceStrategyV1Env()
    candidates = []
    for values in product(*grid.values()):
        cfg = ForecastHeuristicConfig(**dict(zip(grid, values, strict=True)))
        policy = BotPolicy(ForecastAwareHeuristicBot(cfg), name="forecast")
        races = run_many(env, policy, VALIDATION_SEEDS)
        candidates.append({"config": asdict(cfg), "mean_return": mean_return(races)})
    candidates.sort(key=lambda row: row["mean_return"], reverse=True)
    return {
        "validation_seeds": list(VALIDATION_SEEDS),
        "objective": "Maximum mean simulator return over the fixed validation seeds",
        "grid": grid,
        "selected": candidates[0]["config"],
        "trials": candidates,
    }
