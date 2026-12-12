"""Tests for the ReactiveHeuristicBot and the v1 race runner."""

from __future__ import annotations

import numpy as np
import pytest

import src.envs  # noqa: F401
from src.agents.reactive_heuristic_v1 import ReactiveHeuristicBot
from src.envs import RaceStrategyV1Env
from src.envs.race_v1_config import CompoundV1, RaceActionV1
from src.evaluation.race_runner_v1 import (
    REGIME_DRY,
    REGIME_SC,
    REGIME_WET,
    BotPolicy,
    RandomPolicy,
    run_many,
    run_race,
)


def make_obs(
    lap=10, wear=0.2, compound=CompoundV1.MEDIUM, wetness=0.0, vsc=0.0, sc=0.0, fia=0.0
) -> np.ndarray:
    obs = np.zeros(13, dtype=np.float32)
    obs[0] = lap / 50
    obs[1] = wear
    obs[2] = int(compound) / 4
    obs[3] = 1 - lap / 50
    obs[6] = fia
    obs[7] = wetness
    obs[9] = vsc
    obs[10] = sc
    obs[11] = 0.4
    return obs


@pytest.mark.parametrize(
    ("wetness", "compound", "expected"),
    [
        (0.30, CompoundV1.MEDIUM, RaceActionV1.PIT_INTER),
        (0.25, CompoundV1.HARD, RaceActionV1.PIT_INTER),
        (0.70, CompoundV1.INTER, RaceActionV1.PIT_WET),
        (0.80, CompoundV1.MEDIUM, RaceActionV1.PIT_WET),
        (0.10, CompoundV1.INTER, None),  # dried out: leave to slick-switch rule below
    ],
)
def test_bot_weather_calls(wetness, compound, expected):
    bot = ReactiveHeuristicBot()
    action = bot.act(make_obs(wetness=wetness, compound=compound, fia=1.0))
    if expected is None:
        assert action in (
            RaceActionV1.PIT_SOFT,
            RaceActionV1.PIT_MEDIUM,
            RaceActionV1.PIT_HARD,
        )
    else:
        assert action == expected


def test_bot_returns_to_slicks_when_track_dries_with_hysteresis():
    bot = ReactiveHeuristicBot()
    # 0.20 is inside the 0.15-0.25 hysteresis band: stay on inters
    assert bot.act(make_obs(wetness=0.20, compound=CompoundV1.INTER, fia=1.0)) == RaceActionV1.BALANCED
    assert bot.act(make_obs(wetness=0.14, compound=CompoundV1.INTER, fia=1.0)) in (3, 4, 5)


def test_bot_stays_on_wets_until_track_drains():
    bot = ReactiveHeuristicBot()
    assert bot.act(make_obs(wetness=0.55, compound=CompoundV1.WET, fia=1.0)) == RaceActionV1.BALANCED
    assert bot.act(make_obs(wetness=0.40, compound=CompoundV1.WET, fia=1.0)) == RaceActionV1.PIT_INTER


def test_bot_opportunistic_stop_under_safety_car():
    bot = ReactiveHeuristicBot()
    under_sc = bot.act(make_obs(lap=15, wear=0.50, sc=1.0))
    green = bot.act(make_obs(lap=15, wear=0.50))
    low_wear = bot.act(make_obs(lap=15, wear=0.30, sc=1.0))
    assert under_sc in (3, 4, 5)
    assert green == RaceActionV1.BALANCED
    assert low_wear == RaceActionV1.BALANCED
    assert bot.act(make_obs(lap=15, wear=0.50, vsc=1.0)) in (3, 4, 5)


def test_bot_dry_one_stop_changes_compound_for_fia():
    bot = ReactiveHeuristicBot()
    bot.act(make_obs(lap=1, compound=CompoundV1.MEDIUM))
    action = bot.act(make_obs(lap=25, wear=0.5, compound=CompoundV1.MEDIUM))
    assert action in (RaceActionV1.PIT_HARD, RaceActionV1.PIT_SOFT)


def test_bot_completes_dry_green_races_legally():
    env = RaceStrategyV1Env()
    results = []
    for seed in range(300):
        env.reset(seed=seed)
        sched = env.schedule
        if sched.wetness[:50].max() < 0.2 and not sched.status[:50].any():
            results.append(run_race(env, BotPolicy(), seed))
        if len(results) >= 15:
            break
    assert len(results) >= 10
    assert all(r.regime == REGIME_DRY and not r.dnf and r.fia_ok for r in results)
    assert all(1 <= r.pit_stops <= 3 for r in results)


def test_bot_beats_random_and_finishes_wet_races():
    env = RaceStrategyV1Env()
    seeds = list(range(40))
    bot = run_many(env, BotPolicy(), seeds)
    rnd = run_many(env, RandomPolicy(), seeds)
    assert np.mean([r.total_reward for r in bot]) > np.mean([r.total_reward for r in rnd]) + 100
    assert np.mean([r.dnf for r in bot]) < 0.15
    assert any(r.regime == REGIME_WET for r in bot)
    wet = [r for r in bot if r.regime == REGIME_WET and r.max_wetness >= 0.3]
    assert any(any(c[2] in ("INTER", "WET") for c in r.pit_calls) for r in wet)


def test_regime_classification_and_context_are_policy_independent():
    env = RaceStrategyV1Env()
    a = run_race(env, BotPolicy(), 33)
    b = run_race(env, RandomPolicy(), 33)
    assert (a.regime, a.climate, a.wet_laps, a.neutral_windows) == (
        b.regime,
        b.climate,
        b.wet_laps,
        b.neutral_windows,
    )
    seen = {run_race(env, BotPolicy(), s, keep_log=False).regime for s in range(60)}
    assert {REGIME_DRY, REGIME_SC, REGIME_WET} <= seen


def test_bot_is_deterministic():
    env = RaceStrategyV1Env()
    r1 = run_race(env, BotPolicy(), 77)
    r2 = run_race(env, BotPolicy(), 77)
    assert r1.total_reward == r2.total_reward and r1.pit_calls == r2.pit_calls
