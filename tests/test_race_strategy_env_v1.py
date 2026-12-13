"""Unit tests for RaceStrategy-v1 (stochastic Interlagos environment)."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest

import src.envs  # noqa: F401 - registers RaceStrategy-v0 / v1
from src.envs import RaceStrategyV1Env
from src.envs.race_v1_config import (
    Climate,
    CompoundV1,
    RaceActionV1,
    RaceConfigV1,
    TrackStatus,
    WetnessPhysics,
)
from src.envs.race_v1_dynamics import (
    incident_risk,
    traffic_time_penalty,
    traffic_wear_multiplier,
    wetness_lap_penalty,
    wetness_wear_multiplier,
)

T = 50
DRY = np.zeros(T + 1)
GREEN = np.zeros(T + 1, dtype=int)


def test_step_after_crash_is_rejected_without_mutation() -> None:
    import pickle

    env = RaceStrategyV1Env()
    env.reset(seed=20036)
    env.step(RaceActionV1.PUSH)
    _, _, terminated, _, info = env.step(RaceActionV1.PIT_WET)
    assert terminated and info["dnf_reason"] == "crash"
    before = pickle.dumps((env.get_state(), env.lap_history))
    with pytest.raises(RuntimeError, match="Episode already finished"):
        env.step(RaceActionV1.PUSH)
    assert pickle.dumps((env.get_state(), env.lap_history)) == before


def make_env(**kwargs) -> RaceStrategyV1Env:
    return RaceStrategyV1Env(**kwargs)


def rollout(env: RaceStrategyV1Env, seed: int, actions, options=None):
    obs, _ = env.reset(seed=seed, options=options)
    trace = [obs.copy()]
    rewards = []
    info = {}
    for a in actions:
        obs, r, term, trunc, info = env.step(a)
        trace.append(obs.copy())
        rewards.append(r)
        if term or trunc:
            break
    return np.array(trace), np.array(rewards), info


def dry_options(**extra):
    opts = {"wetness_schedule": DRY, "status_schedule": GREEN}
    opts.update(extra)
    return opts


def test_strict_fuel_retires_car_without_a_finish_or_tyre_credit() -> None:
    config = RaceConfigV1(initial_fuel=1.0, enforce_fuel_budget=True, tyre_credit_after_lap=True)
    env = RaceStrategyV1Env(config)
    env.reset(seed=42, options=dry_options())
    _, _, terminated, _, info = env.step(RaceActionV1.PUSH)
    assert terminated and info["dnf_reason"] == "fuel_exhausted"
    assert info["fuel_kg"] == 0.0
    assert info["fuel_at_finish"] is None
    assert info["tyre_used"] is None


@pytest.mark.parametrize("strict", [False, True])
def test_lap_50_pit_credit_respects_sensitivity_mode(strict: bool) -> None:
    config = RaceConfigV1(tyre_credit_after_lap=strict)
    env = RaceStrategyV1Env(config)
    actions = [RaceActionV1.CONSERVE] * 49 + [RaceActionV1.PIT_INTER]
    _, _, info = rollout(env, 42, actions, dry_options())
    assert not info["is_dnf"]
    assert info["tyre_used"] == "MEDIUM"
    assert info["tyres_run"] == ["MEDIUM"]
    assert info["valid_strategy"] is not strict
    assert info["fuel_at_finish"] > 0.0


# --------------------------------------------------------------------------- #
# Registration / spaces
# --------------------------------------------------------------------------- #
def test_registered_and_v0_still_available():
    assert gym.make("RaceStrategy-v1").unwrapped.action_space.n == 8
    assert gym.make("RaceStrategy-v0").unwrapped.action_space.n == 6


def test_spaces_and_action_enum():
    env = make_env()
    assert env.action_space.n == 8
    assert env.observation_space.shape == (13,)
    assert [a.name for a in RaceActionV1] == [
        "PUSH", "BALANCED", "CONSERVE", "PIT_SOFT", "PIT_MEDIUM", "PIT_HARD", "PIT_INTER", "PIT_WET",
    ]


def test_invalid_action_raises():
    env = make_env()
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.step(8)


def test_step_before_reset_raises():
    with pytest.raises(RuntimeError):
        make_env().step(1)


# --------------------------------------------------------------------------- #
# Determinism
# --------------------------------------------------------------------------- #
def test_exact_seed_determinism():
    rng = np.random.default_rng(0)
    actions = [int(a) for a in rng.integers(0, 8, size=T)]
    env_a, env_b = make_env(), make_env()
    for seed in (0, 7, 123):
        tr_a, rw_a, info_a = rollout(env_a, seed, actions)
        tr_b, rw_b, info_b = rollout(env_b, seed, actions)
        np.testing.assert_array_equal(tr_a, tr_b)
        np.testing.assert_array_equal(rw_a, rw_b)
        assert info_a["cumulative_time"] == info_b["cumulative_time"]


def test_same_env_reused_is_deterministic_and_seeds_differ():
    env = make_env()
    actions = [1] * 10
    tr1, _, _ = rollout(env, 5, actions)
    tr2, _, _ = rollout(env, 5, actions)
    tr3, _, _ = rollout(env, 6, actions)
    np.testing.assert_array_equal(tr1, tr2)
    assert not np.array_equal(tr1, tr3)


def test_weather_and_sc_schedule_independent_of_actions():
    """Common random numbers: same seed => same weather / SC whatever the agent does."""
    env = make_env()
    env.reset(seed=11)
    w1, s1 = env.schedule.wetness.copy(), env.schedule.status.copy()
    for _ in range(5):
        env.step(RaceActionV1.PUSH)
    env.reset(seed=11)
    np.testing.assert_array_equal(w1, env.schedule.wetness)
    np.testing.assert_array_equal(s1, env.schedule.status)


# --------------------------------------------------------------------------- #
# Observation
# --------------------------------------------------------------------------- #
def test_observation_bounds_over_random_races():
    env = make_env()
    low, high = env.observation_space.low, env.observation_space.high
    rng = np.random.default_rng(1)
    for seed in range(60):
        obs, _ = env.reset(seed=seed)
        assert obs.dtype == np.float32 and obs.shape == (13,)
        assert np.all(obs >= low) and np.all(obs <= high)
        done = False
        while not done:
            obs, _, term, trunc, _ = env.step(int(rng.integers(0, 8)))
            assert np.all(obs >= low) and np.all(obs <= high), obs
            assert np.all(np.isfinite(obs))
            done = term or trunc


def test_observation_encodes_weather_status_and_compound():
    env = make_env()
    wet = np.full(T + 1, 0.5)
    status = np.zeros(T + 1, dtype=int)
    status[0] = TrackStatus.SC
    status[1] = TrackStatus.SC
    obs, _ = env.reset(seed=3, options={"wetness_schedule": wet, "status_schedule": status})
    assert obs[7] == pytest.approx(0.5)
    assert obs[10] == 1.0 and obs[9] == 0.0
    assert obs[12] == pytest.approx(2 / 4)
    assert obs[2] == pytest.approx(CompoundV1.INTER / 4)  # auto start tire for w=0.5
    obs2, *_ = env.step(RaceActionV1.BALANCED)
    assert obs2[12] == pytest.approx(1 / 4)
    obs3, *_ = env.step(RaceActionV1.BALANCED)
    assert obs3[10] == 0.0 and obs3[12] == 0.0

    vsc = np.zeros(T + 1, dtype=int)
    vsc[0] = TrackStatus.VSC
    obs, _ = env.reset(seed=3, options={"wetness_schedule": DRY, "status_schedule": vsc})
    assert obs[9] == 1.0 and obs[10] == 0.0


def test_forecast_tracks_future_wetness():
    env = make_env()
    wet = np.zeros(T + 1)
    wet[10:] = 0.8  # rain arrives at lap 11
    obs, _ = env.reset(seed=2, options={"wetness_schedule": wet, "status_schedule": GREEN})
    assert obs[7] == 0.0
    assert obs[8] < 0.25  # laps 1..5 look dry from lap 0
    for _ in range(6):
        obs, *_ = env.step(RaceActionV1.BALANCED)
    # now at lap index 6: window 7..11 contains wetness 0.8 at index 10 => ~0.16 avg
    assert obs[8] > 0.0
    for _ in range(3):
        obs, *_ = env.step(RaceActionV1.BALANCED)
    assert obs[8] > 0.5  # strong forecast right before the shower


# --------------------------------------------------------------------------- #
# FIA rule
# --------------------------------------------------------------------------- #
def _run_with_pits(pits: dict[int, int], options=None, seed=4):
    """Race 50 laps on a dry green track; ``pits`` maps lap index -> action."""
    env = make_env()
    obs, info = env.reset(seed=seed, options=options or dry_options())
    total = 0.0
    for lap in range(T):
        obs, r, term, trunc, info = env.step(pits.get(lap, RaceActionV1.BALANCED))
        total += r
        if term:
            break
    return total, info, obs


def test_fia_rule_enforced_in_dry_race():
    total, info, obs = _run_with_pits({20: RaceActionV1.PIT_MEDIUM})  # same compound
    assert info["valid_strategy"] is False
    assert obs[6] == 0.0
    total_ok, info_ok, obs_ok = _run_with_pits({20: RaceActionV1.PIT_HARD})
    assert info_ok["valid_strategy"] is True and obs_ok[6] == 1.0
    # -100 illegal vs +20 bonus => 120 gap, minus the (small) pace difference M vs H
    assert total_ok - total > 80.0


@pytest.mark.parametrize("action", [RaceActionV1.PIT_INTER, RaceActionV1.PIT_WET])
def test_fia_rule_waived_when_inter_or_wet_used(action):
    # Race entirely on a dry track, only compounds M -> I/W -> M (no 2nd dry compound).
    pits = {5: action, 6: RaceActionV1.PIT_MEDIUM}
    # Medium throughout: only ONE dry compound ever used.
    total, info, obs = _run_with_pits(pits)
    assert info["fia_waived_by_wet_tire"] is True
    assert info["valid_strategy"] is True
    assert obs[6] == 1.0


def test_fia_waiver_flag_immediately_in_observation():
    env = make_env()
    env.reset(seed=1, options=dry_options())
    obs, *_ = env.step(RaceActionV1.BALANCED)
    assert obs[6] == 0.0
    obs, *_ = env.step(RaceActionV1.PIT_INTER)
    assert obs[6] == 1.0


def test_wet_start_waives_rule():
    env = make_env()
    obs, info = env.reset(seed=1, options={"wetness_schedule": np.full(T + 1, 0.5)})
    assert info["fia_waived_by_wet_tire"] and obs[6] == 1.0


# --------------------------------------------------------------------------- #
# Safety Car / VSC
# --------------------------------------------------------------------------- #
def _pit_vs_stay(status_name: TrackStatus, lap_idx: int = 5):
    status = np.zeros(T + 1, dtype=int)
    status[lap_idx : lap_idx + 2] = int(status_name)
    out = {}
    for label, act in (("stay", RaceActionV1.BALANCED), ("pit", RaceActionV1.PIT_HARD)):
        env = make_env()
        env.reset(seed=9, options={"wetness_schedule": DRY, "status_schedule": status})
        for _ in range(lap_idx):
            env.step(RaceActionV1.BALANCED)
        _, _, _, _, info = env.step(act)
        out[label] = info
    return out


@pytest.mark.parametrize(
    ("status", "expected"),
    [(TrackStatus.GREEN, 22.0), (TrackStatus.VSC, 14.0), (TrackStatus.SC, 11.0)],
)
def test_pit_loss_depends_on_track_status(status, expected):
    res = _pit_vs_stay(status)
    assert res["pit"]["pit_loss"] == pytest.approx(expected)
    assert res["stay"]["pit_loss"] == 0.0
    assert res["pit"]["lap_time"] - res["stay"]["lap_time"] == pytest.approx(expected, abs=1e-6)
    assert res["pit"]["lap_status"] == status.name


def test_neutralization_caps_lap_time_and_reduces_wear_and_fuel():
    cfg = RaceConfigV1()
    status = np.zeros(T + 1, dtype=int)
    status[5:7] = int(TrackStatus.SC)
    green_env, sc_env = make_env(), make_env()
    green_env.reset(seed=1, options=dry_options())
    sc_env.reset(seed=1, options={"wetness_schedule": DRY, "status_schedule": status})
    for _ in range(5):
        green_env.step(RaceActionV1.PUSH)
        sc_env.step(RaceActionV1.PUSH)
    w0, f0 = sc_env._wear, sc_env._fuel
    _, _, _, _, gi = green_env.step(RaceActionV1.PUSH)
    _, _, _, _, si = sc_env.step(RaceActionV1.PUSH)
    # Even pushing, lap time is the (slower) SC pace
    assert si["lap_time"] == pytest.approx(cfg.base_lap_time * cfg.safety_car.pace_multiplier_sc, abs=1e-6)
    assert si["lap_time"] > gi["lap_time"]
    assert (sc_env._wear - w0) < 0.5 * (green_env._wear - w0)
    assert (f0 - sc_env._fuel) < (f0 - green_env._fuel)  # fuel burn reduced


def test_incident_rate_higher_on_wet_track():
    env = make_env()
    neutral_dry, neutral_wet = 0, 0
    for seed in range(300):
        env.reset(seed=seed, options={"wetness_schedule": np.zeros(T + 1)})
        neutral_dry += int((env.schedule.status[:T] != 0).sum())
        env.reset(seed=seed, options={"wetness_schedule": np.ones(T + 1)})
        neutral_wet += int((env.schedule.status[:T] != 0).sum())
    assert neutral_wet > 1.5 * neutral_dry > 0


def test_sc_and_vsc_durations():
    env = make_env()
    seen_sc, seen_vsc = set(), set()
    for seed in range(400):
        env.reset(seed=seed, options={"wetness_schedule": np.full(T + 1, 0.6)})
        status = env.schedule.status[:T]
        i = 0
        while i < T:
            if status[i] != 0:
                j = i
                while j + 1 < T and status[j + 1] == status[i]:
                    j += 1
                if j + 1 < T:  # not truncated by race end
                    (seen_sc if status[i] == TrackStatus.SC else seen_vsc).add(j - i + 1)
                i = j + 1
            else:
                i += 1
    assert seen_sc and seen_sc <= {2, 3, 4}
    assert seen_vsc and seen_vsc <= {1, 2}


def test_cheap_stop_under_sc_beats_green_stop_in_total_time():
    status = np.zeros(T + 1, dtype=int)
    status[24:27] = int(TrackStatus.SC)
    times = {}
    for label, lap in (("sc", 24), ("green", 30)):
        env = make_env()
        env.reset(seed=8, options={"wetness_schedule": DRY, "status_schedule": status})
        for i in range(T):
            _, _, term, _, info = env.step(
                RaceActionV1.PIT_HARD if i == lap else RaceActionV1.BALANCED
            )
            if term:
                break
        times[label] = info["cumulative_time"]
    assert times["sc"] < times["green"] - 5.0


# --------------------------------------------------------------------------- #
# Weather / compound physics
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("w", [0.0, 0.1, 0.19])
def test_slicks_optimal_when_dry(w):
    p = WetnessPhysics()
    assert wetness_lap_penalty(CompoundV1.MEDIUM, w, p) == 0.0
    assert incident_risk(CompoundV1.SOFT, w, p) == 0.0
    assert wetness_lap_penalty(CompoundV1.INTER, w, p) > 0.0


def test_slicks_degrade_steeply_above_025_and_risk_spikes():
    p = WetnessPhysics()
    assert wetness_lap_penalty(CompoundV1.HARD, 0.25, p) <= p.slick_ramp_penalty + 1e-9
    pen_30 = wetness_lap_penalty(CompoundV1.HARD, 0.30, p)
    pen_50 = wetness_lap_penalty(CompoundV1.HARD, 0.50, p)
    assert pen_30 > 3.0 and pen_50 > 15.0
    assert incident_risk(CompoundV1.HARD, 0.5, p) > 5 * incident_risk(CompoundV1.HARD, 0.22, p) > 0


def test_inter_optimal_window_and_dry_overheat():
    p = WetnessPhysics()
    for w in (0.2, 0.4, 0.65):
        assert wetness_lap_penalty(CompoundV1.INTER, w, p) == 0.0
    assert wetness_lap_penalty(CompoundV1.INTER, 0.9, p) > 8.0
    # overheats / degrades fast on a bone dry track
    assert wetness_wear_multiplier(CompoundV1.INTER, 0.02, p) > 4.0
    assert wetness_wear_multiplier(CompoundV1.INTER, 0.4, p) == 1.0


def test_full_wet_optimal_above_065_and_penalized_when_dry():
    p = WetnessPhysics()
    assert wetness_lap_penalty(CompoundV1.WET, 0.8, p) == 0.0
    assert incident_risk(CompoundV1.WET, 0.8, p) == 0.0
    assert wetness_lap_penalty(CompoundV1.WET, 0.1, p) > 10.0
    assert wetness_wear_multiplier(CompoundV1.WET, 0.05, p) > 3.5
    assert wetness_wear_multiplier(CompoundV1.WET, 0.9, p) == 1.0


@pytest.mark.parametrize(
    ("wetness", "best"),
    [(0.05, CompoundV1.MEDIUM), (0.45, CompoundV1.INTER), (0.90, CompoundV1.WET)],
)
def test_env_lap_time_ranking_by_wetness(wetness, best):
    times = {}
    for comp in (CompoundV1.MEDIUM, CompoundV1.INTER, CompoundV1.WET):
        env = make_env()
        env.reset(
            seed=21,
            options={
                "wetness_schedule": np.full(T + 1, wetness),
                "status_schedule": GREEN,
                "starting_compound": comp,
            },
        )
        _, _, _, _, info = env.step(RaceActionV1.BALANCED)
        times[comp] = info["lap_time"]
    assert min(times, key=times.get) == best
    assert max(times.values()) - min(times.values()) > 1.5


def test_slick_in_downpour_causes_dnf_and_wet_tire_does_not():
    wet = {"wetness_schedule": np.full(T + 1, 0.9), "status_schedule": GREEN}
    env = make_env()
    dnf_slick = dnf_wet = 0
    for seed in range(80):
        for comp, name in ((CompoundV1.MEDIUM, "slick"), (CompoundV1.WET, "wet")):
            env.reset(seed=seed, options={**wet, "starting_compound": comp})
            for _ in range(15):
                _, _, term, _, info = env.step(RaceActionV1.BALANCED)
                if term:
                    break
            if info["dnf_reason"] == "crash":
                if name == "slick":
                    dnf_slick += 1
                else:
                    dnf_wet += 1
    assert dnf_slick > 10
    assert dnf_wet == 0


def test_weather_mix_across_seeds_is_balanced():
    env = make_env()
    dry = wet = 0
    n = 400
    for seed in range(n):
        env.reset(seed=1000 + seed)
        peak = (env.schedule.wetness[:T] >= 0.20).sum()
        if peak >= 3:
            wet += 1
        else:
            dry += 1
    assert 0.30 <= dry / n <= 0.50
    assert 0.50 <= wet / n <= 0.70


def test_wetness_is_smooth_markovian():
    env = make_env()
    max_jump = 0.0
    for seed in range(100):
        env.reset(seed=seed)
        w = env.schedule.wetness
        assert np.all((w >= 0.0) & (w <= 1.0))
        max_jump = max(max_jump, float(np.abs(np.diff(w)).max()))
    assert max_jump < 0.6


def test_all_climates_reachable():
    env = make_env()
    seen = set()
    for seed in range(100):
        env.reset(seed=seed)
        seen.add(env.schedule.climate)
    assert seen == {int(c) for c in Climate}


# --------------------------------------------------------------------------- #
# Traffic
# --------------------------------------------------------------------------- #
def test_traffic_penalty_and_wear_functions():
    assert traffic_time_penalty(0.5, 0.5, 0.8) == 0.0
    assert traffic_time_penalty(1.0, 0.5, 0.8) == pytest.approx(0.8)
    assert traffic_time_penalty(0.75, 0.5, 0.8) == pytest.approx(0.4)
    assert traffic_wear_multiplier(0.3, 0.5, 0.18) == 1.0
    assert 1.15 <= traffic_wear_multiplier(1.0, 0.5, 0.18) <= 1.20


def test_traffic_slows_the_car_and_wears_tires():
    base = {"wetness_schedule": DRY, "status_schedule": GREEN}
    env_a, env_b = make_env(), make_env()
    env_a.reset(seed=3, options=base)
    env_b.reset(seed=3, options=base)
    env_a._traffic = 0.0
    env_b._traffic = 1.0
    _, _, _, _, ia = env_a.step(RaceActionV1.BALANCED)
    _, _, _, _, ib = env_b.step(RaceActionV1.BALANCED)
    assert ib["lap_time"] - ia["lap_time"] == pytest.approx(0.8, abs=1e-9)
    assert env_b._wear / env_a._wear == pytest.approx(1.18, rel=0.02)


def test_pitting_moves_car_to_a_different_traffic_window():
    env = make_env()
    env.reset(seed=5, options=dry_options())
    env._traffic = 0.95
    after_pit = []
    for seed in range(40):
        env.reset(seed=seed, options=dry_options())
        env._traffic = 0.95
        env.step(RaceActionV1.PIT_HARD)
        after_pit.append(env._traffic)
    assert np.mean(after_pit) < 0.7  # escapes the train on average
    assert np.std(after_pit) > 0.1  # but the new window is random


# --------------------------------------------------------------------------- #
# Rewards / termination
# --------------------------------------------------------------------------- #
def test_puncture_ends_race_with_dnf_penalty():
    env = make_env()
    env.reset(seed=1, options=dry_options())
    reward = None
    for lap in range(T):
        _, reward, term, _, info = env.step(RaceActionV1.PUSH)
        if term:
            break
    assert info["is_puncture"] and info["is_dnf"] and info["dnf_reason"] == "puncture"
    assert reward < -100.0
    assert info["current_lap"] < T


def test_full_clean_race_gets_finish_bonus():
    total, info, _ = _run_with_pits({22: RaceActionV1.PIT_HARD})
    assert info["current_lap"] == T and not info["is_dnf"] and info["valid_strategy"]
    assert -260.0 < total < 0.0  # 50 laps of small deltas plus +20 bonus


# --------------------------------------------------------------------------- #
# Markov property
# --------------------------------------------------------------------------- #
def test_markov_property_state_snapshot_is_sufficient():
    """Restoring the full internal state into a fresh env yields identical futures."""
    rng = np.random.default_rng(4)
    for seed in (0, 1, 2, 3):
        env = make_env()
        env.reset(seed=seed)
        for _ in range(int(rng.integers(5, 30))):
            env.step(int(rng.integers(0, 8)))
        snap = env.get_state()
        future_actions = [int(a) for a in rng.integers(0, 8, size=8)]

        clone = make_env()
        clone.reset(seed=999)  # unrelated history
        clone.set_state(snap)

        for a in future_actions:
            o1, r1, t1, _, _ = env.step(a)
            o2, r2, t2, _, _ = clone.step(a)
            np.testing.assert_array_equal(o1, o2)
            assert r1 == r2 and t1 == t2
            if t1:
                break
