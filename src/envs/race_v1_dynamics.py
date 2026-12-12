"""Pure physics and stochastic-schedule generators for RaceStrategy-v1.

All functions here are side-effect free. Randomness is only consumed in
``build_schedule`` through a ``numpy.random.Generator`` (the environment's
``self.np_random``), in a fixed draw order, so every episode is exactly
reproducible from its seed.

Design note (common random numbers & Markov property)
-----------------------------------------------------
At reset the environment draws the *entire* exogenous noise of the race
(weather path, Safety Car schedule, lap-time / fuel / wear noise, incident
uniforms, forecast noise, traffic noise). ``step`` is then a deterministic
function of ``(internal_state, action)``: the schedule is part of the hidden
state. Consequences:

* the transition kernel is Markov in the full internal state;
* two different agents racing the same seed face *exactly* the same weather
  and the same luck, so benchmark differences come from decisions only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from src.envs.race_v1_config import (
    DRY_COMPOUNDS,
    Climate,
    CompoundV1,
    RaceConfigV1,
    RainRegime,
    SafetyCarConfig,
    TrackStatus,
    WeatherConfig,
    WetnessPhysics,
)

# --------------------------------------------------------------------------- #
# Compound <-> wetness physics
# --------------------------------------------------------------------------- #


def wetness_lap_penalty(compound: CompoundV1, wetness: float, p: WetnessPhysics) -> float:
    """Lap-time penalty (s) of running ``compound`` on a track with ``wetness``."""
    if compound in DRY_COMPOUNDS:
        if wetness <= p.slick_ok_max:
            return 0.0
        if wetness <= p.slick_limit:
            frac = (wetness - p.slick_ok_max) / (p.slick_limit - p.slick_ok_max)
            return p.slick_ramp_penalty * frac
        return min(
            p.slick_ramp_penalty + p.slick_slope * (wetness - p.slick_limit),
            p.max_wetness_penalty,
        )
    if compound == CompoundV1.INTER:
        if wetness < p.inter_lo:
            return p.inter_dry_slope * (p.inter_lo - wetness)
        if wetness <= p.inter_hi:
            return 0.0
        return min(p.inter_wet_slope * (wetness - p.inter_hi), p.max_wetness_penalty)
    # Full wet
    if wetness >= p.wet_lo:
        return 0.0
    return p.wet_slope * (p.wet_lo - wetness)


def wetness_wear_multiplier(compound: CompoundV1, wetness: float, p: WetnessPhysics) -> float:
    """Tire-wear multiplier induced by a compound / wetness mismatch."""
    if compound in DRY_COMPOUNDS:
        return 1.0
    if compound == CompoundV1.INTER:
        if wetness < p.inter_overheat_wetness:
            frac = (p.inter_overheat_wetness - wetness) / p.inter_overheat_wetness
            return 1.0 + (p.inter_overheat_max_mult - 1.0) * frac
        if wetness < p.inter_lo:
            return 1.3
        if wetness > p.inter_hi:
            return 1.0 + 1.5 * (wetness - p.inter_hi) / max(1e-6, 1.0 - p.inter_hi)
        return 1.0
    # Full wet: melts on dry / damp tracks
    if wetness >= p.wet_lo:
        return 1.0
    frac = (p.wet_lo - wetness) / p.wet_lo
    return 1.0 + (p.wet_dry_wear_max_mult - 1.0) * frac


def incident_risk(compound: CompoundV1, wetness: float, p: WetnessPhysics) -> float:
    """Per-lap probability of a spin/crash event for the compound/wetness pair."""
    if compound in DRY_COMPOUNDS:
        if wetness <= p.slick_ok_max:
            return 0.0
        if wetness <= p.slick_limit:
            return p.slick_risk_ramp
        return min(
            p.slick_risk_base + p.slick_risk_slope * (wetness - p.slick_limit),
            p.slick_risk_max,
        )
    if compound == CompoundV1.INTER:
        if wetness > p.inter_hi:
            return p.inter_flood_risk_base + p.inter_flood_risk_slope * (wetness - p.inter_hi)
        return 0.0
    return 0.0  # Full wet tires: low spin risk, steady pace


def optimal_compound_for_wetness(wetness: float, p: WetnessPhysics | None = None) -> str:
    """Nominal tire family for a wetness: 'dry' | 'inter' | 'wet'."""
    p = p or WetnessPhysics()
    if wetness < p.slick_limit:
        return "dry"
    if wetness <= p.inter_hi:
        return "inter"
    return "wet"


def traffic_time_penalty(traffic: float, threshold: float, max_penalty: float) -> float:
    """Dirty-air lap-time penalty: 0 below threshold, up to ``max_penalty`` at 1.0."""
    if traffic <= threshold:
        return 0.0
    return max_penalty * (traffic - threshold) / (1.0 - threshold)


def traffic_wear_multiplier(traffic: float, threshold: float, max_extra: float) -> float:
    """Dirty-air wear multiplier (1.0 below threshold, 1 + max_extra at traffic 1)."""
    if traffic <= threshold:
        return 1.0
    return 1.0 + max_extra * (traffic - threshold) / (1.0 - threshold)


# --------------------------------------------------------------------------- #
# Episode schedule (all exogenous noise of one race)
# --------------------------------------------------------------------------- #


@dataclass
class EpisodeSchedule:
    """Pre-drawn exogenous randomness of one race (part of the hidden state)."""

    climate: int
    wetness: npt.NDArray[np.float64]  # (n_laps + horizon + 1,) wetness at lap start
    rain_regime: npt.NDArray[np.int64]  # (n_laps + horizon + 1,) latent regime
    forecast_true: npt.NDArray[np.float64]  # (n_laps + 1,) mean wetness of next H laps
    forecast_noise: npt.NDArray[np.float64]  # (n_laps + 1,)
    status: npt.NDArray[np.int64]  # (n_laps + 1,) TrackStatus at lap start
    neutral_left: npt.NDArray[np.int64]  # (n_laps + 1,) neutral laps left incl. current
    lap_noise: npt.NDArray[np.float64]  # (n_laps,)
    fuel_noise: npt.NDArray[np.float64]  # (n_laps,)
    wear_noise: npt.NDArray[np.float64]  # (n_laps,)
    risk_u: npt.NDArray[np.float64]  # (n_laps,)
    traffic_noise: npt.NDArray[np.float64]  # (n_laps,)
    traffic_u: npt.NDArray[np.float64]  # (n_laps,)
    traffic_initial: float


def _cumulative_pick(u: float, probs: tuple[float, ...]) -> int:
    acc = 0.0
    for i, p in enumerate(probs):
        acc += p
        if u < acc:
            return i
    return len(probs) - 1


def generate_weather(
    cfg: WeatherConfig,
    climate: int,
    n: int,
    u_regime: npt.NDArray[np.float64],
    u_intensity: npt.NDArray[np.float64],
    u_init: npt.NDArray[np.float64],
    noise: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64]]:
    """Roll the Markov weather chain for ``n`` laps and return (wetness, regimes)."""
    matrix = cfg.transitions[climate]
    regime = _cumulative_pick(float(u_init[0]), cfg.initial_regime[climate])
    lo_w, hi_w = cfg.initial_wetness[climate]
    wet = lo_w + (hi_w - lo_w) * float(u_init[1])

    lo, hi = cfg.regime_intensity[regime]
    target = lo + (hi - lo) * float(u_intensity[0])

    wetness = np.empty(n, dtype=np.float64)
    regimes = np.empty(n, dtype=np.int64)
    for t in range(n):
        wetness[t] = wet
        regimes[t] = regime
        if regime == RainRegime.CLEAR:
            rain = 0.0
        else:
            rain = min(1.0, max(0.0, target + cfg.intensity_noise_std * float(noise[t])))
        if rain > wet:
            wet = wet + cfg.wetting_rate * (rain - wet)
        else:
            wet = max(rain, wet - (cfg.drying_base + cfg.drying_prop * wet))
        wet = min(1.0, max(0.0, wet))
        new_regime = _cumulative_pick(float(u_regime[t]), matrix[regime])
        if new_regime != regime:
            lo, hi = cfg.regime_intensity[new_regime]
            target = lo + (hi - lo) * float(u_intensity[t])
            regime = new_regime
    return wetness, regimes


def neutral_left_from_status(status: npt.NDArray[np.int64]) -> npt.NDArray[np.int64]:
    """Laps of the current neutralization left (including the current lap)."""
    left = np.zeros_like(status)
    run = 0
    for t in range(len(status) - 1, -1, -1):
        s = status[t]
        if s == TrackStatus.GREEN:
            run = 0
        elif t + 1 < len(status) and status[t + 1] == s:
            run += 1
        else:
            run = 1
        left[t] = run
    return left


def generate_status(
    cfg: SafetyCarConfig,
    wetness: npt.NDArray[np.float64],
    n_laps: int,
    u_incident: npt.NDArray[np.float64],
    u_kind: npt.NDArray[np.float64],
    u_duration: npt.NDArray[np.float64],
) -> npt.NDArray[np.int64]:
    """Draw the SC/VSC schedule (higher incident rate on wet tracks)."""
    status = np.zeros(n_laps + 1, dtype=np.int64)
    t = cfg.first_incident_lap
    cooldown = 0
    while t < n_laps:
        w = float(wetness[t])
        p_inc = cfg.base_incident_prob + cfg.wet_incident_prob * w
        if cooldown == 0 and float(u_incident[t]) < p_inc:
            p_sc = cfg.sc_share_dry + (cfg.sc_share_wet - cfg.sc_share_dry) * w
            is_sc = float(u_kind[t]) < p_sc
            lo, hi = cfg.sc_duration if is_sc else cfg.vsc_duration
            duration = lo + int(float(u_duration[t]) * (hi - lo + 1))
            duration = min(duration, hi)
            kind = TrackStatus.SC if is_sc else TrackStatus.VSC
            end = min(n_laps, t + duration)
            status[t:end] = int(kind)
            t = end
            cooldown = cfg.cooldown_laps
            continue
        cooldown = max(0, cooldown - 1)
        t += 1
    return status


def build_schedule(
    config: RaceConfigV1,
    rng: np.random.Generator,
    climate: int | None = None,
    wetness_override: npt.ArrayLike | None = None,
    status_override: npt.ArrayLike | None = None,
) -> EpisodeSchedule:
    """Draw every exogenous random quantity of a race in a fixed order."""
    T = config.total_laps
    H = config.weather.forecast_horizon
    n_w = T + H + 1

    u_climate = float(rng.random())
    u_init = rng.random(2)
    u_regime = rng.random(n_w)
    u_intensity = rng.random(n_w)
    w_noise = rng.normal(size=n_w)
    u_incident = rng.random(T + 1)
    u_kind = rng.random(T + 1)
    u_duration = rng.random(T + 1)
    lap_noise = rng.normal(0.0, config.lap_noise_std, size=T)
    fuel_noise = rng.normal(0.0, config.fuel_noise_std, size=T)
    wear_noise = rng.normal(0.0, config.wear_noise_std, size=T)
    risk_u = rng.random(T)
    traffic_noise = rng.normal(0.0, 1.0, size=T)
    traffic_u = rng.random(T)
    forecast_noise = rng.normal(0.0, config.weather.forecast_noise_std, size=T + 1)
    traffic_initial = config.traffic.initial_low + config.traffic.initial_span * float(rng.random())

    if climate is None:
        climate = _cumulative_pick(u_climate, config.weather.climate_probs)
    climate = int(climate)

    wetness, regimes = generate_weather(
        config.weather, climate, n_w, u_regime, u_intensity, u_init, w_noise
    )
    if wetness_override is not None:
        arr = np.asarray(wetness_override, dtype=np.float64).ravel()
        if arr.size == 0:
            raise ValueError("wetness_schedule must be non-empty.")
        padded = np.full(n_w, float(arr[-1]), dtype=np.float64)
        padded[: min(n_w, arr.size)] = np.clip(arr[:n_w], 0.0, 1.0)
        wetness = padded
        regimes = np.zeros(n_w, dtype=np.int64)

    if status_override is not None:
        arr_s = np.asarray(status_override, dtype=np.int64).ravel()
        status = np.zeros(T + 1, dtype=np.int64)
        status[: min(T + 1, arr_s.size)] = arr_s[: T + 1]
    else:
        status = generate_status(config.safety_car, wetness, T, u_incident, u_kind, u_duration)
    left = neutral_left_from_status(status)

    forecast_true = np.empty(T + 1, dtype=np.float64)
    for t in range(T + 1):
        forecast_true[t] = float(np.mean(wetness[t + 1 : t + 1 + H]))

    return EpisodeSchedule(
        climate=climate,
        wetness=wetness,
        rain_regime=regimes,
        forecast_true=forecast_true,
        forecast_noise=forecast_noise,
        status=status,
        neutral_left=left,
        lap_noise=lap_noise,
        fuel_noise=fuel_noise,
        wear_noise=wear_noise,
        risk_u=risk_u,
        traffic_noise=traffic_noise,
        traffic_u=traffic_u,
        traffic_initial=float(traffic_initial),
    )
