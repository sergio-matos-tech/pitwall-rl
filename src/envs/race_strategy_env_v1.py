"""RaceStrategy-v1: stochastic Interlagos race-strategy environment.

Extends the academic RaceStrategy-v0 MDP (kept untouched in
``race_strategy_env``) with dynamic weather, Safety Car / VSC neutralizations
and traffic. See ``race_v1_config`` for parameters and ``race_v1_dynamics`` for
the physics.

MDP specification
-----------------
Observation (13 floats, all in [0, 1] except ``last_lap_delta`` in [-1, 1]):

    0  lap_progress         lap / total_laps
    1  tire_wear            0 = new, 1 = puncture
    2  compound_code        {SOFT, MEDIUM, HARD, INTER, WET} -> {0, .25, .5, .75, 1}
    3  fuel_ratio           fuel_kg / initial_fuel
    4  pit_stops            stops / 5 (clipped)
    5  last_lap_delta       clip((last_lap - base) / 60, -1, 1)
    6  fia_rule_satisfied   1 if (>= 2 dry compounds used) or (INTER/WET used)
    7  track_wetness        current wetness in [0, 1]
    8  forecast_5lap        noisy mean wetness expected over the next 5 laps
    9  is_vsc               1 if Virtual Safety Car is out this lap
    10 is_sc                1 if Safety Car is out this lap
    11 traffic              dirty-air / car-ahead density
    12 neutral_laps_left    SC/VSC laps remaining (incl. current) / 4

Actions (Discrete(8)): PUSH, BALANCED, CONSERVE, PIT_SOFT, PIT_MEDIUM,
PIT_HARD, PIT_INTER, PIT_WET.

Reward: ``-(lap_time - base_lap_time)`` per lap, a terminal ``+finish_bonus``
(FIA-compliant finish) or ``-illegal_strategy_penalty`` (rule broken), and a
DNF penalty ``-(base + per_lap * remaining_laps)`` for punctures / crashes.

Markov property: all exogenous randomness is drawn at reset (see
``race_v1_dynamics``); ``step`` is a deterministic function of the full internal
state and the action, and the observation is a (partially observed, noisy)
view of that state. ``get_state``/``set_state`` expose the full state.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import numpy.typing as npt

from src.envs.race_strategy_env import PaceMode
from src.envs.race_v1_config import (
    DRY_COMPOUNDS,
    OBSERVATION_FEATURES,
    PIT_ACTION_TO_COMPOUND,
    WET_WEATHER_COMPOUNDS,
    Climate,
    CompoundV1,
    RaceActionV1,
    RaceConfigV1,
    TrackStatus,
)
from src.envs.race_v1_dynamics import (
    EpisodeSchedule,
    build_schedule,
    incident_risk,
    traffic_time_penalty,
    traffic_wear_multiplier,
    wetness_lap_penalty,
    wetness_wear_multiplier,
)

_COMPOUND_CODE_DENOM = float(len(CompoundV1) - 1)


class RaceStrategyV1Env(gym.Env[npt.NDArray[np.float32], int]):
    """Gymnasium environment ``RaceStrategy-v1`` (stochastic Interlagos)."""

    metadata: dict[str, Any] = {"render_modes": ["human", "ansi"], "render_fps": 10}

    def __init__(
        self,
        config: RaceConfigV1 | None = None,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        self.config = config if config is not None else RaceConfigV1()
        self.render_mode = render_mode

        self.action_space = spaces.Discrete(len(RaceActionV1))
        lows = np.zeros(self.config.obs_dim, dtype=np.float32)
        highs = np.ones(self.config.obs_dim, dtype=np.float32)
        lows[5] = -1.0
        self.observation_space = spaces.Box(low=lows, high=highs, dtype=np.float32)

        self._schedule: EpisodeSchedule | None = None
        self._lap = 0
        self._wear = 0.0
        self._compound = CompoundV1.MEDIUM
        self._fuel = self.config.initial_fuel
        self._pits = 0
        self._last_lap_time = self.config.base_lap_time
        self._used_dry: set[int] = set()
        self._used_wet_weather = False
        self._tyres_run: set[CompoundV1] = set()
        self._traffic = 0.5
        self._cum_time = 0.0
        self._dnf_reason: str | None = None
        self._lap_history: list[dict[str, Any]] = []

    # ------------------------------------------------------------------ #
    # Gymnasium API
    # ------------------------------------------------------------------ #
    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[npt.NDArray[np.float32], dict[str, Any]]:
        """Reset the race.

        Options:
            starting_compound: CompoundV1 (default chosen from initial wetness).
            climate: force a Climate (testing / scenario scripting).
            wetness_schedule: explicit wetness per lap (overrides the weather chain).
            status_schedule: explicit TrackStatus per lap (overrides SC generation).
        """
        super().reset(seed=seed)
        opts = options or {}

        climate = opts.get("climate")
        self._schedule = build_schedule(
            self.config,
            self.np_random,
            climate=None if climate is None else int(climate),
            wetness_override=opts.get("wetness_schedule"),
            status_override=opts.get("status_schedule"),
        )
        sched = self._schedule

        if "starting_compound" in opts:
            start = CompoundV1(int(opts["starting_compound"]))
        else:
            w0 = float(sched.wetness[0])
            wp = self.config.wetness
            if w0 >= wp.inter_hi:
                start = CompoundV1.WET
            elif w0 >= wp.slick_limit:
                start = CompoundV1.INTER
            else:
                start = CompoundV1.MEDIUM

        self._lap = 0
        self._wear = 0.0
        self._compound = start
        self._fuel = float(self.config.initial_fuel)
        self._pits = 0
        self._last_lap_time = float(self.config.base_lap_time)
        self._used_dry = {int(start)} if start in DRY_COMPOUNDS and not self.config.tyre_credit_after_lap else set()
        self._used_wet_weather = start in WET_WEATHER_COMPOUNDS and not self.config.tyre_credit_after_lap
        self._tyres_run.clear()
        self._traffic = float(sched.traffic_initial)
        self._cum_time = 0.0
        self._dnf_reason = None
        self._lap_history.clear()

        obs = self._get_observation()
        info = self._get_info()
        if self.render_mode == "human":
            self.render()
        return obs, info

    def step(
        self,
        action: int | np.integer | RaceActionV1,
    ) -> tuple[npt.NDArray[np.float32], float, bool, bool, dict[str, Any]]:
        """Drive one lap with ``action``."""
        if self._schedule is None:
            raise RuntimeError("Call reset() before step().")
        if not self.action_space.contains(action):
            raise ValueError(
                f"Invalid action {action!r} passed to step. Action space is {self.action_space}."
            )
        cfg = self.config
        sc = cfg.safety_car
        sched = self._schedule
        t = self._lap
        if t >= cfg.total_laps or self._dnf_reason is not None:
            raise RuntimeError("Episode already finished; call reset().")

        act = RaceActionV1(int(action))
        is_pit = act >= RaceActionV1.PIT_SOFT
        wetness = float(sched.wetness[t])
        status = TrackStatus(int(sched.status[t]))
        neutral = status != TrackStatus.GREEN
        compound = self._compound
        props = cfg.compounds[compound]

        # --- Pace mode and neutralization modifiers --------------------------
        if is_pit or act == RaceActionV1.BALANCED:
            pace_mode = PaceMode.BALANCED
        elif act == RaceActionV1.PUSH:
            pace_mode = PaceMode.PUSH
        else:
            pace_mode = PaceMode.CONSERVE
        pace_delta, pace_wear_mult, pace_fuel_mult = cfg.pace_modifiers[pace_mode]
        risk_pace_mult = cfg.pace_risk_multipliers[pace_mode]
        if status == TrackStatus.SC:
            pace_delta, pace_wear_mult, pace_fuel_mult = (
                0.0,
                sc.wear_multiplier_sc,
                sc.fuel_multiplier_sc,
            )
            neutral_pace = cfg.base_lap_time * sc.pace_multiplier_sc
            pit_loss = sc.pit_loss_sc if is_pit else 0.0
        elif status == TrackStatus.VSC:
            pace_delta, pace_wear_mult, pace_fuel_mult = (
                0.0,
                sc.wear_multiplier_vsc,
                sc.fuel_multiplier_vsc,
            )
            neutral_pace = cfg.base_lap_time * sc.pace_multiplier_vsc
            pit_loss = sc.pit_loss_vsc if is_pit else 0.0
        else:
            neutral_pace = 0.0
            pit_loss = sc.pit_loss_green if is_pit else 0.0
        if neutral:
            risk_pace_mult = 1.0

        # --- Tire state penalties (same non-linear cliff as v0) --------------
        wear = self._wear
        linear_penalty = props.linear_wear_penalty * wear
        cliff_penalty = 0.0
        if wear > props.cliff_threshold:
            rel = (wear - props.cliff_threshold) / max(1e-5, 1.0 - props.cliff_threshold)
            cliff_penalty = props.cliff_max_penalty * (rel**props.cliff_exponent)
        tire_penalty = linear_penalty + cliff_penalty
        is_puncture = wear >= cfg.puncture_wear_threshold
        puncture_penalty_time = cfg.puncture_time_penalty if is_puncture else 0.0

        # --- Weather / traffic -------------------------------------------------
        wet_penalty = wetness_lap_penalty(compound, wetness, cfg.wetness)
        rain_slowdown = cfg.wetness.rain_slowdown * wetness
        traffic = self._traffic
        traffic_pen = 0.0
        traffic_wear = 1.0
        if not neutral:
            traffic_pen = traffic_time_penalty(
                traffic, cfg.traffic.threshold, cfg.traffic.max_time_penalty
            )
            traffic_wear = traffic_wear_multiplier(
                traffic, cfg.traffic.threshold, cfg.traffic.max_wear_multiplier
            )

        # --- Fuel -----------------------------------------------------------------
        fuel_penalty = self._fuel * cfg.fuel_time_penalty_per_kg
        fuel_consumed = max(
            0.5, cfg.fuel_burn_base * pace_fuel_mult + float(sched.fuel_noise[t])
        )
        fuel_after = self._fuel - fuel_consumed
        fuel_shortfall = cfg.enforce_fuel_budget and fuel_after < 0.0
        self._fuel = max(0.0, fuel_after)

        # --- Spin / crash (compound-wetness mismatch) -------------------------
        risk = incident_risk(compound, wetness, cfg.wetness) * risk_pace_mult
        if neutral:
            risk *= sc.risk_multiplier
        u = float(sched.risk_u[t])
        is_crash = bool(u < risk * cfg.wetness.crash_fraction)
        is_spin = bool((not is_crash) and u < risk)
        spin_time = cfg.wetness.spin_time_loss if is_spin else 0.0

        # --- Lap time -----------------------------------------------------------
        lap_noise = float(sched.lap_noise[t]) * (sc.lap_noise_multiplier if neutral else 1.0)
        potential = (
            cfg.base_lap_time
            + props.base_lap_delta
            + pace_delta
            + fuel_penalty
            + tire_penalty
            + wet_penalty
            + rain_slowdown
            + traffic_pen
            + spin_time
            + lap_noise
        )
        lap_time = max(neutral_pace, potential) if neutral else potential
        lap_time = max(70.0, lap_time) + pit_loss + puncture_penalty_time

        # --- State update ---------------------------------------------------------
        self._lap = t + 1
        self._last_lap_time = lap_time
        self._cum_time += lap_time

        completed_lap = not (is_puncture or is_crash or fuel_shortfall)
        tyre_used = compound.name if completed_lap else None
        if completed_lap:
            self._tyres_run.add(compound)
            if cfg.tyre_credit_after_lap:
                self._credit_compound(compound)

        if is_pit:
            new_compound = PIT_ACTION_TO_COMPOUND[act]
            self._compound = new_compound
            self._wear = 0.0
            self._pits += 1
            if not cfg.tyre_credit_after_lap:
                self._credit_compound(new_compound)
        else:
            wear_step = (
                props.base_wear_rate
                * pace_wear_mult
                * (1.0 + 0.5 * wear**2)
                * wetness_wear_multiplier(compound, wetness, cfg.wetness)
                * traffic_wear
                + float(sched.wear_noise[t])
                + (cfg.wetness.spin_wear if is_spin else 0.0)
            )
            self._wear = float(np.clip(wear + max(0.0, wear_step), 0.0, 1.0))

        self._traffic = self._next_traffic(t, is_pit, neutral)

        # --- Termination -----------------------------------------------------------
        if is_puncture:
            self._dnf_reason = "puncture"
        elif is_crash:
            self._dnf_reason = "crash"
        elif fuel_shortfall:
            self._dnf_reason = "fuel_exhausted"
        is_dnf = self._dnf_reason is not None
        terminated = bool(is_dnf or self._lap >= cfg.total_laps)

        # --- Reward -------------------------------------------------------------------
        lap_reward = -(lap_time - cfg.base_lap_time)
        terminal = 0.0
        if is_dnf:
            remaining = cfg.total_laps - self._lap
            terminal = -(cfg.dnf_penalty_base + cfg.dnf_penalty_per_remaining_lap * remaining)
        elif terminated:
            if self._fia_satisfied():
                terminal = cfg.finish_bonus
            else:
                terminal = -cfg.illegal_strategy_penalty
        reward = float(lap_reward + terminal)

        obs = self._get_observation()
        info = self._get_info()
        info.update(
            {
                "lap_time": lap_time,
                "lap_reward": lap_reward,
                "is_pit_stop": is_pit,
                "is_puncture": is_puncture,
                "is_crash": is_crash,
                "is_spin": is_spin,
                "is_dnf": is_dnf,
                "dnf_reason": self._dnf_reason,
                "pace_mode": pace_mode.name,
                "tire_penalty": tire_penalty,
                "wetness_penalty": wet_penalty,
                "traffic_penalty": traffic_pen,
                "fuel_penalty": fuel_penalty,
                "pit_loss": pit_loss,
                "lap_status": status.name,
                "lap_wetness": wetness,
                "lap_traffic": traffic,
                "incident_risk": risk,
                "incident_draw": u,
                "crash_threshold": risk * cfg.wetness.crash_fraction,
                "tyre_used": tyre_used,
                "fuel_at_finish": self._fuel if terminated and not is_dnf else None,
            }
        )
        self._lap_history.append(
            {
                "lap": self._lap,
                "action": act.name,
                "compound": compound.name,
                "wear": wear,
                "wetness": wetness,
                "status": status.name,
                "traffic": traffic,
                "lap_time": lap_time,
                "pit_loss": pit_loss,
                "cumulative_time": self._cum_time,
                "reward": reward,
            }
        )
        if self.render_mode == "human":
            self.render()
        return obs, reward, terminated, False, info

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #
    def _next_traffic(self, t: int, is_pit: bool, neutral: bool) -> float:
        tc = self.config.traffic
        sched = self._schedule
        assert sched is not None
        noise = float(sched.traffic_noise[t])
        next_status = int(sched.status[min(t + 1, self.config.total_laps)])
        if next_status != TrackStatus.GREEN:
            value = self.config.safety_car.bunched_traffic + 0.03 * noise
        elif neutral:
            value = self.config.safety_car.restart_traffic + 0.03 * noise
        elif is_pit:
            value = tc.pit_rejoin_low + tc.pit_rejoin_span * float(sched.traffic_u[t])
        else:
            value = (
                tc.persistence * self._traffic
                + (1.0 - tc.persistence) * tc.long_run_mean
                + tc.noise_std * noise
            )
        return float(np.clip(value, 0.0, 1.0))

    def _fia_satisfied(self) -> bool:
        if not self.config.mandatory_dry_compound_change:
            return True
        return self._used_wet_weather or len(self._used_dry) >= 2

    def _credit_compound(self, compound: CompoundV1) -> None:
        if compound in DRY_COMPOUNDS:
            self._used_dry.add(int(compound))
        else:
            self._used_wet_weather = True

    def _get_observation(self) -> npt.NDArray[np.float32]:
        cfg = self.config
        sched = self._schedule
        assert sched is not None
        t = min(self._lap, cfg.total_laps)
        status = int(sched.status[t])
        forecast = float(
            np.clip(sched.forecast_true[t] + sched.forecast_noise[t], 0.0, 1.0)
        )
        obs = np.array(
            [
                self._lap / cfg.total_laps,
                self._wear,
                int(self._compound) / _COMPOUND_CODE_DENOM,
                self._fuel / cfg.initial_fuel,
                min(1.0, self._pits / cfg.pit_count_norm),
                float(
                    np.clip((self._last_lap_time - cfg.base_lap_time) / cfg.lap_delta_norm, -1.0, 1.0)
                ),
                1.0 if self._fia_satisfied() else 0.0,
                float(sched.wetness[t]),
                forecast,
                1.0 if status == TrackStatus.VSC else 0.0,
                1.0 if status == TrackStatus.SC else 0.0,
                self._traffic,
                min(1.0, float(sched.neutral_left[t]) / cfg.neutral_laps_norm),
            ],
            dtype=np.float32,
        )
        return np.clip(obs, self.observation_space.low, self.observation_space.high)

    def _get_info(self) -> dict[str, Any]:
        cfg = self.config
        sched = self._schedule
        assert sched is not None
        t = min(self._lap, cfg.total_laps)
        return {
            "current_lap": self._lap,
            "total_laps": cfg.total_laps,
            "tire_wear": self._wear,
            "current_compound": self._compound.name,
            "fuel_kg": self._fuel,
            "pit_stops_count": self._pits,
            "cumulative_time": self._cum_time,
            "compounds_used": sorted(CompoundV1(c).name for c in self._used_dry)
            + (["WET_WEATHER"] if self._used_wet_weather else []),
            "valid_strategy": self._fia_satisfied(),
            "fia_waived_by_wet_tire": self._used_wet_weather,
            "tyres_run": sorted(compound.name for compound in self._tyres_run),
            "track_wetness": float(sched.wetness[t]),
            "track_status": TrackStatus(int(sched.status[t])).name,
            "traffic": self._traffic,
            "climate": Climate(sched.climate).name,
            "dnf_reason": self._dnf_reason,
        }

    # ------------------------------------------------------------------ #
    # Introspection / state snapshots (used by tests, highlights and the UI)
    # ------------------------------------------------------------------ #
    @property
    def schedule(self) -> EpisodeSchedule:
        """Exogenous schedule of the current race (weather, SC, noise)."""
        if self._schedule is None:
            raise RuntimeError("Call reset() first.")
        return self._schedule

    @property
    def lap_history(self) -> list[dict[str, Any]]:
        return self._lap_history

    def get_state(self) -> dict[str, Any]:
        """Return a deep copy of the full internal (Markov) state."""
        return deepcopy(
            {
                "schedule": self._schedule,
                "lap": self._lap,
                "wear": self._wear,
                "compound": self._compound,
                "fuel": self._fuel,
                "pits": self._pits,
                "last_lap_time": self._last_lap_time,
                "used_dry": self._used_dry,
                "used_wet_weather": self._used_wet_weather,
                "tyres_run": self._tyres_run,
                "traffic": self._traffic,
                "cum_time": self._cum_time,
                "dnf_reason": self._dnf_reason,
            }
        )

    def set_state(self, state: dict[str, Any]) -> None:
        """Restore a snapshot produced by :meth:`get_state`."""
        s = deepcopy(state)
        self._schedule = s["schedule"]
        self._lap = s["lap"]
        self._wear = s["wear"]
        self._compound = s["compound"]
        self._fuel = s["fuel"]
        self._pits = s["pits"]
        self._last_lap_time = s["last_lap_time"]
        self._used_dry = s["used_dry"]
        self._used_wet_weather = s["used_wet_weather"]
        self._tyres_run = s.get("tyres_run", set())
        self._traffic = s["traffic"]
        self._cum_time = s["cum_time"]
        self._dnf_reason = s["dnf_reason"]

    def render(self) -> str | None:
        sched = self._schedule
        t = min(self._lap, self.config.total_laps)
        wet = float(sched.wetness[t]) if sched is not None else 0.0
        status = TrackStatus(int(sched.status[t])).name if sched is not None else "GREEN"
        text = (
            f"[Lap {self._lap:02d}/{self.config.total_laps:02d}] "
            f"{self._compound.name:<6} wear {self._wear * 100:3.0f}% | "
            f"wet {wet:4.2f} {status:<5} traffic {self._traffic:4.2f} | "
            f"pits {self._pits} | total {self._cum_time:8.2f}s"
        )
        if self.render_mode == "human":
            print(text)
            return None
        return text

    def close(self) -> None:
        self._lap_history.clear()
        super().close()


__all__ = ["RaceStrategyV1Env", "OBSERVATION_FEATURES"]
