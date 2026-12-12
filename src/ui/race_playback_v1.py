"""Synchronized 3-Competitor Race Playback & Team Radio Engine for RaceStrategy-v1.

Pre-executes deterministic rollouts of:
  1. PPO-Clip + GAE (`checkpoints/v1_ppo.pt`) -> pi(a|s), V(s)
  2. Double-DQN (`checkpoints/v1_ddqn.pt`) -> Q(s,a), max_a Q(s,a)
  3. ReactiveHeuristicBot -> active rule reason & binary action vector

All three competitors race on the exact same `RaceStrategy-v1` seed (Common Random
Numbers), experiencing identical Interlagos weather, 5-lap forecasts, and Safety
Car / VSC deployments. Continuous-time interpolation drives smooth 60 FPS track
positions, real pit-lane detour phases (entry -> box dwell -> tire swap -> Senna
exit), progressive gap-vs-heuristic sparklines, and state-triggered F1 Team Radio
engineer callouts.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np

from src.agents.dqn_v1 import DQNAgentV1
from src.agents.ppo_v1 import PPOAgentV1
from src.agents.reactive_heuristic_v1 import ReactiveHeuristicBot
from src.envs.race_strategy_env_v1 import RaceStrategyV1Env
from src.envs.race_v1_config import (
    DRY_COMPOUNDS,
    Climate,
    CompoundV1,
    RaceActionV1,
    RainRegime,
    TrackStatus,
)

HIGHLIGHT_SEEDS: tuple[int, ...] = (20003, 20043, 20016)

COMPETITOR_SPECS_V1: tuple[tuple[str, str, str], ...] = (
    ("ppo", "PPO-Clip + GAE", "PPO"),
    ("double_dqn", "Double-DQN", "D-DQN"),
    ("heuristic", "Heuristic Bot", "HEU"),
)


@dataclass(frozen=True)
class LapTelemetryV1:
    """Complete single-lap telemetry record for one v1 competitor."""

    lap: int  # 1..50
    action: int  # RaceActionV1 (0..7)
    action_name: str
    stint_compound: CompoundV1
    post_compound: CompoundV1
    wear_start: float
    wear_stint_end: float
    wear_post: float
    cliff_threshold: float
    fuel_start: float
    fuel_post: float
    traffic_start: float
    wetness: float
    forecast_5lap: float
    track_status: TrackStatus
    neutral_laps_left: int
    pit_loss: float
    wetness_penalty: float
    traffic_penalty: float
    lap_time: float
    start_cum_time: float
    end_cum_time: float
    reward: float
    cum_reward: float
    pit_stops_after: int
    fia_ok_after: bool
    fia_waived_after: bool
    is_pit_stop: bool
    is_spin: bool
    is_dnf: bool
    dnf_reason: str | None
    action_probs: tuple[float, ...] | None = None
    state_value: float | None = None
    q_values: tuple[float, ...] | None = None
    max_q: float | None = None
    rule_vector: tuple[float, ...] | None = None
    rule_reason: str | None = None


@dataclass(frozen=True)
class RadioMessageV1:
    """Auto-generated F1 Team Radio / Race Control callout triggered by state transitions."""

    sim_time: float
    lap: int
    speaker: str  # 'PPO', 'D-DQN', 'HEURISTIC', 'RACE CTRL', 'WEATHER'
    speaker_key: str  # 'ppo', 'double_dqn', 'heuristic', 'sc', 'weather'
    text: str


@dataclass(frozen=True)
class CompetitorLiveStateV1:
    """Interpolated live state of a single car at continuous race clock `sim_time`."""

    key: str
    display_name: str
    short_tag: str
    position: int  # 1..3
    current_lap: int  # 1..50
    lap_progress: float  # [0.0, 1.0] within current_lap
    continuous_laps: float  # [0.0, 50.0]
    active_compound: CompoundV1
    cliff_threshold: float
    live_wear: float  # [0.0, 1.0]
    live_traffic: float  # [0.0, 1.0]
    pit_stops: int
    fia_compliant: bool
    fia_waived: bool
    is_dnf: bool
    dnf_reason: str | None
    last_lap_time: float
    cumulative_time: float
    gap_to_leader_s: float
    # Pit-lane detour animation state
    in_pit_lane: bool
    pit_phase: str  # 'track' | 'entry' | 'box' | 'exit'
    pit_lane_u: float  # [0.0, 1.0] progress along pit lane geometry when in_pit_lane
    pit_box_elapsed_s: float  # live stopwatch seconds shown in BOX badge (0.0..3.2s)
    pit_loss_s: float  # 22.0 (GREEN), 14.0 (VSC), 11.0 (SC)
    pit_target_compound: CompoundV1 | None
    chosen_action: int
    chosen_action_name: str
    finished: bool
    total_race_time: float
    total_reward: float
    stint_sequence: str
    pit_laps: tuple[int, ...]
    forecast_5lap: float
    action_probs: tuple[float, ...] | None = None
    state_value: float | None = None
    q_values: tuple[float, ...] | None = None
    max_q: float | None = None
    rule_vector: tuple[float, ...] | None = None
    rule_reason: str | None = None


@dataclass(frozen=True)
class TrackEnvironmentStateV1:
    """Exogenous Interlagos weather and Race Control neutralization state at `sim_time`."""

    climate_name: str
    rain_regime: RainRegime
    track_wetness: float  # interpolated continuous wetness in [0, 1]
    forecast_5lap: float  # PPO's actual observed scalar for the displayed decision
    upcoming_wetness_5: tuple[float, ...]  # realized values for the replay overlay
    track_status: TrackStatus
    neutral_laps_left: int
    current_pit_loss_s: float  # 22.0, 14.0, or 11.0


@dataclass(frozen=True)
class RaceFrameStateV1:
    """Complete synchronized 3-car + Interlagos weather frame consumed by `PitWallV1App`."""

    seed: int
    sim_time: float
    max_sim_time: float
    leader_lap: int
    leader_continuous_lap: float
    total_laps: int
    race_finished: bool
    track: TrackEnvironmentStateV1
    standings: tuple[CompetitorLiveStateV1, ...]  # P1..P3
    by_key: dict[str, CompetitorLiveStateV1]
    winner: CompetitorLiveStateV1
    heuristic_total_time: float
    # Pre-computed & progressive sparkline series up to current lap
    lap_wetness_all: tuple[float, ...]  # length 50
    lap_status_all: tuple[int, ...]  # length 50 (TrackStatus int)
    gap_vs_heur_ppo: tuple[tuple[float, float], ...]  # (lap_float, heur_time - ppo_time)
    gap_vs_heur_ddqn: tuple[tuple[float, float], ...]  # (lap_float, heur_time - ddqn_time)
    radio_feed: tuple[RadioMessageV1, ...]  # active messages up to sim_time


def _short_rule_badge(reason: str) -> str:
    """Compact human-readable rule trigger label for the 3-column Policy X-Ray."""
    r = reason.lower()
    if "switch" in r and "->inter" in r:
        return "WET>=25% -> INTER"
    if "switch" in r and "->wet" in r:
        return "WET>=65% -> FULL WET"
    if "switch" in r and "->dry" in r:
        return "DRY<15% -> SLICKS"
    if "neutralization" in r:
        return "SC/VSC WEAR>45%"
    if "planned dry" in r:
        return "FIA 2-COMP L>=25"
    if "emergency" in r:
        return "EMERGENCY WEAR>=85%"
    if "wear" in r:
        return "TIRE CLIFF LIMIT"
    if "push" in r:
        return "FINAL LAPS -> PUSH"
    return "NOMINAL -> BALANCED"


class RacePlaybackV1:
    """Continuous-time playback controller for PPO, Double-DQN, and ReactiveHeuristicBot."""

    BASE_SIM_RATE: float = 60.0  # At 1x, 1 sim minute plays in 1 real second

    # Pit-lane geometry fractions within in-lap / out-lap:
    # In-lap: peel off before Curva do Café at u=0.84, reach box at u=0.90,
    # pause in box u in [0.90, 0.96] (tire swap at 0.93), exit toward S/F u in [0.96, 1.00].
    # Out-lap: continue down pit exit past S do Senna for u in [0.00, 0.14], rejoin main line.
    PIT_ENTRY_START_U: float = 0.84
    PIT_BOX_ARRIVE_U: float = 0.90
    PIT_TIRE_SWAP_U: float = 0.93
    PIT_BOX_LEAVE_U: float = 0.96
    PIT_OUTLAP_REJOIN_U: float = 0.22

    def __init__(
        self,
        ppo_checkpoint: str | Path,
        ddqn_checkpoint: str | Path,
        seed: int = HIGHLIGHT_SEEDS[0],
        highlight_seeds: tuple[int, ...] = HIGHLIGHT_SEEDS,
        device: str = "cpu",
    ) -> None:
        self.ppo_path = Path(ppo_checkpoint)
        self.ddqn_path = Path(ddqn_checkpoint)
        if not self.ppo_path.exists():
            raise FileNotFoundError(f"PPO v1 checkpoint not found: {self.ppo_path}")
        if not self.ddqn_path.exists():
            raise FileNotFoundError(f"Double-DQN v1 checkpoint not found: {self.ddqn_path}")

        self.ppo_agent = PPOAgentV1(device=device)
        self.ppo_meta = self.ppo_agent.load(self.ppo_path)

        self.ddqn_agent = DQNAgentV1(device=device)
        self.ddqn_meta = self.ddqn_agent.load(self.ddqn_path)

        self.heuristic_bot = ReactiveHeuristicBot()
        self.highlight_seeds: tuple[int, ...] = tuple(int(s) for s in highlight_seeds)
        self.seed: int = int(seed)
        self.total_laps: int = 50
        self.sim_time: float = 0.0
        self.max_sim_time: float = 0.0

        self._traces: dict[str, list[LapTelemetryV1]] = {}
        self._stints: dict[str, str] = {}
        self._pit_laps: dict[str, tuple[int, ...]] = {}
        self._climate_name: str = "PASSING_SHOWERS"
        self._wetness_sched: np.ndarray = np.zeros(56, dtype=np.float64)
        self._regime_sched: np.ndarray = np.zeros(56, dtype=np.int64)
        self._status_sched: np.ndarray = np.zeros(51, dtype=np.int64)
        self._neutral_left_sched: np.ndarray = np.zeros(51, dtype=np.int64)
        self._radio_all: list[RadioMessageV1] = []
        self._dramatic_windows: list[tuple[float, float]] = []

        self.reset(seed=self.seed)

    def _simulate_competitor(
        self, key: str, seed: int
    ) -> tuple[list[LapTelemetryV1], str, tuple[int, ...]]:
        """Execute one deterministic 50-lap episode on `RaceStrategy-v1`."""
        env = RaceStrategyV1Env()
        obs, info = env.reset(seed=seed)
        self.total_laps = int(env.config.total_laps)

        if key == "ppo":
            sched = env.schedule
            self._climate_name = Climate(sched.climate).name
            self._wetness_sched = sched.wetness.copy()
            self._regime_sched = sched.rain_regime.copy()
            self._status_sched = sched.status.copy()
            self._neutral_left_sched = sched.neutral_left.copy()

        if key == "heuristic":
            self.heuristic_bot.reset()

        records: list[LapTelemetryV1] = []
        stint_letters: list[str] = [CompoundV1[info["current_compound"]].name[0]]
        pit_laps: list[int] = []
        cum_reward = 0.0
        done = False
        lap_idx = 0

        while not done:
            lap_1idx = lap_idx + 1
            comp_before = CompoundV1[info["current_compound"]]
            wear_before = float(info["tire_wear"])
            fuel_before = float(info["fuel_kg"])
            traffic_before = float(obs[11])
            wetness_now = float(obs[7])
            forecast_now = float(obs[8])
            start_cum_t = float(info["cumulative_time"])
            status_now = TrackStatus(int(env.schedule.status[lap_idx]))
            n_left = int(env.schedule.neutral_left[lap_idx])

            probs_tuple: tuple[float, ...] | None = None
            val_est: float | None = None
            q_tuple: tuple[float, ...] | None = None
            max_q_val: float | None = None
            rule_vec: tuple[float, ...] | None = None
            rule_lbl: str | None = None

            if key == "ppo":
                action = self.ppo_agent.select_action(obs, eval_mode=True)
                probs = self.ppo_agent.action_probs(obs)
                probs_tuple = tuple(float(x) for x in probs)
                val_est = float(self.ppo_agent.state_value(obs))
            elif key == "double_dqn":
                q_vals = self.ddqn_agent.q_values(obs)
                action = int(np.argmax(q_vals))
                q_tuple = tuple(float(x) for x in q_vals)
                max_q_val = float(np.max(q_vals))
            elif key == "heuristic":
                action = self.heuristic_bot.act(obs)
                rule_vec = tuple(
                    1.0 if idx == action else 0.0 for idx in range(len(RaceActionV1))
                )
                rule_lbl = _short_rule_badge(self.heuristic_bot.last_reason)
            else:
                raise ValueError(f"Unknown competitor key: {key}")

            act_enum = RaceActionV1(action)
            is_pit = act_enum >= RaceActionV1.PIT_SOFT
            comp_props = env.config.compounds[comp_before]
            pace_mult = (
                1.55
                if act_enum == RaceActionV1.PUSH
                else (0.70 if act_enum == RaceActionV1.CONSERVE else 1.00)
            )
            wear_end_est = float(
                np.clip(
                    wear_before
                    + comp_props.base_wear_rate
                    * pace_mult
                    * (1.0 + 0.5 * (wear_before**2)),
                    0.0,
                    1.0,
                )
            )

            next_obs, reward, terminated, truncated, step_info = env.step(action)
            cum_reward += float(reward)
            done = bool(terminated or truncated)

            post_comp = CompoundV1[step_info["current_compound"]]
            if step_info["is_pit_stop"]:
                letter = "I" if post_comp == CompoundV1.INTER else (
                    "W" if post_comp == CompoundV1.WET else post_comp.name[0]
                )
                stint_letters.append(letter)
                pit_laps.append(lap_1idx)

            records.append(
                LapTelemetryV1(
                    lap=lap_1idx,
                    action=action,
                    action_name=act_enum.name,
                    stint_compound=comp_before,
                    post_compound=post_comp,
                    wear_start=wear_before,
                    wear_stint_end=wear_end_est if is_pit else float(step_info["tire_wear"]),
                    wear_post=float(step_info["tire_wear"]),
                    cliff_threshold=float(comp_props.cliff_threshold),
                    fuel_start=fuel_before,
                    fuel_post=float(step_info["fuel_kg"]),
                    traffic_start=traffic_before,
                    wetness=wetness_now,
                    forecast_5lap=forecast_now,
                    track_status=status_now,
                    neutral_laps_left=n_left,
                    pit_loss=float(step_info["pit_loss"]),
                    wetness_penalty=float(step_info["wetness_penalty"]),
                    traffic_penalty=float(step_info["traffic_penalty"]),
                    lap_time=float(step_info["lap_time"]),
                    start_cum_time=start_cum_t,
                    end_cum_time=float(step_info["cumulative_time"]),
                    reward=float(reward),
                    cum_reward=cum_reward,
                    pit_stops_after=int(step_info["pit_stops_count"]),
                    fia_ok_after=bool(step_info["valid_strategy"])
                    and not bool(step_info["is_dnf"]),
                    fia_waived_after=bool(step_info["fia_waived_by_wet_tire"]),
                    is_pit_stop=bool(step_info["is_pit_stop"]),
                    is_spin=bool(step_info["is_spin"]),
                    is_dnf=bool(step_info["is_dnf"]),
                    dnf_reason=step_info["dnf_reason"],
                    action_probs=probs_tuple,
                    state_value=val_est,
                    q_values=q_tuple,
                    max_q=max_q_val,
                    rule_vector=rule_vec,
                    rule_reason=rule_lbl,
                )
            )
            obs = next_obs
            info = step_info
            lap_idx += 1

        return records, "->".join(stint_letters), tuple(pit_laps)

    def _build_radio_and_highlights(self) -> None:
        """Synthesize human-readable F1 Team Radio events strictly from real transitions."""
        events: list[RadioMessageV1] = []
        dramatic: list[tuple[float, float]] = []

        ppo_recs = self._traces["ppo"]
        ddqn_recs = self._traces["double_dqn"]
        heu_recs = self._traces["heuristic"]
        n_laps = len(ppo_recs)

        prev_wet = 0.0
        prev_status = TrackStatus.GREEN
        announced_caught: set[tuple[str, int]] = set()
        announced_lull_hold = False

        for idx in range(n_laps):
            lap = idx + 1
            pr = ppo_recs[idx]
            dr = ddqn_recs[idx] if idx < len(ddqn_recs) else None
            hr = heu_recs[idx] if idx < len(heu_recs) else None
            t_lap_start = pr.start_cum_time + 2.0

            # 1. Weather onset / drying / deluge announcements
            if prev_wet < 0.25 <= pr.wetness:
                events.append(
                    RadioMessageV1(
                        sim_time=t_lap_start,
                        lap=lap,
                        speaker="WEATHER",
                        speaker_key="weather",
                        text=(
                            f"Rain hits Interlagos! Wetness {pr.wetness * 100:.0f}% "
                            f"(5-lap forecast {pr.forecast_5lap:.0%} wetness)"
                        ),
                    )
                )
                dramatic.append((max(0.0, pr.start_cum_time - 30.0), pr.end_cum_time + 25.0))
            elif prev_wet >= 0.20 > pr.wetness and pr.forecast_5lap < 0.18:
                events.append(
                    RadioMessageV1(
                        sim_time=t_lap_start,
                        lap=lap,
                        speaker="WEATHER",
                        speaker_key="weather",
                        text=f"Track drying ({pr.wetness * 100:.0f}% wetness) — Slick crossover window open",
                    )
                )
            prev_wet = pr.wetness

            # 2. Safety Car / VSC deployments
            if pr.track_status != prev_status:
                if pr.track_status == TrackStatus.SC:
                    events.append(
                        RadioMessageV1(
                            sim_time=t_lap_start + 0.5,
                            lap=lap,
                            speaker="RACE CTRL",
                            speaker_key="sc",
                            text=(
                                f"SAFETY CAR DEPLOYED ({pr.neutral_laps_left}L) — "
                                f"Cheap pit window open (11.0s loss vs 22.0s)"
                            ),
                        )
                    )
                    dramatic.append((max(0.0, pr.start_cum_time - 20.0), pr.end_cum_time + 45.0))
                elif pr.track_status == TrackStatus.VSC:
                    events.append(
                        RadioMessageV1(
                            sim_time=t_lap_start + 0.5,
                            lap=lap,
                            speaker="RACE CTRL",
                            speaker_key="sc",
                            text=(
                                f"VIRTUAL SAFETY CAR ({pr.neutral_laps_left}L) — "
                                f"Pit loss reduced to 14.0s"
                            ),
                        )
                    )
                    dramatic.append((max(0.0, pr.start_cum_time - 15.0), pr.end_cum_time + 30.0))
                elif prev_status != TrackStatus.GREEN:
                    events.append(
                        RadioMessageV1(
                            sim_time=t_lap_start + 0.5,
                            lap=lap,
                            speaker="RACE CTRL",
                            speaker_key="sc",
                            text="GREEN FLAG — Track clear, racing resumes at Interlagos",
                        )
                    )
                prev_status = pr.track_status

            # 3. Per-agent pit calls & tactical reasoning
            for spk, skey, rec in (
                ("PPO", "ppo", pr),
                ("D-DQN", "double_dqn", dr),
                ("HEURISTIC", "heuristic", hr),
            ):
                if rec is None:
                    continue

                # Pit stop callouts fire when car peels into pit entry (~82% of lap)
                if rec.is_pit_stop:
                    t_pit = rec.start_cum_time + 0.80 * rec.lap_time
                    comp_name = rec.post_compound.name
                    if skey == "ppo":
                        dramatic.append((max(0.0, t_pit - 25.0), rec.end_cum_time + 30.0))

                    if rec.track_status in (TrackStatus.SC, TrackStatus.VSC):
                        msg = (
                            f"Cheap {rec.track_status.name} Pit Window "
                            f"({rec.pit_loss:.1f}s loss) -> Fresh {comp_name}"
                        )
                    elif (
                        rec.post_compound in (CompoundV1.INTER, CompoundV1.WET)
                        and rec.wetness < 0.25
                        and rec.forecast_5lap >= 0.22
                    ):
                        msg = (
                            f"BOX BOX -> {comp_name} (Forecast {rec.forecast_5lap:.0%} wetness "
                            f"— anticipatory undercut!)"
                        )
                    elif (
                        rec.stint_compound in (CompoundV1.INTER, CompoundV1.WET)
                        and rec.post_compound in DRY_COMPOUNDS
                        and rec.wetness >= 0.16
                    ):
                        msg = (
                            f"Early slick crossover -> {comp_name} "
                            f"(Wetness {rec.wetness * 100:.0f}%, forecast drying)"
                        )
                    elif (
                        rec.stint_compound in DRY_COMPOUNDS
                        and rec.post_compound in DRY_COMPOUNDS
                        and hr is not None
                        and skey == "heuristic"
                        and rec.wetness < 0.20
                        and rec.forecast_5lap >= 0.25
                    ):
                        msg = (
                            f"BOX -> {comp_name} slicks in brief dry lull "
                            f"(forecast was {rec.forecast_5lap:.0%} wetness)"
                        )
                    elif rec.post_compound in (CompoundV1.INTER, CompoundV1.WET):
                        msg = (
                            f"BOX BOX -> {comp_name} (Wetness {rec.wetness * 100:.0f}%, "
                            f"wear {rec.wear_start * 100:.0f}%)"
                        )
                    else:
                        msg = (
                            f"BOX -> Fresh {comp_name} "
                            f"(Wear {rec.wear_start * 100:.0f}%, {rec.pit_loss:.0f}s stop)"
                        )

                    events.append(
                        RadioMessageV1(
                            sim_time=t_pit,
                            lap=lap,
                            speaker=spk,
                            speaker_key=skey,
                            text=msg,
                        )
                    )

                # Caught on slicks in heavy/moderate rain
                if (
                    rec.stint_compound in DRY_COMPOUNDS
                    and rec.wetness >= 0.25
                    and (rec.wetness_penalty >= 4.5 or rec.is_spin)
                    and (skey, lap // 3) not in announced_caught
                ):
                    announced_caught.add((skey, lap // 3))
                    spin_note = " + SPIN!" if rec.is_spin else ""
                    events.append(
                        RadioMessageV1(
                            sim_time=rec.start_cum_time + 0.38 * rec.lap_time,
                            lap=lap,
                            speaker=spk,
                            speaker_key=skey,
                            text=(
                                f"Caught on {rec.stint_compound.name} slicks in rain! "
                                f"(+{rec.wetness_penalty:.1f}s lost{spin_note})"
                            ),
                        )
                    )

            # 4. False-dry lull hold: PPO stays on INTER while Heuristic switches to slicks
            if (
                not announced_lull_hold
                and hr is not None
                and hr.is_pit_stop
                and hr.post_compound in DRY_COMPOUNDS
                and pr.stint_compound == CompoundV1.INTER
                and not pr.is_pit_stop
                and pr.forecast_5lap >= 0.24
            ):
                announced_lull_hold = True
                events.append(
                    RadioMessageV1(
                        sim_time=hr.start_cum_time + 0.85 * hr.lap_time,
                        lap=lap,
                        speaker="PPO",
                        speaker_key="ppo",
                        text=(
                            f"Holding INTER through false-dry lull "
                            f"(Forecast {pr.forecast_5lap:.0%} wetness)"
                        ),
                    )
                )

        events.sort(key=lambda e: e.sim_time)
        self._radio_all = events

        # Merge overlapping dramatic windows for video pacing
        dramatic.sort()
        merged: list[tuple[float, float]] = []
        for s, e in dramatic:
            if merged and s <= merged[-1][1] + 15.0:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e))
            else:
                merged.append((s, e))
        self._dramatic_windows = merged

    def reset(self, seed: int | None = None) -> RaceFrameStateV1:
        """Simulate all 3 competitors synchronously on `seed` and reset `sim_time`."""
        if seed is not None:
            self.seed = int(seed)

        self._traces.clear()
        self._stints.clear()
        self._pit_laps.clear()

        for key, _, _ in COMPETITOR_SPECS_V1:
            recs, stint_str, p_laps = self._simulate_competitor(key, self.seed)
            self._traces[key] = recs
            self._stints[key] = stint_str
            self._pit_laps[key] = p_laps

        self.sim_time = 0.0
        self.max_sim_time = max(recs[-1].end_cum_time for recs in self._traces.values())
        self._build_radio_and_highlights()
        return self.get_frame_state()

    def cycle_seed(self) -> RaceFrameStateV1:
        """Cycle through highlight seeds `(20003 -> 20043 -> 20016)`."""
        if self.seed in self.highlight_seeds:
            idx = (self.highlight_seeds.index(self.seed) + 1) % len(self.highlight_seeds)
            next_s = self.highlight_seeds[idx]
        else:
            next_s = self.highlight_seeds[0]
        return self.reset(seed=next_s)

    @property
    def is_finished(self) -> bool:
        return self.sim_time >= self.max_sim_time - 1e-6

    @property
    def dramatic_windows(self) -> list[tuple[float, float]]:
        return list(self._dramatic_windows)

    def lap_trace(self, key: str) -> tuple[LapTelemetryV1, ...]:
        """Return the read-only decision and timing trace for a competitor."""
        return tuple(self._traces[key])

    def advance(self, dt_seconds: float, speed_mult: float = 1.0) -> RaceFrameStateV1:
        if dt_seconds > 0.0 and not self.is_finished:
            self.sim_time = min(
                self.max_sim_time,
                self.sim_time + float(dt_seconds) * self.BASE_SIM_RATE * float(speed_mult),
            )
        return self.get_frame_state()

    def step_one_lap(self) -> RaceFrameStateV1:
        """Advance `sim_time` to the completion of the leader's current lap."""
        if self.is_finished:
            return self.get_frame_state()
        snap = self.get_frame_state()
        leader = snap.standings[0]
        recs = self._traces[leader.key]
        idx = min(len(recs) - 1, leader.current_lap - 1)
        target = recs[idx].end_cum_time
        if target <= self.sim_time + 1e-4 and idx + 1 < len(recs):
            target = recs[idx + 1].end_cum_time
        elif idx == len(recs) - 1 and target <= self.sim_time + 1e-4:
            target = self.max_sim_time
        self.sim_time = min(self.max_sim_time, target + 1e-3)
        return self.get_frame_state()

    def seek_to_lap(
        self, lap_1idx: int, lap_fraction: float = 0.5, key: str = "ppo"
    ) -> RaceFrameStateV1:
        """Seek directly to a competitor's lap and intra-lap fraction `[0, 1]`."""
        recs = self._traces[key]
        idx = int(np.clip(lap_1idx - 1, 0, len(recs) - 1))
        rec = recs[idx]
        frac = float(np.clip(lap_fraction, 0.0, 1.0))
        self.sim_time = rec.start_cum_time + frac * rec.lap_time
        return self.get_frame_state()

    def _interpolate_car(
        self, key: str, display_name: str, short_tag: str
    ) -> dict[str, object]:
        recs = self._traces[key]
        total_race_time = recs[-1].end_cum_time
        total_reward = recs[-1].cum_reward

        if self.sim_time >= total_race_time - 1e-6:
            last = recs[-1]
            return {
                "key": key,
                "display_name": display_name,
                "short_tag": short_tag,
                "current_lap": last.lap,
                "lap_progress": 1.0,
                "continuous_laps": float(last.lap),
                "active_compound": last.post_compound,
                "cliff_threshold": last.cliff_threshold,
                "live_wear": last.wear_post,
                "live_traffic": last.traffic_start,
                "pit_stops": last.pit_stops_after,
                "fia_compliant": last.fia_ok_after,
                "fia_waived": last.fia_waived_after,
                "is_dnf": last.is_dnf,
                "dnf_reason": last.dnf_reason,
                "last_lap_time": last.lap_time,
                "cumulative_time": total_race_time,
                "in_pit_lane": False,
                "pit_phase": "track",
                "pit_lane_u": 0.0,
                "pit_box_elapsed_s": 0.0,
                "pit_loss_s": 0.0,
                "pit_target_compound": None,
                "chosen_action": last.action,
                "chosen_action_name": last.action_name,
                "finished": True,
                "total_race_time": total_race_time,
                "total_reward": total_reward,
                "stint_sequence": self._stints[key],
                "pit_laps": self._pit_laps[key],
                "forecast_5lap": last.forecast_5lap,
                "action_probs": last.action_probs,
                "state_value": last.state_value,
                "q_values": last.q_values,
                "max_q": last.max_q,
                "rule_vector": last.rule_vector,
                "rule_reason": last.rule_reason,
            }

        active_idx = 0
        for i, r in enumerate(recs):
            if self.sim_time < r.end_cum_time:
                active_idx = i
                break
        rec = recs[active_idx]
        prev_rec = recs[active_idx - 1] if active_idx > 0 else None

        u = float(
            np.clip(
                (self.sim_time - rec.start_cum_time) / max(1e-6, rec.lap_time),
                0.0,
                0.9999,
            )
        )
        cont_laps = float(active_idx) + u

        # Determine realistic pit-lane detour phase across in-lap end & out-lap exit:
        # pit_lane_u in [0.0, 0.50] = Pit Entry -> Pit Box
        # pit_lane_u == 0.50        = Stationary in Pit Box (BOX stopwatch running!)
        # pit_lane_u in [0.50, 1.0] = Pit Box -> Pit Exit after S do Senna
        in_pit_lane = False
        pit_phase = "track"
        pit_lane_u = 0.0
        pit_box_elapsed_s = 0.0
        pit_loss_s = 0.0
        pit_target: CompoundV1 | None = None

        if rec.is_pit_stop and u >= self.PIT_ENTRY_START_U:
            in_pit_lane = True
            pit_loss_s = rec.pit_loss
            pit_target = rec.post_compound
            if u < self.PIT_BOX_ARRIVE_U:
                pit_phase = "entry"
                frac = (u - self.PIT_ENTRY_START_U) / (
                    self.PIT_BOX_ARRIVE_U - self.PIT_ENTRY_START_U
                )
                # Ease-out deceleration into box
                pit_lane_u = 0.50 * (1.0 - (1.0 - frac) ** 2)
            elif u < self.PIT_BOX_LEAVE_U:
                pit_phase = "box"
                pit_lane_u = 0.50
                box_frac = (u - self.PIT_BOX_ARRIVE_U) / (
                    self.PIT_BOX_LEAVE_U - self.PIT_BOX_ARRIVE_U
                )
                pit_box_elapsed_s = 0.2 + 2.4 * box_frac
            else:
                pit_phase = "exit"
                frac = (u - self.PIT_BOX_LEAVE_U) / (1.0 - self.PIT_BOX_LEAVE_U)
                pit_lane_u = 0.50 + 0.18 * (frac**1.4)
                pit_box_elapsed_s = 2.6
        elif prev_rec is not None and prev_rec.is_pit_stop and u < self.PIT_OUTLAP_REJOIN_U:
            in_pit_lane = True
            pit_phase = "exit"
            pit_loss_s = prev_rec.pit_loss
            pit_target = prev_rec.post_compound
            frac = u / self.PIT_OUTLAP_REJOIN_U
            pit_lane_u = 0.68 + 0.32 * frac

        pit_switched = rec.is_pit_stop and u >= self.PIT_TIRE_SWAP_U

        if pit_switched:
            active_comp = rec.post_compound
            live_wear = 0.0
            pits_now = rec.pit_stops_after
            fia_now = rec.fia_ok_after
            waived_now = rec.fia_waived_after
        else:
            active_comp = rec.stint_compound
            live_wear = rec.wear_start + u * (rec.wear_stint_end - rec.wear_start)
            pits_now = prev_rec.pit_stops_after if prev_rec is not None else 0
            fia_now = (
                prev_rec.fia_ok_after
                if prev_rec is not None
                else (active_comp not in DRY_COMPOUNDS)
            )
            waived_now = (
                prev_rec.fia_waived_after
                if prev_rec is not None
                else (active_comp not in DRY_COMPOUNDS)
            )

        last_lap_t = prev_rec.lap_time if prev_rec is not None else 90.0

        # Build live stint sequence up to current point in the race
        stints_so_far = [recs[0].stint_compound]
        for i in range(active_idx):
            if recs[i].is_pit_stop:
                stints_so_far.append(recs[i].post_compound)
        if pit_switched:
            stints_so_far.append(rec.post_compound)
        live_stint_str = "->".join(
            ("I" if c == CompoundV1.INTER else ("W" if c == CompoundV1.WET else c.name[0]))
            for c in stints_so_far
        )

        return {
            "key": key,
            "display_name": display_name,
            "short_tag": short_tag,
            "current_lap": rec.lap,
            "lap_progress": u,
            "continuous_laps": cont_laps,
            "active_compound": active_comp,
            "cliff_threshold": rec.cliff_threshold,
            "live_wear": float(np.clip(live_wear, 0.0, 1.0)),
            "live_traffic": rec.traffic_start,
            "pit_stops": pits_now,
            "fia_compliant": fia_now,
            "fia_waived": waived_now,
            "is_dnf": False,
            "dnf_reason": None,
            "last_lap_time": last_lap_t,
            "cumulative_time": self.sim_time,
            "in_pit_lane": in_pit_lane,
            "pit_phase": pit_phase,
            "pit_lane_u": float(np.clip(pit_lane_u, 0.0, 1.0)),
            "pit_box_elapsed_s": pit_box_elapsed_s,
            "pit_loss_s": pit_loss_s,
            "pit_target_compound": pit_target,
            "chosen_action": rec.action,
            "chosen_action_name": rec.action_name,
            "finished": False,
            "total_race_time": total_race_time,
            "total_reward": total_reward,
            "stint_sequence": live_stint_str,
            "pit_laps": self._pit_laps[key],
            "forecast_5lap": rec.forecast_5lap,
            "action_probs": rec.action_probs,
            "state_value": rec.state_value,
            "q_values": rec.q_values,
            "max_q": rec.max_q,
            "rule_vector": rec.rule_vector,
            "rule_reason": rec.rule_reason,
        }

    def _compute_gap_series_up_to(
        self, key: str, max_lap_float: float
    ) -> tuple[tuple[float, float], ...]:
        """Compute `(lap, heur_cum_time - agent_cum_time)` up to `max_lap_float`."""
        ag_recs = self._traces[key]
        he_recs = self._traces["heuristic"]
        n = min(len(ag_recs), len(he_recs))
        pts: list[tuple[float, float]] = [(0.0, 0.0)]
        full_laps = int(min(n, np.floor(max_lap_float)))
        for i in range(full_laps):
            gap = he_recs[i].end_cum_time - ag_recs[i].end_cum_time
            pts.append((float(i + 1), float(gap)))
        frac = max_lap_float - full_laps
        if full_laps < n and frac > 1e-3:
            prev_gap = pts[-1][1]
            next_gap = he_recs[full_laps].end_cum_time - ag_recs[full_laps].end_cum_time
            pts.append((float(full_laps) + frac, float(prev_gap + frac * (next_gap - prev_gap))))
        return tuple(pts)

    def get_frame_state(self) -> RaceFrameStateV1:
        """Synthesize full synchronized `RaceFrameStateV1` at `self.sim_time`."""
        raw_cars = [
            self._interpolate_car(k, name, tag) for k, name, tag in COMPETITOR_SPECS_V1
        ]

        def _rank_key(c: dict[str, object]) -> tuple[int, float]:
            if bool(c["is_dnf"]):
                return (-1, float(c["continuous_laps"]))  # type: ignore[arg-type]
            if bool(c["finished"]):
                return (1, -float(c["total_race_time"]))  # type: ignore[arg-type]
            return (0, float(c["continuous_laps"]))  # type: ignore[arg-type]

        raw_cars.sort(key=_rank_key, reverse=True)
        leader_raw = raw_cars[0]
        leader_dist = float(leader_raw["continuous_laps"])  # type: ignore[arg-type]
        leader_total_t = float(leader_raw["total_race_time"])  # type: ignore[arg-type]

        standings: list[CompetitorLiveStateV1] = []
        by_key: dict[str, CompetitorLiveStateV1] = {}

        for idx, c in enumerate(raw_cars):
            if idx == 0:
                gap_s = 0.0
            elif bool(c["finished"]) and bool(leader_raw["finished"]):
                gap_s = float(c["total_race_time"]) - leader_total_t  # type: ignore[arg-type]
            else:
                dist_diff = max(0.0, leader_dist - float(c["continuous_laps"]))  # type: ignore[arg-type]
                gap_s = dist_diff * 94.0
                if bool(leader_raw["finished"]) and not bool(c["finished"]):
                    exact_final = float(c["total_race_time"]) - leader_total_t  # type: ignore[arg-type]
                    gap_s = max(gap_s, min(exact_final, self.sim_time - leader_total_t))

            obj = CompetitorLiveStateV1(
                key=str(c["key"]),
                display_name=str(c["display_name"]),
                short_tag=str(c["short_tag"]),
                position=idx + 1,
                current_lap=int(c["current_lap"]),  # type: ignore[arg-type]
                lap_progress=float(c["lap_progress"]),  # type: ignore[arg-type]
                continuous_laps=float(c["continuous_laps"]),  # type: ignore[arg-type]
                active_compound=c["active_compound"],  # type: ignore[arg-type]
                cliff_threshold=float(c["cliff_threshold"]),  # type: ignore[arg-type]
                live_wear=float(c["live_wear"]),  # type: ignore[arg-type]
                live_traffic=float(c["live_traffic"]),  # type: ignore[arg-type]
                pit_stops=int(c["pit_stops"]),  # type: ignore[arg-type]
                fia_compliant=bool(c["fia_compliant"]),
                fia_waived=bool(c["fia_waived"]),
                is_dnf=bool(c["is_dnf"]),
                dnf_reason=c["dnf_reason"],  # type: ignore[arg-type]
                last_lap_time=float(c["last_lap_time"]),  # type: ignore[arg-type]
                cumulative_time=float(c["cumulative_time"]),  # type: ignore[arg-type]
                gap_to_leader_s=float(gap_s),
                in_pit_lane=bool(c["in_pit_lane"]),
                pit_phase=str(c["pit_phase"]),
                pit_lane_u=float(c["pit_lane_u"]),  # type: ignore[arg-type]
                pit_box_elapsed_s=float(c["pit_box_elapsed_s"]),  # type: ignore[arg-type]
                pit_loss_s=float(c["pit_loss_s"]),  # type: ignore[arg-type]
                pit_target_compound=c["pit_target_compound"],  # type: ignore[arg-type]
                chosen_action=int(c["chosen_action"]),  # type: ignore[arg-type]
                chosen_action_name=str(c["chosen_action_name"]),
                finished=bool(c["finished"]),
                total_race_time=float(c["total_race_time"]),  # type: ignore[arg-type]
                total_reward=float(c["total_reward"]),  # type: ignore[arg-type]
                stint_sequence=str(c["stint_sequence"]),
                pit_laps=c["pit_laps"],  # type: ignore[arg-type]
                forecast_5lap=float(c["forecast_5lap"]),  # type: ignore[arg-type]
                action_probs=c["action_probs"],  # type: ignore[arg-type]
                state_value=c["state_value"],  # type: ignore[arg-type]
                q_values=c["q_values"],  # type: ignore[arg-type]
                max_q=c["max_q"],  # type: ignore[arg-type]
                rule_vector=c["rule_vector"],  # type: ignore[arg-type]
                rule_reason=c["rule_reason"],  # type: ignore[arg-type]
            )
            standings.append(obj)
            by_key[obj.key] = obj

        # Track weather & Race Control state: keep SC/VSC banner active if either
        # the race leader OR PPO is currently executing a neutralized lap.
        leader = standings[0]
        ppo_live = by_key["ppo"]
        lead_lap_0 = int(np.clip(leader.current_lap - 1, 0, self.total_laps - 1))
        ppo_lap_0 = int(np.clip(ppo_live.current_lap - 1, 0, self.total_laps - 1))

        ref_lap_0 = ppo_lap_0
        live_wetness = float(np.clip(self._wetness_sched[ref_lap_0], 0.0, 1.0))
        regime_now = RainRegime(int(self._regime_sched[ref_lap_0]))
        if self.is_finished:
            status_now = TrackStatus.GREEN
            n_left_now = 0
        else:
            st_lead = TrackStatus(int(self._status_sched[lead_lap_0]))
            st_ppo = (
                TrackStatus.GREEN
                if ppo_live.finished
                else TrackStatus(int(self._status_sched[ppo_lap_0]))
            )
            if st_lead != TrackStatus.GREEN:
                status_now = st_lead
                n_left_now = int(self._neutral_left_sched[lead_lap_0])
            elif st_ppo != TrackStatus.GREEN:
                status_now = st_ppo
                n_left_now = int(self._neutral_left_sched[ppo_lap_0])
            else:
                status_now = TrackStatus.GREEN
                n_left_now = 0

        pit_loss_now = (
            11.0
            if status_now == TrackStatus.SC
            else (14.0 if status_now == TrackStatus.VSC else 22.0)
        )
        upcoming_5 = tuple(
            float(self._wetness_sched[min(len(self._wetness_sched) - 1, ref_lap_0 + k)])
            for k in range(1, 6)
        )

        track_state = TrackEnvironmentStateV1(
            climate_name=self._climate_name,
            rain_regime=regime_now,
            track_wetness=live_wetness,
            forecast_5lap=ppo_live.forecast_5lap,
            upcoming_wetness_5=upcoming_5,
            track_status=status_now,
            neutral_laps_left=n_left_now,
            current_pit_loss_s=pit_loss_now,
        )

        winner_obj = min(
            standings,
            key=lambda x: (1 if x.is_dnf else 0, x.total_race_time),
        )
        heur_total = by_key["heuristic"].total_race_time

        max_cont = max(c.continuous_laps for c in standings)
        gap_ppo = self._compute_gap_series_up_to("ppo", max_cont)
        gap_ddqn = self._compute_gap_series_up_to("double_dqn", max_cont)
        active_radio = tuple(
            ev for ev in self._radio_all if ev.sim_time <= self.sim_time + 0.25
        )

        return RaceFrameStateV1(
            seed=self.seed,
            sim_time=self.sim_time,
            max_sim_time=self.max_sim_time,
            leader_lap=leader.current_lap,
            leader_continuous_lap=leader.continuous_laps,
            total_laps=self.total_laps,
            race_finished=self.is_finished,
            track=track_state,
            standings=tuple(standings),
            by_key=by_key,
            winner=winner_obj,
            heuristic_total_time=heur_total,
            lap_wetness_all=tuple(float(x) for x in self._wetness_sched[: self.total_laps]),
            lap_status_all=tuple(int(x) for x in self._status_sched[: self.total_laps]),
            gap_vs_heur_ppo=gap_ppo,
            gap_vs_heur_ddqn=gap_ddqn,
            radio_feed=active_radio,
        )
