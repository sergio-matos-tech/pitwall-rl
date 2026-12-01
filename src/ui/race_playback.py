"""Synchronized 3-Competitor Race Playback Engine for Pit Wall UI (Pygame-decoupled).

Pre-executes deterministic rollouts of all 3 live competitors on the same seed (42..61):
  1. PPO (Actor-Critic On-Policy) -> collects action_probs pi(a|s) and state_value V(s)
  2. Double-DQN (Off-Policy Decoupled) -> collects q_values Q(s,a) and max_q
  3. Heurística 1-Stop (Domain Expert Baseline) -> collects rule_vector and rule_tag

Provides continuous-time physical interpolation so faster policies visibly open
gaps on the Interlagos circuit and trade track position during pit stop windows.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch

from src.agents.dqn_agent import DQNAgent, DQNConfig
from src.agents.ppo_agent import PPOAgent, PPOConfig
from src.envs.race_strategy_env import RaceAction, RaceStrategyEnv, TireCompound

AVAILABLE_SEEDS: tuple[int, ...] = tuple(42 + i for i in range(20))

COMPETITOR_SPECS: tuple[tuple[str, str, str], ...] = (
    ("ppo", "PPO", "PPO"),
    ("double_dqn", "Double-DQN", "D-DQN"),
    ("heuristic", "Heurística", "HEU"),
)


@dataclass(frozen=True)
class LapTelemetry:
    """Complete single-lap telemetry record for one competitor."""

    lap: int  # 1..50
    action: int  # RaceAction int (0..5)
    action_name: str
    stint_compound: TireCompound
    post_compound: TireCompound
    wear_start: float
    wear_stint_end: float
    wear_post: float
    cliff_threshold: float
    lap_time: float
    start_cum_time: float
    end_cum_time: float
    reward: float
    cum_reward: float
    pit_stops_after: int
    fia_ok_after: bool
    is_pit_stop: bool
    is_puncture: bool
    action_probs: tuple[float, ...] | None = None  # Indexed by RaceAction 0..5
    state_value: float | None = None
    q_values: tuple[float, ...] | None = None      # Indexed by RaceAction 0..5
    max_q: float | None = None
    rule_vector: tuple[float, ...] | None = None   # Binary 6-tuple for Heuristic
    rule_tag: str | None = None                    # Active branch tag ('V1-24', 'V==25', etc.)


@dataclass(frozen=True)
class CompetitorLiveState:
    """Interpolated live state of a single car at continuous race clock `sim_time`."""

    key: str                  # 'ppo', 'double_dqn', 'heuristic'
    display_name: str         # 'PPO', 'Double-DQN', 'Heurística'
    short_tag: str            # 'PPO', 'D-DQN', 'HEU'
    position: int             # 1..3
    current_lap: int          # 1..50
    lap_progress: float       # [0.0, 1.0] continuous progress within current_lap
    continuous_laps: float    # [0.0, 50.0] total distance covered
    active_compound: TireCompound
    cliff_threshold: float
    live_wear: float          # [0.0, 1.0] interpolated tire wear
    pit_stops: int
    fia_compliant: bool
    is_dnf: bool
    last_lap_time: float
    cumulative_time: float
    gap_to_leader_s: float
    in_pit_lane: bool
    pit_target_compound: TireCompound | None
    chosen_action: int
    chosen_action_name: str
    finished: bool
    total_race_time: float
    total_reward: float
    stint_sequence: str
    pit_laps: tuple[int, ...]
    action_probs: tuple[float, ...] | None = None
    state_value: float | None = None
    q_values: tuple[float, ...] | None = None
    max_q: float | None = None
    rule_vector: tuple[float, ...] | None = None
    rule_tag: str | None = None


@dataclass(frozen=True)
class RaceFrameState:
    """Complete synchronized 3-car frame snapshot consumed by the Pit Wall UI."""

    seed: int
    sim_time: float
    max_sim_time: float
    leader_lap: int
    total_laps: int
    race_finished: bool
    standings: tuple[CompetitorLiveState, ...]  # Ordered P1..P3
    by_key: dict[str, CompetitorLiveState]
    winner: CompetitorLiveState
    heuristic_total_time: float


def _heuristic_rule(lap_1idx: int) -> tuple[int, tuple[float, ...], str]:
    """Evaluate 1-Stop Heuristic rule, returning (action, binary_rule_vector, rule_tag)."""
    if lap_1idx == 25:
        action = int(RaceAction.PIT_HARD)
        tag = "V==25"
    elif lap_1idx >= 45:
        action = int(RaceAction.PUSH)
        tag = "V>=45"
    elif lap_1idx < 25:
        action = int(RaceAction.BALANCED)
        tag = "V1-24"
    else:
        action = int(RaceAction.BALANCED)
        tag = "V26-44"
    rule_vec = tuple(1.0 if idx == action else 0.0 for idx in range(len(RaceAction)))
    return action, rule_vec, tag


def _heuristic_action(lap_1idx: int) -> int:
    """Standard 1-Stop Heuristic Strategy (Medium -> Hard at Lap 25, Push Laps 45-50)."""
    action, _, _ = _heuristic_rule(lap_1idx)
    return action


class RacePlayback:
    """Continuous-time playback controller for PPO, Double-DQN, and Heuristic."""

    # At 1x speed, ~90s real lap plays in ~1.65s (~55 sim seconds per real second)
    BASE_SIM_RATE: float = 55.0

    def __init__(
        self,
        ppo_checkpoint: str | Path,
        dqn_checkpoint: str | Path,
        seed: int = 42,
        device: str = "cpu",
    ) -> None:
        """Load PPO and Double-DQN checkpoints and initialize 3-car race telemetry."""
        self.ppo_path = Path(ppo_checkpoint)
        self.dqn_path = Path(dqn_checkpoint)
        if not self.ppo_path.exists():
            raise FileNotFoundError(f"PPO checkpoint not found: {self.ppo_path}")
        if not self.dqn_path.exists():
            raise FileNotFoundError(f"Double-DQN checkpoint not found: {self.dqn_path}")

        self.ppo_agent = PPOAgent(config=PPOConfig(), seed=42, device=device)
        self.ppo_meta = self.ppo_agent.load(self.ppo_path)

        self.double_dqn_agent = DQNAgent(config=DQNConfig(), seed=42, device=device)
        self.double_dqn_meta = self.double_dqn_agent.load(self.dqn_path)

        self.seed: int = int(seed)
        self.total_laps: int = 50
        self.sim_time: float = 0.0
        self.max_sim_time: float = 0.0

        self._traces: dict[str, list[LapTelemetry]] = {}
        self._stints: dict[str, str] = {}
        self._pit_laps: dict[str, tuple[int, ...]] = {}
        self.reset(seed=self.seed)

    def _simulate_competitor(
        self, key: str, seed: int
    ) -> tuple[list[LapTelemetry], str, tuple[int, ...]]:
        """Run one deterministic 50-lap episode and capture rich per-lap telemetry."""
        env = RaceStrategyEnv()
        obs, info = env.reset(
            seed=seed,
            options={"starting_compound": TireCompound.MEDIUM},
        )
        self.total_laps = int(env.config.total_laps)

        records: list[LapTelemetry] = []
        stint_letters: list[str] = [info["current_compound"][0]]
        pit_laps: list[int] = []
        cum_reward = 0.0
        done = False
        lap_idx = 0

        while not done:
            lap_1idx = lap_idx + 1
            comp_before = TireCompound[info["current_compound"]]
            wear_before = float(info["tire_wear"])
            start_cum_t = float(info["cumulative_time"])

            probs_tuple: tuple[float, ...] | None = None
            val_est: float | None = None
            q_tuple: tuple[float, ...] | None = None
            max_q_val: float | None = None
            rule_vec: tuple[float, ...] | None = None
            rule_lbl: str | None = None

            if key == "ppo":
                action, _, val_est, probs_np = self.ppo_agent.act(obs, deterministic=True)
                probs_tuple = tuple(float(x) for x in probs_np)
            elif key == "double_dqn":
                state_t = torch.as_tensor(
                    obs, dtype=torch.float32, device=self.double_dqn_agent.device
                ).unsqueeze(0)
                with torch.no_grad():
                    q_vals = self.double_dqn_agent.online_net(state_t).squeeze(0).cpu().numpy()
                action = int(np.argmax(q_vals))
                q_tuple = tuple(float(x) for x in q_vals)
                max_q_val = float(np.max(q_vals))
            elif key == "heuristic":
                action, rule_vec, rule_lbl = _heuristic_rule(lap_1idx)
            else:
                raise ValueError(f"Unknown competitor key: {key}")

            act_enum = RaceAction(action)
            is_pit = act_enum in (
                RaceAction.PIT_SOFT,
                RaceAction.PIT_MEDIUM,
                RaceAction.PIT_HARD,
            )
            comp_props = env.config.compounds[comp_before]
            pace_mult = (
                1.55
                if act_enum == RaceAction.PUSH
                else (0.70 if act_enum == RaceAction.CONSERVE else 1.00)
            )
            wear_end_est = float(
                np.clip(
                    wear_before
                    + comp_props.base_wear_rate * pace_mult * (1.0 + 0.5 * (wear_before**2)),
                    0.0,
                    1.0,
                )
            )

            next_obs, reward, terminated, truncated, step_info = env.step(action)
            cum_reward += float(reward)
            done = bool(terminated or truncated)

            post_comp = TireCompound[step_info["current_compound"]]
            if step_info["is_pit_stop"]:
                stint_letters.append(post_comp.name[0])
                pit_laps.append(lap_1idx)

            records.append(
                LapTelemetry(
                    lap=lap_1idx,
                    action=action,
                    action_name=act_enum.name,
                    stint_compound=comp_before,
                    post_compound=post_comp,
                    wear_start=wear_before,
                    wear_stint_end=wear_end_est if is_pit else float(step_info["tire_wear"]),
                    wear_post=float(step_info["tire_wear"]),
                    cliff_threshold=float(comp_props.cliff_threshold),
                    lap_time=float(step_info["lap_time"]),
                    start_cum_time=start_cum_t,
                    end_cum_time=float(step_info["cumulative_time"]),
                    reward=float(reward),
                    cum_reward=cum_reward,
                    pit_stops_after=int(step_info["pit_stops_count"]),
                    fia_ok_after=bool(step_info["valid_strategy"]) and not bool(step_info["is_puncture"]),
                    is_pit_stop=bool(step_info["is_pit_stop"]),
                    is_puncture=bool(step_info["is_puncture"]),
                    action_probs=probs_tuple,
                    state_value=val_est,
                    q_values=q_tuple,
                    max_q=max_q_val,
                    rule_vector=rule_vec,
                    rule_tag=rule_lbl,
                )
            )

            obs = next_obs
            info = step_info
            lap_idx += 1

        return records, " -> ".join(stint_letters), tuple(pit_laps)

    def reset(self, seed: int | None = None) -> RaceFrameState:
        """Re-simulate synchronized rollouts for all 3 competitors and reset race clock."""
        if seed is not None:
            self.seed = int(seed)

        self._traces.clear()
        self._stints.clear()
        self._pit_laps.clear()

        for key, _, _ in COMPETITOR_SPECS:
            recs, stint_str, p_laps = self._simulate_competitor(key, self.seed)
            self._traces[key] = recs
            self._stints[key] = stint_str
            self._pit_laps[key] = p_laps

        self.sim_time = 0.0
        self.max_sim_time = max(
            recs[-1].end_cum_time for recs in self._traces.values()
        )
        return self.get_frame_state()

    def cycle_seed(self) -> RaceFrameState:
        """Advance to the next evaluation seed in 42..61 and restart playback."""
        if self.seed in AVAILABLE_SEEDS:
            idx = (AVAILABLE_SEEDS.index(self.seed) + 1) % len(AVAILABLE_SEEDS)
            next_s = AVAILABLE_SEEDS[idx]
        else:
            next_s = AVAILABLE_SEEDS[0]
        return self.reset(seed=next_s)

    @property
    def is_finished(self) -> bool:
        """Return True when all 3 competitors have completed the race."""
        return self.sim_time >= self.max_sim_time - 1e-6

    def advance(self, dt_seconds: float, speed_mult: float = 1.0) -> RaceFrameState:
        """Advance continuous race clock by `dt_seconds * BASE_SIM_RATE * speed_mult`."""
        if dt_seconds > 0.0 and not self.is_finished:
            delta_sim = float(dt_seconds) * self.BASE_SIM_RATE * float(speed_mult)
            self.sim_time = min(self.max_sim_time, self.sim_time + delta_sim)
        return self.get_frame_state()

    def step_one_lap(self) -> RaceFrameState:
        """Jump `sim_time` cleanly to the end of the race leader's current lap."""
        if self.is_finished:
            return self.get_frame_state()

        snap = self.get_frame_state()
        leader = snap.standings[0]
        leader_recs = self._traces[leader.key]
        target_idx = min(len(leader_recs) - 1, leader.current_lap - 1)
        target_time = leader_recs[target_idx].end_cum_time
        if target_time <= self.sim_time + 1e-4 and target_idx + 1 < len(leader_recs):
            target_time = leader_recs[target_idx + 1].end_cum_time
        elif target_idx == len(leader_recs) - 1 and target_time <= self.sim_time + 1e-4:
            target_time = self.max_sim_time

        self.sim_time = min(self.max_sim_time, target_time + 1e-3)
        return self.get_frame_state()

    def seek_to_lap(self, lap_1idx: int, lap_fraction: float = 0.5) -> RaceFrameState:
        """Seek directly to a specific PPO lap and fraction (useful for previews/tests)."""
        ppo_recs = self._traces["ppo"]
        idx = int(np.clip(lap_1idx - 1, 0, len(ppo_recs) - 1))
        rec = ppo_recs[idx]
        frac = float(np.clip(lap_fraction, 0.0, 1.0))
        self.sim_time = rec.start_cum_time + frac * rec.lap_time
        return self.get_frame_state()

    def _interpolate_car(
        self,
        key: str,
        display_name: str,
        short_tag: str,
    ) -> dict[str, object]:
        """Interpolate exact continuous position and telemetry of `key` at `self.sim_time`."""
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
                "cliff_threshold": self._cliff_for(last.post_compound),
                "live_wear": last.wear_post,
                "pit_stops": last.pit_stops_after,
                "fia_compliant": last.fia_ok_after,
                "is_dnf": last.is_puncture,
                "last_lap_time": last.lap_time,
                "cumulative_time": total_race_time,
                "in_pit_lane": False,
                "pit_target_compound": None,
                "chosen_action": last.action,
                "chosen_action_name": last.action_name,
                "finished": True,
                "total_race_time": total_race_time,
                "total_reward": total_reward,
                "stint_sequence": self._stints[key],
                "pit_laps": self._pit_laps[key],
                "action_probs": last.action_probs,
                "state_value": last.state_value,
                "q_values": last.q_values,
                "max_q": last.max_q,
                "rule_vector": last.rule_vector,
                "rule_tag": last.rule_tag,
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

        in_pit_lane = rec.is_pit_stop and u >= 0.76
        pit_switched = rec.is_pit_stop and u >= 0.90

        if pit_switched:
            active_comp = rec.post_compound
            cliff = self._cliff_for(active_comp)
            live_wear = 0.0
            pits_now = rec.pit_stops_after
            fia_now = rec.fia_ok_after
        else:
            active_comp = rec.stint_compound
            cliff = rec.cliff_threshold
            live_wear = rec.wear_start + u * (rec.wear_stint_end - rec.wear_start)
            pits_now = prev_rec.pit_stops_after if prev_rec is not None else 0
            fia_now = prev_rec.fia_ok_after if prev_rec is not None else False

        last_lap_t = prev_rec.lap_time if prev_rec is not None else 90.0

        return {
            "key": key,
            "display_name": display_name,
            "short_tag": short_tag,
            "current_lap": rec.lap,
            "lap_progress": u,
            "continuous_laps": cont_laps,
            "active_compound": active_comp,
            "cliff_threshold": cliff,
            "live_wear": float(np.clip(live_wear, 0.0, 1.0)),
            "pit_stops": pits_now,
            "fia_compliant": fia_now,
            "is_dnf": False,
            "last_lap_time": last_lap_t,
            "cumulative_time": self.sim_time,
            "in_pit_lane": in_pit_lane,
            "pit_target_compound": rec.post_compound if rec.is_pit_stop else None,
            "chosen_action": rec.action,
            "chosen_action_name": rec.action_name,
            "finished": False,
            "total_race_time": total_race_time,
            "total_reward": total_reward,
            "stint_sequence": self._stints[key],
            "pit_laps": self._pit_laps[key],
            "action_probs": rec.action_probs,
            "state_value": rec.state_value,
            "q_values": rec.q_values,
            "max_q": rec.max_q,
            "rule_vector": rec.rule_vector,
            "rule_tag": rec.rule_tag,
        }

    @staticmethod
    def _cliff_for(compound: TireCompound) -> float:
        """Return nominal Tire Cliff threshold for a compound."""
        if compound == TireCompound.SOFT:
            return 0.65
        if compound == TireCompound.MEDIUM:
            return 0.72
        return 0.80

    def get_frame_state(self) -> RaceFrameState:
        """Compute full synchronized 3-car `RaceFrameState` for the current `sim_time`."""
        raw_cars = [
            self._interpolate_car(k, name, tag) for k, name, tag in COMPETITOR_SPECS
        ]

        # Sort standings: finished cars rank by lowest total_race_time,
        # active cars rank by highest continuous_laps!
        def _rank_key(c: dict[str, object]) -> tuple[int, float]:
            if bool(c["finished"]):
                return (1, -float(c["total_race_time"]))  # type: ignore[arg-type]
            return (0, float(c["continuous_laps"]))       # type: ignore[arg-type]

        raw_cars.sort(key=_rank_key, reverse=True)

        leader_raw = raw_cars[0]
        leader_dist = float(leader_raw["continuous_laps"])     # type: ignore[arg-type]
        leader_total_t = float(leader_raw["total_race_time"])  # type: ignore[arg-type]

        standings_list: list[CompetitorLiveState] = []
        by_key: dict[str, CompetitorLiveState] = {}

        for idx, c in enumerate(raw_cars):
            if idx == 0:
                gap_s = 0.0
            elif bool(c["finished"]) and bool(leader_raw["finished"]):
                gap_s = float(c["total_race_time"]) - leader_total_t  # type: ignore[arg-type]
            else:
                dist_diff = max(0.0, leader_dist - float(c["continuous_laps"]))  # type: ignore[arg-type]
                avg_pace = 91.5
                gap_s = dist_diff * avg_pace
                if bool(leader_raw["finished"]) and not bool(c["finished"]):
                    exact_final_gap = float(c["total_race_time"]) - leader_total_t  # type: ignore[arg-type]
                    gap_s = max(gap_s, min(exact_final_gap, self.sim_time - leader_total_t))

            state_obj = CompetitorLiveState(
                key=str(c["key"]),
                display_name=str(c["display_name"]),
                short_tag=str(c["short_tag"]),
                position=idx + 1,
                current_lap=int(c["current_lap"]),                  # type: ignore[arg-type]
                lap_progress=float(c["lap_progress"]),              # type: ignore[arg-type]
                continuous_laps=float(c["continuous_laps"]),        # type: ignore[arg-type]
                active_compound=c["active_compound"],               # type: ignore[arg-type]
                cliff_threshold=float(c["cliff_threshold"]),        # type: ignore[arg-type]
                live_wear=float(c["live_wear"]),                    # type: ignore[arg-type]
                pit_stops=int(c["pit_stops"]),                      # type: ignore[arg-type]
                fia_compliant=bool(c["fia_compliant"]),
                is_dnf=bool(c["is_dnf"]),
                last_lap_time=float(c["last_lap_time"]),            # type: ignore[arg-type]
                cumulative_time=float(c["cumulative_time"]),        # type: ignore[arg-type]
                gap_to_leader_s=float(gap_s),
                in_pit_lane=bool(c["in_pit_lane"]),
                pit_target_compound=c["pit_target_compound"],       # type: ignore[arg-type]
                chosen_action=int(c["chosen_action"]),              # type: ignore[arg-type]
                chosen_action_name=str(c["chosen_action_name"]),
                finished=bool(c["finished"]),
                total_race_time=float(c["total_race_time"]),        # type: ignore[arg-type]
                total_reward=float(c["total_reward"]),              # type: ignore[arg-type]
                stint_sequence=str(c["stint_sequence"]),
                pit_laps=c["pit_laps"],                             # type: ignore[arg-type]
                action_probs=c["action_probs"],                     # type: ignore[arg-type]
                state_value=c["state_value"],                       # type: ignore[arg-type]
                q_values=c["q_values"],                             # type: ignore[arg-type]
                max_q=c["max_q"],                                   # type: ignore[arg-type]
                rule_vector=c["rule_vector"],                       # type: ignore[arg-type]
                rule_tag=c["rule_tag"],                             # type: ignore[arg-type]
            )
            standings_list.append(state_obj)
            by_key[state_obj.key] = state_obj

        winner_obj = min(standings_list, key=lambda x: x.total_race_time)
        heur_total = by_key["heuristic"].total_race_time

        return RaceFrameState(
            seed=self.seed,
            sim_time=self.sim_time,
            max_sim_time=self.max_sim_time,
            leader_lap=standings_list[0].current_lap,
            total_laps=self.total_laps,
            race_finished=self.is_finished,
            standings=tuple(standings_list),
            by_key=by_key,
            winner=winner_obj,
            heuristic_total_time=heur_total,
        )
