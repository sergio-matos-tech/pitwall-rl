"""Race rollouts, policies and regime classification for RaceStrategy-v1."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, Callable, TypedDict

import numpy as np
import numpy.typing as npt

from src.agents.reactive_heuristic_v1 import ReactiveHeuristicBot
from src.envs.race_strategy_env_v1 import RaceStrategyV1Env
from src.envs.race_v1_config import Climate, RaceActionV1, TrackStatus

REGIME_DRY = "dry_green"
REGIME_SC = "safety_car"
REGIME_WET = "wet_mixed"
REGIMES: tuple[str, ...] = (REGIME_DRY, REGIME_SC, REGIME_WET)

WET_LAP_THRESHOLD = 0.20  # wetness at/above which slicks are no longer optimal
MIN_WET_LAPS = 3  # laps above the threshold for a race to count as wet/mixed


class Policy(Protocol):
    """Anything that maps a v1 observation to an action."""

    name: str

    def reset(self, seed: int) -> None: ...

    def act(self, obs: npt.NDArray[np.float32]) -> int: ...


class Bot(Protocol):
    def reset(self) -> None: ...
    def act(self, obs: npt.NDArray[np.float32]) -> int: ...


class GreedyAgent(Protocol):
    def select_action(self, obs: npt.NDArray[np.float32], eval_mode: bool = True) -> int: ...


class LapRecord(TypedDict):
    lap: int
    action: int
    observation: npt.NDArray[np.float32]
    before: dict[str, Any]
    after: dict[str, Any]
    reward: float
    total_reward: float
    inspection: dict[str, Any]


class BotPolicy:
    """Adapter for :class:`ReactiveHeuristicBot`."""

    name = "heuristic"

    def __init__(
        self,
        bot: Bot | None = None,
        name: str = "heuristic",
    ) -> None:
        self.bot = bot if bot is not None else ReactiveHeuristicBot()
        self.name = name

    def reset(self, seed: int) -> None:
        self.bot.reset()

    def act(self, obs: npt.NDArray[np.float32]) -> int:
        return self.bot.act(obs)


class AgentPolicy:
    """Adapter for greedy PPO / DQN agents exposing ``select_action(obs)``."""

    def __init__(self, agent: GreedyAgent, name: str) -> None:
        self.agent = agent
        self.name = name

    def reset(self, seed: int) -> None:
        return None

    def act(self, obs: npt.NDArray[np.float32]) -> int:
        return int(self.agent.select_action(obs, eval_mode=True))


class RandomPolicy:
    """Uniform random policy (seeded per race for reproducibility)."""

    name = "random"

    def __init__(self, n_actions: int = len(RaceActionV1)) -> None:
        self.n_actions = n_actions
        self._rng = np.random.default_rng(0)

    def reset(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed + 10_000)

    def act(self, obs: npt.NDArray[np.float32]) -> int:
        return int(self._rng.integers(0, self.n_actions))


class DryThreeStopPolicy:
    """Fixed dry-green reference: M → S → S → S, push between stops."""

    name = "dry_fixed"

    def reset(self, seed: int) -> None:
        return None

    def act(self, obs: npt.NDArray[np.float32]) -> int:
        lap = round(float(obs[0]) * 50) + 1
        return RaceActionV1.PIT_SOFT if lap in (13, 26, 39) else RaceActionV1.PUSH


@dataclass
class RaceResult:
    """Full outcome and telemetry of one race for one policy."""

    policy: str
    seed: int
    total_reward: float
    race_time: float
    laps: int
    dnf: bool
    dnf_reason: str | None
    fia_ok: bool
    fia_waived: bool
    pit_stops: int
    pit_calls: list[tuple[int, str, str]]  # (lap, status, compound fitted)
    stints: str
    # Race context (identical for every policy on the same seed)
    climate: str
    regime: str
    wet_laps: int
    max_wetness: float
    neutral_laps: int
    rain_onset_lap: int | None
    dry_out_lap: int | None
    neutral_windows: list[tuple[int, int, str]]
    laps_log: list[dict[str, Any]] = field(default_factory=list)
    telemetry: list[LapRecord] = field(default_factory=list)
    fuel_at_finish: float | None = None
    tyres_run: list[str] = field(default_factory=list)


def classify_regime(wetness: npt.NDArray[np.float64], status: npt.NDArray[np.int64], n_laps: int) -> str:
    """Priority: wet/mixed > safety car > dry green."""
    wet_laps = int((wetness[:n_laps] >= WET_LAP_THRESHOLD).sum())
    if wet_laps >= MIN_WET_LAPS:
        return REGIME_WET
    if int((status[:n_laps] != TrackStatus.GREEN).sum()) > 0:
        return REGIME_SC
    return REGIME_DRY


def race_context(env: RaceStrategyV1Env) -> dict[str, Any]:
    """Descriptors of the current race's exogenous schedule (1-indexed laps)."""
    sched = env.schedule
    n = env.config.total_laps
    wet = sched.wetness[:n]
    status = sched.status[:n]

    onset = next((i + 1 for i in range(n) if wet[i] >= 0.25), None)
    dry_out = None
    if onset is not None:
        peak_idx = int(np.argmax(wet))
        dry_out = next((i + 1 for i in range(max(peak_idx, onset - 1), n) if wet[i] < 0.15), None)

    windows: list[tuple[int, int, str]] = []
    i = 0
    while i < n:
        if status[i] != TrackStatus.GREEN:
            j = i
            while j + 1 < n and status[j + 1] == status[i]:
                j += 1
            windows.append((i + 1, j + 1, TrackStatus(int(status[i])).name))
            i = j + 1
        else:
            i += 1
    return {
        "climate": Climate(sched.climate).name,
        "regime": classify_regime(sched.wetness, sched.status, n),
        "wet_laps": int((wet >= WET_LAP_THRESHOLD).sum()),
        "max_wetness": float(wet.max()),
        "neutral_laps": int((status != TrackStatus.GREEN).sum()),
        "rain_onset_lap": onset,
        "dry_out_lap": dry_out,
        "neutral_windows": windows,
    }


def run_race(
    env: RaceStrategyV1Env,
    policy: Policy,
    seed: int,
    options: dict[str, Any] | None = None,
    keep_log: bool = True,
    inspect: Callable[[npt.NDArray[np.float32], int], dict[str, Any]] | None = None,
) -> RaceResult:
    """Run one full race with ``policy`` on ``seed``."""
    obs, info = env.reset(seed=seed, options=options)
    policy.reset(seed)
    ctx = race_context(env)

    total = 0.0
    done = False
    pit_calls: list[tuple[int, str, str]] = []
    stints = [info["current_compound"][0]]
    log: list[dict[str, Any]] = []
    telemetry: list[LapRecord] = []
    while not done:
        lap = info["current_lap"] + 1
        action = policy.act(obs)
        inspection = inspect(obs, action) if inspect is not None else {}
        before = info
        observation = obs.copy() if keep_log else None
        compound_before = info["current_compound"]
        obs, reward, terminated, truncated, info = env.step(action)
        total += float(reward)
        done = bool(terminated or truncated)
        if info["is_pit_stop"]:
            pit_calls.append((lap, info["lap_status"], info["current_compound"]))
            stints.append(info["current_compound"][0])
        if keep_log:
            assert observation is not None
            telemetry.append(LapRecord(
                lap=lap, action=action, observation=observation, before=before,
                after=info, reward=float(reward), total_reward=total, inspection=inspection,
            ))
            record = telemetry[-1]
            pre = {
                "wetness": float(record["observation"][7]),
                "forecast": float(record["observation"][8]),
                "traffic": float(record["observation"][11]),
                "wear": float(record["observation"][1]),
            }
            log.append(
                {
                    "lap": lap,
                    "action": RaceActionV1(action).name,
                    "compound": compound_before,
                    "status": info["lap_status"],
                    "lap_time": float(info["lap_time"]),
                    "cum_time": float(info["cumulative_time"]),
                    "reward": float(reward),
                    "is_spin": bool(info["is_spin"]),
                    "pit_loss": float(info["pit_loss"]),
                    "pace_mode": info["pace_mode"],
                    "tyre_used": info["tyre_used"],
                    "fuel_kg": info["fuel_kg"],
                    "incident_draw": info["incident_draw"],
                    "crash_threshold": info["crash_threshold"],
                    **pre,
                }
            )

    dnf = bool(info["is_dnf"])
    return RaceResult(
        policy=policy.name,
        seed=seed,
        total_reward=total,
        race_time=float(info["cumulative_time"]),
        laps=int(info["current_lap"]),
        dnf=dnf,
        dnf_reason=info["dnf_reason"],
        fia_ok=bool(info["valid_strategy"]) and not dnf,
        fia_waived=bool(info["fia_waived_by_wet_tire"]),
        pit_stops=int(info["pit_stops_count"]),
        pit_calls=pit_calls,
        stints="->".join(stints),
        laps_log=log,
        telemetry=telemetry,
        fuel_at_finish=info["fuel_at_finish"],
        tyres_run=info["tyres_run"],
        **ctx,
    )


def run_many(
    env: RaceStrategyV1Env,
    policy: Policy,
    seeds: list[int] | tuple[int, ...],
    keep_log: bool = False,
) -> list[RaceResult]:
    return [run_race(env, policy, int(s), keep_log=keep_log) for s in seeds]


def mean_return(results: list[RaceResult]) -> float:
    return float(np.mean([r.total_reward for r in results]))
