"""Rule-based baselines for RaceStrategy-v1.

``ReactiveHeuristicBot`` is the fair benchmark: unlike the v0 dry-only
heuristic it reacts to rain and to Safety Cars, but only to what is *currently*
observable (no forecast, no lookahead). It consumes the normalized observation
vector, so it can be dropped in anywhere an agent policy is expected.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from src.envs.race_v1_config import DRY_COMPOUNDS, CompoundV1, RaceActionV1

_COMPOUND_TO_PIT: dict[CompoundV1, RaceActionV1] = {
    CompoundV1.SOFT: RaceActionV1.PIT_SOFT,
    CompoundV1.MEDIUM: RaceActionV1.PIT_MEDIUM,
    CompoundV1.HARD: RaceActionV1.PIT_HARD,
    CompoundV1.INTER: RaceActionV1.PIT_INTER,
    CompoundV1.WET: RaceActionV1.PIT_WET,
}


@dataclass(frozen=True)
class ReactiveHeuristicConfig:
    """Thresholds of the reactive heuristic."""

    total_laps: int = 50
    inter_on: float = 0.25  # box for INTER at/above this wetness
    wet_on: float = 0.65  # box for WET at/above this wetness
    slick_back: float = 0.15  # back to slicks below this wetness
    wet_to_inter: float = 0.45  # hysteresis: leave WET below this wetness
    neutral_pit_wear: float = 0.45  # opportunistic SC/VSC stop above this wear
    neutral_pit_min_remaining: int = 8
    planned_stop_lap: int = 25  # dry 1-stop M -> H
    emergency_wear: float = 0.85
    stop_wear_dry: tuple[float, float, float] = (0.60, 0.68, 0.76)  # S, M, H
    stop_wear_wet_family: float = 0.70
    min_remaining_for_stop: int = 4
    min_remaining_for_change: int = 2
    push_last_laps: int = 5
    push_max_wear: float = 0.80


class ReactiveHeuristicBot:
    """Reactive strategy bot: weather-aware, SC-aware, forecast-blind."""

    def __init__(self, config: ReactiveHeuristicConfig | None = None) -> None:
        self.config = config or ReactiveHeuristicConfig()
        self._dry_used: set[CompoundV1] = set()
        self.last_reason: str = ""

    def reset(self) -> None:
        """Clear per-race memory (dry compounds already used)."""
        self._dry_used = set()
        self.last_reason = ""

    # ------------------------------------------------------------------ #
    def act(self, obs: npt.NDArray[np.float32]) -> int:
        """Return the action for a v1 observation."""
        cfg = self.config
        lap = int(round(float(obs[0]) * cfg.total_laps))
        wear = float(obs[1])
        compound = CompoundV1(int(round(float(obs[2]) * (len(CompoundV1) - 1))))
        wetness = float(obs[7])
        neutral = bool(obs[9] > 0.5 or obs[10] > 0.5)
        remaining = cfg.total_laps - lap

        if lap == 0:
            self._dry_used = set()
        if compound in DRY_COMPOUNDS:
            self._dry_used.add(compound)
        fia_ok = bool(obs[6] > 0.5)

        # 1) Weather: the tire family dictated by the CURRENT wetness.
        wanted = self._wanted_family(compound, wetness)
        current_family = self._family(compound)
        if wanted != current_family and remaining >= cfg.min_remaining_for_change:
            self.last_reason = f"wetness {wetness:.2f}: switch {current_family}->{wanted}"
            return int(self._pit_for_family(wanted, remaining, fia_ok))

        # 2) Tire life
        if remaining >= 1 and wear >= cfg.emergency_wear:
            self.last_reason = f"emergency wear {wear:.2f}"
            return int(self._pit_for_family(current_family, remaining, fia_ok))

        if remaining >= cfg.min_remaining_for_stop:
            limit = self._stop_wear(compound)
            if wear >= limit:
                self.last_reason = f"wear {wear:.2f} >= {limit:.2f}"
                return int(self._pit_for_family(current_family, remaining, fia_ok))

        # 3) Opportunistic cheap stop under SC / VSC
        if (
            neutral
            and wear > cfg.neutral_pit_wear
            and remaining >= cfg.neutral_pit_min_remaining
        ):
            self.last_reason = f"neutralization stop (wear {wear:.2f})"
            return int(self._pit_for_family(current_family, remaining, fia_ok))

        # 4) Planned dry stop to satisfy the FIA two-compound rule
        if (
            current_family == "dry"
            and not fia_ok
            and lap >= cfg.planned_stop_lap
            and remaining >= 2
        ):
            self.last_reason = "planned dry stop (FIA)"
            return int(self._pit_for_family("dry", remaining, fia_ok))

        # 5) Pace
        if (
            current_family == "dry"
            and wetness < 0.15
            and remaining <= cfg.push_last_laps
            and wear <= cfg.push_max_wear
        ):
            self.last_reason = "push to the flag"
            return int(RaceActionV1.PUSH)
        self.last_reason = "stay out"
        return int(RaceActionV1.BALANCED)

    # ------------------------------------------------------------------ #
    @staticmethod
    def _family(compound: CompoundV1) -> str:
        if compound in DRY_COMPOUNDS:
            return "dry"
        return "inter" if compound == CompoundV1.INTER else "wet"

    def _wanted_family(self, compound: CompoundV1, wetness: float) -> str:
        cfg = self.config
        if wetness >= cfg.wet_on:
            return "wet"
        if compound == CompoundV1.WET and wetness >= cfg.wet_to_inter:
            return "wet"
        if wetness >= cfg.inter_on:
            return "inter"
        if compound in (CompoundV1.INTER, CompoundV1.WET) and wetness >= cfg.slick_back:
            return "inter"
        return "dry"

    def _stop_wear(self, compound: CompoundV1) -> float:
        cfg = self.config
        if compound in DRY_COMPOUNDS:
            return cfg.stop_wear_dry[int(compound)]
        return cfg.stop_wear_wet_family

    def _pit_for_family(self, family: str, remaining: int, fia_ok: bool) -> RaceActionV1:
        if family == "wet":
            return RaceActionV1.PIT_WET
        if family == "inter":
            return RaceActionV1.PIT_INTER
        # Dry compound by remaining distance, respecting the FIA rule if still open.
        if remaining <= 12:
            preferred = [CompoundV1.SOFT, CompoundV1.MEDIUM, CompoundV1.HARD]
        elif remaining <= 28:
            preferred = [CompoundV1.MEDIUM, CompoundV1.HARD, CompoundV1.SOFT]
        else:
            preferred = [CompoundV1.HARD, CompoundV1.MEDIUM, CompoundV1.SOFT]
        if not fia_ok:
            unused = [c for c in preferred if c not in self._dry_used]
            if unused:
                return _COMPOUND_TO_PIT[unused[0]]
        return _COMPOUND_TO_PIT[preferred[0]]
