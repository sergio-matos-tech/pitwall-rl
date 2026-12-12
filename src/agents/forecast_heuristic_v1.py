"""Forecast-aware race strategy using only the shared policy observation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from src.envs.race_v1_config import DRY_COMPOUNDS, CompoundV1, RaceActionV1


@dataclass(frozen=True)
class ForecastHeuristicConfig:
    inter_entry: float
    slick_exit: float
    wet_entry: float
    dry_stop_wear: float
    neutral_stop_wear: float


class ForecastAwareHeuristicBot:
    """Use a noisy wetness outlook for crossover timing and pace by stint."""

    def __init__(self, config: ForecastHeuristicConfig) -> None:
        self.config = config

    def reset(self) -> None:
        """The hysteresis is encoded by the current tyre."""

    def act(self, obs: npt.NDArray[np.float32]) -> int:
        cfg = self.config
        remaining = 50 - round(float(obs[0]) * 50)
        wear = float(obs[1])
        compound = CompoundV1(round(float(obs[2]) * (len(CompoundV1) - 1)))
        legal = bool(obs[6] > 0.5)
        wetness, forecast = float(obs[7]), float(obs[8])
        neutral_laps = round(float(obs[12]) * 4)

        if compound == CompoundV1.WET:
            wet = wetness >= 0.51 or forecast >= cfg.wet_entry - 0.08
        else:
            wet = wetness >= 0.80 or (
                wetness >= 0.54 and forecast >= cfg.wet_entry
            )
        if compound in DRY_COMPOUNDS:
            inter = wetness >= 0.25 or forecast >= cfg.inter_entry
        else:
            inter = wetness >= 0.15 or forecast >= cfg.slick_exit
        target = CompoundV1.WET if wet else (
            CompoundV1.INTER if inter else CompoundV1.SOFT
        )
        same_family = compound == target or (
            compound in DRY_COMPOUNDS and target == CompoundV1.SOFT
        )
        if remaining >= 2 and not same_family:
            return self._pit(target, compound, legal)

        dry = compound in DRY_COMPOUNDS
        wear_limit = cfg.dry_stop_wear if dry else 0.75
        if remaining >= 2 and (wear >= 0.90 or (remaining >= 5 and wear >= wear_limit)):
            return self._pit(target, compound, legal)
        # A cheap stop with one lap left in the neutralization avoids using
        # fresh tyres at reduced pace. Worn tyres can justify stopping earlier.
        if remaining >= 8 and neutral_laps and wear >= cfg.neutral_stop_wear:
            if neutral_laps == 1 or wear >= wear_limit - 0.10:
                return self._pit(target, compound, legal)
        if remaining == 2 and dry and not legal:
            return self._pit(target, compound, legal)

        if neutral_laps:
            return RaceActionV1.BALANCED
        if (dry and wetness <= 0.15) or (compound == CompoundV1.INTER and 0.18 <= wetness <= 0.59) or (
            compound == CompoundV1.WET and wetness >= 0.62
        ):
            return RaceActionV1.PUSH
        if (dry and wetness >= 0.25) or (compound == CompoundV1.INTER and wetness > 0.65):
            return RaceActionV1.CONSERVE
        return RaceActionV1.BALANCED

    @staticmethod
    def _pit(target: CompoundV1, current: CompoundV1, legal: bool) -> RaceActionV1:
        if target == CompoundV1.SOFT and current == CompoundV1.SOFT and not legal:
            target = CompoundV1.MEDIUM
        return RaceActionV1(RaceActionV1.PIT_SOFT + int(target))
