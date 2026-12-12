"""Configuration, enums and physical constants for RaceStrategy-v1.

RaceStrategy-v1 extends the academic RaceStrategy-v0 benchmark with three
stochastic F1 phenomena at Interlagos: dynamic weather, Safety Car / Virtual
Safety Car neutralizations and traffic (dirty air).

Everything here is declarative (frozen dataclasses + enums); the physics that
consumes it lives in ``race_v1_dynamics`` and the Gymnasium wrapper lives in
``race_strategy_env_v1`` (Single Responsibility Principle).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum

from src.envs.race_strategy_env import PaceMode, TireProperties


class CompoundV1(IntEnum):
    """Tire compounds available in RaceStrategy-v1 (S/M/H slicks, I, W)."""

    SOFT = 0
    MEDIUM = 1
    HARD = 2
    INTER = 3
    WET = 4


DRY_COMPOUNDS: tuple[CompoundV1, ...] = (
    CompoundV1.SOFT,
    CompoundV1.MEDIUM,
    CompoundV1.HARD,
)
WET_WEATHER_COMPOUNDS: tuple[CompoundV1, ...] = (CompoundV1.INTER, CompoundV1.WET)


class RaceActionV1(IntEnum):
    """Discrete per-lap action space (8 actions)."""

    PUSH = 0
    BALANCED = 1
    CONSERVE = 2
    PIT_SOFT = 3
    PIT_MEDIUM = 4
    PIT_HARD = 5
    PIT_INTER = 6
    PIT_WET = 7


PIT_ACTION_TO_COMPOUND: dict[RaceActionV1, CompoundV1] = {
    RaceActionV1.PIT_SOFT: CompoundV1.SOFT,
    RaceActionV1.PIT_MEDIUM: CompoundV1.MEDIUM,
    RaceActionV1.PIT_HARD: CompoundV1.HARD,
    RaceActionV1.PIT_INTER: CompoundV1.INTER,
    RaceActionV1.PIT_WET: CompoundV1.WET,
}


class TrackStatus(IntEnum):
    """Track neutralization status."""

    GREEN = 0
    VSC = 1
    SC = 2


class RainRegime(IntEnum):
    """Latent rain regimes of the weather Markov chain."""

    CLEAR = 0
    DRIZZLE = 1
    SHOWER = 2
    HEAVY = 3


class Climate(IntEnum):
    """Per-race latent climate selecting the weather transition matrix."""

    DRY = 0
    PASSING_SHOWERS = 1
    RAIN_CLEARING = 2
    WET_DAY = 3


@dataclass(frozen=True)
class WetnessPhysics:
    """Compound-to-wetness physics (all times in seconds)."""

    # Slicks (S/M/H)
    slick_ok_max: float = 0.20  # optimal below this wetness
    slick_limit: float = 0.25  # steep degradation above this wetness
    slick_ramp_penalty: float = 2.0  # penalty reached at slick_limit
    slick_slope: float = 70.0  # extra s/lap per unit wetness above slick_limit
    max_wetness_penalty: float = 40.0

    # Intermediate (I): optimal in [inter_lo, inter_hi]
    inter_lo: float = 0.20
    inter_hi: float = 0.65
    inter_dry_slope: float = 16.0  # s/lap per unit wetness below inter_lo
    inter_wet_slope: float = 45.0  # s/lap per unit wetness above inter_hi
    inter_overheat_wetness: float = 0.10  # overheating below this wetness
    inter_overheat_max_mult: float = 6.0

    # Full wet (W): optimal above wet_lo
    wet_lo: float = 0.65
    wet_slope: float = 25.0  # s/lap per unit wetness below wet_lo
    wet_dry_wear_max_mult: float = 5.0

    # Generic rain slowdown affecting everybody (s per unit wetness)
    rain_slowdown: float = 6.0

    # Spin / crash risk
    slick_risk_ramp: float = 0.01  # between slick_ok_max and slick_limit
    slick_risk_base: float = 0.03  # at slick_limit+
    slick_risk_slope: float = 0.55
    slick_risk_max: float = 0.45
    inter_flood_risk_base: float = 0.02
    inter_flood_risk_slope: float = 0.30
    crash_fraction: float = 0.35  # share of incidents that end the race
    spin_time_loss: float = 12.0
    spin_wear: float = 0.05


@dataclass(frozen=True)
class WeatherConfig:
    """Markov weather process parameters."""

    climate_probs: tuple[float, float, float, float] = (0.30, 0.35, 0.20, 0.15)
    # Per-regime target wetness range entered when the regime begins.
    regime_intensity: tuple[tuple[float, float], ...] = (
        (0.0, 0.0),  # CLEAR
        (0.15, 0.32),  # DRIZZLE
        (0.40, 0.65),  # SHOWER
        (0.75, 1.00),  # HEAVY
    )
    # Row-stochastic regime transition matrices per Climate (per lap).
    transitions: dict[int, tuple[tuple[float, ...], ...]] = field(
        default_factory=lambda: {
            int(Climate.DRY): (
                (1.0, 0.0, 0.0, 0.0),
                (1.0, 0.0, 0.0, 0.0),
                (1.0, 0.0, 0.0, 0.0),
                (1.0, 0.0, 0.0, 0.0),
            ),
            int(Climate.PASSING_SHOWERS): (
                (0.970, 0.010, 0.017, 0.003),
                (0.200, 0.700, 0.090, 0.010),
                (0.100, 0.040, 0.820, 0.040),
                (0.060, 0.000, 0.200, 0.740),
            ),
            int(Climate.RAIN_CLEARING): (
                (0.985, 0.005, 0.009, 0.001),
                (0.250, 0.650, 0.090, 0.010),
                (0.130, 0.030, 0.800, 0.040),
                (0.080, 0.000, 0.200, 0.720),
            ),
            int(Climate.WET_DAY): (
                (0.150, 0.350, 0.400, 0.100),
                (0.050, 0.700, 0.230, 0.020),
                (0.030, 0.050, 0.820, 0.100),
                (0.020, 0.000, 0.150, 0.830),
            ),
        }
    )
    # Initial regime distributions per Climate.
    initial_regime: dict[int, tuple[float, ...]] = field(
        default_factory=lambda: {
            int(Climate.DRY): (1.0, 0.0, 0.0, 0.0),
            int(Climate.PASSING_SHOWERS): (1.0, 0.0, 0.0, 0.0),
            int(Climate.RAIN_CLEARING): (0.0, 0.10, 0.60, 0.30),
            int(Climate.WET_DAY): (0.0, 0.30, 0.55, 0.15),
        }
    )
    # Initial track wetness drawn uniformly in these ranges for each climate.
    initial_wetness: dict[int, tuple[float, float]] = field(
        default_factory=lambda: {
            int(Climate.DRY): (0.0, 0.0),
            int(Climate.PASSING_SHOWERS): (0.0, 0.0),
            int(Climate.RAIN_CLEARING): (0.35, 0.80),
            int(Climate.WET_DAY): (0.20, 0.70),
        }
    )
    intensity_noise_std: float = 0.04
    wetting_rate: float = 0.45  # fraction of the gap to rain intensity closed per lap
    drying_base: float = 0.025  # absolute wetness lost per lap when drying
    drying_prop: float = 0.06  # + proportional drying
    forecast_horizon: int = 5
    forecast_noise_std: float = 0.08


@dataclass(frozen=True)
class SafetyCarConfig:
    """Safety Car / Virtual Safety Car parameters."""

    base_incident_prob: float = 0.009  # per green lap, dry
    wet_incident_prob: float = 0.035  # additional per unit wetness
    sc_share_dry: float = 0.45  # P(SC | incident), dry
    sc_share_wet: float = 0.65  # P(SC | incident), fully wet
    vsc_duration: tuple[int, int] = (1, 2)
    sc_duration: tuple[int, int] = (2, 4)
    cooldown_laps: int = 3
    first_incident_lap: int = 1  # 0-indexed; no neutralization on lap 1

    pit_loss_green: float = 22.0
    pit_loss_vsc: float = 14.0
    pit_loss_sc: float = 11.0

    pace_multiplier_vsc: float = 1.30  # neutralized lap time = base * multiplier
    pace_multiplier_sc: float = 1.45
    wear_multiplier_vsc: float = 0.50
    wear_multiplier_sc: float = 0.35
    fuel_multiplier_vsc: float = 0.70
    fuel_multiplier_sc: float = 0.55
    risk_multiplier: float = 0.10
    lap_noise_multiplier: float = 0.30
    bunched_traffic: float = 0.88  # traffic density while neutralized
    restart_traffic: float = 0.85  # traffic density on the first green lap


@dataclass(frozen=True)
class TrafficConfig:
    """Traffic / dirty-air parameters."""

    threshold: float = 0.5
    max_time_penalty: float = 0.8
    max_wear_multiplier: float = 0.18  # +18% wear at traffic = 1.0
    persistence: float = 0.82
    long_run_mean: float = 0.45
    noise_std: float = 0.07
    pit_rejoin_low: float = 0.15
    pit_rejoin_span: float = 0.70
    initial_low: float = 0.30
    initial_span: float = 0.50


def _default_compounds() -> dict[CompoundV1, TireProperties]:
    return {
        CompoundV1.SOFT: TireProperties(
            name="Soft",
            base_lap_delta=-1.20,
            base_wear_rate=0.035,
            cliff_threshold=0.65,
            cliff_exponent=3.5,
            cliff_max_penalty=8.5,
            linear_wear_penalty=1.8,
        ),
        CompoundV1.MEDIUM: TireProperties(
            name="Medium",
            base_lap_delta=0.00,
            base_wear_rate=0.022,
            cliff_threshold=0.72,
            cliff_exponent=3.5,
            cliff_max_penalty=7.5,
            linear_wear_penalty=1.4,
        ),
        CompoundV1.HARD: TireProperties(
            name="Hard",
            base_lap_delta=1.00,
            base_wear_rate=0.014,
            cliff_threshold=0.80,
            cliff_exponent=3.5,
            cliff_max_penalty=6.5,
            linear_wear_penalty=1.1,
        ),
        CompoundV1.INTER: TireProperties(
            name="Intermediate",
            base_lap_delta=2.00,
            base_wear_rate=0.024,
            cliff_threshold=0.70,
            cliff_exponent=3.5,
            cliff_max_penalty=7.5,
            linear_wear_penalty=1.3,
        ),
        CompoundV1.WET: TireProperties(
            name="Full Wet",
            base_lap_delta=3.00,
            base_wear_rate=0.018,
            cliff_threshold=0.75,
            cliff_exponent=3.5,
            cliff_max_penalty=7.0,
            linear_wear_penalty=1.2,
        ),
    }


@dataclass(frozen=True)
class RaceConfigV1:
    """Frozen configuration of the stochastic Interlagos race (RaceStrategy-v1)."""

    circuit: str = "Interlagos"
    total_laps: int = 50
    base_lap_time: float = 90.0
    initial_fuel: float = 100.0
    fuel_burn_base: float = 1.8
    fuel_time_penalty_per_kg: float = 0.033

    pace_modifiers: dict[PaceMode, tuple[float, float, float]] = field(
        default_factory=lambda: {
            PaceMode.CONSERVE: (0.90, 0.70, 0.90),
            PaceMode.BALANCED: (0.00, 1.00, 1.00),
            PaceMode.PUSH: (-0.90, 1.55, 1.18),
        }
    )
    # Multiplier on the wet-weather incident risk per pace mode.
    pace_risk_multipliers: dict[PaceMode, float] = field(
        default_factory=lambda: {
            PaceMode.CONSERVE: 0.75,
            PaceMode.BALANCED: 1.00,
            PaceMode.PUSH: 1.35,
        }
    )
    compounds: dict[CompoundV1, TireProperties] = field(default_factory=_default_compounds)

    wetness: WetnessPhysics = field(default_factory=WetnessPhysics)
    weather: WeatherConfig = field(default_factory=WeatherConfig)
    safety_car: SafetyCarConfig = field(default_factory=SafetyCarConfig)
    traffic: TrafficConfig = field(default_factory=TrafficConfig)

    lap_noise_std: float = 0.15
    wear_noise_std: float = 0.001
    fuel_noise_std: float = 0.04
    puncture_wear_threshold: float = 1.0
    puncture_time_penalty: float = 60.0

    # Rules and rewards
    mandatory_dry_compound_change: bool = True
    illegal_strategy_penalty: float = 100.0
    finish_bonus: float = 20.0
    dnf_penalty_base: float = 100.0
    dnf_penalty_per_remaining_lap: float = 5.0

    # Opt-in counterfactuals for checkpoint sensitivity. Released v2.0
    # dynamics remain the default for training, replay and the main benchmark.
    enforce_fuel_budget: bool = False
    tyre_credit_after_lap: bool = False

    # Observation normalization constants
    pit_count_norm: float = 5.0
    lap_delta_norm: float = 60.0
    neutral_laps_norm: float = 4.0

    @property
    def obs_dim(self) -> int:
        return 13

    @property
    def n_actions(self) -> int:
        return len(RaceActionV1)


OBSERVATION_FEATURES: tuple[str, ...] = (
    "lap_progress",
    "tire_wear",
    "compound_code",
    "fuel_ratio",
    "pit_stops",
    "last_lap_delta",
    "fia_rule_satisfied",
    "track_wetness",
    "forecast_5lap",
    "is_vsc",
    "is_sc",
    "traffic",
    "neutral_laps_left",
)
