"""50-seed stochastic benchmark and highlight-seed discovery for RaceStrategy-v1."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.evaluation.race_runner_v1 import (
    REGIME_DRY,
    REGIME_SC,
    REGIME_WET,
    RaceResult,
)

REGIME_LABELS = {
    "overall": "Overall (all seeds)",
    REGIME_DRY: "Dry Green",
    REGIME_SC: "Safety Car (dry)",
    REGIME_WET: "Wet / Mixed",
}
POLICY_ORDER = ("ppo", "ddqn", "forecast", "heuristic", "dry_fixed", "random")
POLICY_LABELS = {
    "ppo": "PPO-Clip + GAE",
    "ddqn": "Double-DQN",
    "heuristic": "ReactiveHeuristicBot",
    "forecast": "ForecastAwareHeuristicBot",
    "dry_fixed": "Dry fixed three-stop",
    "random": "Random",
}


def subset_seeds(
    results: dict[str, list[RaceResult]], regime: str, reference: str = "heuristic"
) -> list[int]:
    ref = results[reference]
    return [r.seed for r in ref if regime == "overall" or r.regime == regime]


def paired_deltas(
    policy: list[RaceResult], reference: list[RaceResult]
) -> list[tuple[int, float]]:
    """Seed-paired seconds saved, restricted to joint finishers."""
    by_seed = {race.seed: race for race in reference if not race.dnf}
    return [
        (race.seed, by_seed[race.seed].race_time - race.race_time)
        for race in policy
        if not race.dnf and race.seed in by_seed
    ]


def paired_summary(pairs: list[tuple[int, float]]) -> dict[str, Any]:
    if not pairs:
        return {"n": 0, "wins": 0, "mean": None, "iqr": None, "ci95": None}
    deltas = np.array([delta for _, delta in pairs])
    samples = np.random.default_rng(42).choice(deltas, (20_000, len(deltas))).mean(axis=1)
    return {
        "n": len(deltas),
        "wins": int(np.count_nonzero(deltas > 0)),
        "mean": float(deltas.mean()),
        "iqr": np.percentile(deltas, [25, 75]).tolist(),
        "ci95": np.percentile(samples, [2.5, 97.5]).tolist(),
    }


def summarize_policy(
    policy_results: list[RaceResult],
    heuristic_results: list[RaceResult],
    seeds: list[int],
) -> dict[str, Any]:
    """Aggregate metrics of one policy on ``seeds`` (paired against the heuristic)."""
    by_seed = {r.seed: r for r in policy_results}
    h_by_seed = {r.seed: r for r in heuristic_results}
    rows = [by_seed[s] for s in seeds if s in by_seed]
    n = len(rows)
    if n == 0:
        return {"n": 0}
    finishers = [r for r in rows if not r.dnf]
    paired = paired_deltas(rows, heuristic_results)
    n_compliant = sum(r.fia_ok for r in finishers)
    return {
        "n": n,
        "mean_return": float(np.mean([r.total_reward for r in rows])),
        "std_return": float(np.std([r.total_reward for r in rows])),
        "mean_race_time": float(np.mean([r.race_time for r in finishers])) if finishers else None,
        "n_finishers": len(finishers),
        "time_saved_vs_heuristic": float(np.mean([delta for _, delta in paired])) if paired else None,
        "n_paired": len(paired),
        "return_delta_vs_heuristic": float(
            np.mean([r.total_reward - h_by_seed[r.seed].total_reward for r in rows])
        ),
        "dnf_rate_pct": 100.0 * float(np.mean([r.dnf for r in rows])),
        "n_compliant_finishers": n_compliant,
        "fia_compliance_pct": 100.0 * n_compliant / len(finishers) if finishers else None,
        "mean_pit_stops": float(np.mean([r.pit_stops for r in rows])),
    }


def build_benchmark_table(results: dict[str, list[RaceResult]]) -> dict[str, dict[str, dict[str, Any]]]:
    """regime -> policy -> metrics (regimes: overall, dry_green, safety_car, wet_mixed)."""
    table: dict[str, dict[str, dict[str, Any]]] = {}
    heur = results["heuristic"]
    general = {name: rows for name, rows in results.items() if name != "dry_fixed"}
    for regime in ("overall", REGIME_DRY, REGIME_SC, REGIME_WET):
        seeds = subset_seeds(results, regime)
        policies = results if regime == REGIME_DRY else general
        table[regime] = {
            name: summarize_policy(res, heur, seeds) for name, res in policies.items()
        }
    # Overlap view: wet races that also had a Safety Car / VSC
    wet_sc = [r.seed for r in heur if r.regime == REGIME_WET and r.neutral_laps > 0]
    table["wet_and_sc"] = {name: summarize_policy(res, heur, wet_sc) for name, res in general.items()}
    return table


def format_metric(value: float | None, spec: str = ".1f") -> str:
    return "—" if value is None else format(value, spec)


def format_markdown_table(table: dict[str, dict[str, dict[str, Any]]], seeds_info: str = "") -> str:
    lines: list[str] = []
    for regime in ("overall", REGIME_DRY, REGIME_SC, REGIME_WET, "wet_and_sc"):
        block = table[regime]
        any_policy = next(iter(block.values()))
        label = REGIME_LABELS.get(regime, "Wet/Mixed with SC/VSC (subset of Wet)")
        lines.append(f"**{label}** — {any_policy['n']} races {seeds_info}\n")
        lines.append(
            "| Policy | Mean return | Mean finish time (s) | DNF | FIA rule among finishers | Mean pits |"
        )
        lines.append("|:--|--:|--:|--:|--:|--:|--:|")
        for name in POLICY_ORDER:
            if name not in block:
                continue
            m = block[name]
            if m["n"] == 0:
                continue
            n_finished = m["n_finishers"]
            dnf = f"{m['n'] - n_finished}/{m['n']} ({m['dnf_rate_pct']:.1f}%)"
            compliance = (
                f"{m['n_compliant_finishers']}/{n_finished} ({m['fia_compliance_pct']:.1f}%)"
                if n_finished else "—"
            )
            lines.append(
                f"| {POLICY_LABELS[name]} | {m['mean_return']:.1f} | {format_metric(m['mean_race_time'])} | "
                f"{dnf} | {compliance} | "
                f"{m['mean_pit_stops']:.2f} |"
            )
        lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Highlight discovery
# --------------------------------------------------------------------------- #
@dataclass
class Highlight:
    seed: int
    score: float
    drama_points: float
    return_delta: float
    time_gap: float | None
    tags: list[str]
    summary: dict[str, Any]


def _gap_series(agent: RaceResult, heur: RaceResult) -> list[tuple[int, float]]:
    """(lap, heuristic_cum - agent_cum): positive when the agent is ahead."""
    n = min(len(agent.laps_log), len(heur.laps_log))
    return [
        (agent.laps_log[i]["lap"], heur.laps_log[i]["cum_time"] - agent.laps_log[i]["cum_time"])
        for i in range(n)
    ]


def _is_dry_compound(name: str) -> bool:
    return name in ("SOFT", "MEDIUM", "HARD")


def score_highlight(agent: RaceResult, heur: RaceResult) -> Highlight:
    """Score how dramatic a race is *and* how decisively the agent beat the heuristic."""
    tags: list[str] = []
    drama = 0.0
    onset = agent.rain_onset_lap
    midrace_rain = onset is not None and 8 <= onset <= 40
    if midrace_rain:
        drama += 10.0
        tags.append(f"mid-race rain (lap {onset})")
    if agent.dry_out_lap is not None and midrace_rain:
        drama += 4.0
        tags.append(f"track dries (lap {agent.dry_out_lap})")
    if agent.neutral_windows:
        drama += 6.0 * min(2, len(agent.neutral_windows))
        tags.append("SC/VSC " + ", ".join(f"L{a}-{b} {k}" for a, b, k in agent.neutral_windows))

    wet_sc_overlap = False
    for a, b, _ in agent.neutral_windows:
        wet_at = [
            row["wetness"] for row in agent.laps_log if a <= row["lap"] <= b
        ]
        near_onset = onset is not None and a >= onset - 3 and a <= onset + 14
        if near_onset or (wet_at and max(wet_at) >= 0.25):
            wet_sc_overlap = True
    if wet_sc_overlap:
        drama += 15.0
        tags.append("rain + Safety Car")

    agent_neutral_pits = [c for c in agent.pit_calls if c[1] != "GREEN"]
    if agent_neutral_pits:
        drama += 8.0
        tags.append("cheap stop under " + "/".join(sorted({c[1] for c in agent_neutral_pits})))

    # Anticipation: fitted wet-weather tires before/at the first wet lap
    anticipated = False
    if onset is not None:
        for lap, _status, comp in agent.pit_calls:
            if comp in ("INTER", "WET") and lap <= onset:
                anticipated = True
    if anticipated:
        drama += 8.0
        tags.append("pit anticipated the rain (forecast)")

    return_delta = agent.total_reward - heur.total_reward
    time_gap = None if (agent.dnf or heur.dnf) else heur.race_time - agent.race_time
    if heur.dnf and not agent.dnf:
        tags.append(f"heuristic DNF ({heur.dnf_reason})")
        drama += 6.0

    gaps = _gap_series(agent, heur)
    min_gap = min((g for _, g in gaps), default=0.0)
    if time_gap is not None and min_gap < -3.0 and time_gap > 15.0:
        drama += 12.0
        tags.append(f"comeback from {min_gap:+.1f}s deficit")

    advantage = time_gap if time_gap is not None else min(return_delta, 60.0)
    score = (min(max(0.0, advantage), 120.0) + 2.2 * drama) if advantage > 0 else drama * 0.1
    summary = {
        "seed": agent.seed,
        "climate": agent.climate,
        "regime": agent.regime,
        "rain_onset_lap": onset,
        "dry_out_lap": agent.dry_out_lap,
        "max_wetness": round(agent.max_wetness, 3),
        "neutral_windows": agent.neutral_windows,
        "agent_pits": agent.pit_calls,
        "heuristic_pits": heur.pit_calls,
        "agent_stints": agent.stints,
        "heuristic_stints": heur.stints,
        "agent_time": round(agent.race_time, 2),
        "heuristic_time": round(heur.race_time, 2),
        "agent_return": round(agent.total_reward, 2),
        "heuristic_return": round(heur.total_reward, 2),
        "agent_dnf": agent.dnf_reason,
        "heuristic_dnf": heur.dnf_reason,
        "final_gap_s": None if time_gap is None else round(time_gap, 2),
        "gap_series": [(lap, round(g, 2)) for lap, g in gaps],
    }
    return Highlight(
        seed=agent.seed,
        score=float(score),
        drama_points=float(drama),
        return_delta=float(return_delta),
        time_gap=None if time_gap is None else float(time_gap),
        tags=tags,
        summary=summary,
    )


def find_highlights(
    agent_results: list[RaceResult],
    heuristic_results: list[RaceResult],
    top_k: int = 3,
    min_drama: float = 10.0,
) -> list[Highlight]:
    """Rank seeds by (agent advantage over heuristic) + drama."""
    h_by_seed = {r.seed: r for r in heuristic_results}
    scored = [score_highlight(a, h_by_seed[a.seed]) for a in agent_results]
    eligible = [h for h in scored if h.drama_points >= min_drama and h.return_delta > 0]
    eligible.sort(key=lambda h: h.score, reverse=True)
    return eligible[:top_k]


def timeline(agent: RaceResult, heur: RaceResult, agent_name: str = "PPO") -> list[str]:
    """Lap-by-lap event summary of one race (only laps with something happening)."""
    gaps = dict(_gap_series(agent, heur))
    a_log = {row["lap"]: row for row in agent.laps_log}
    h_log = {row["lap"]: row for row in heur.laps_log}
    sc_laps = {
        lap: kind
        for a, b, kind in agent.neutral_windows
        for lap in range(a, b + 1)
    }
    lines: list[str] = []
    last_status = "GREEN"
    for lap in range(1, agent.laps + 1):
        events: list[str] = []
        row = a_log[lap]
        if agent.rain_onset_lap == lap:
            events.append(f"RAIN onset (wetness {row['wetness']:.2f}, forecast {row['forecast']:.2f})")
        if agent.dry_out_lap == lap:
            events.append(f"track drying (wetness {row['wetness']:.2f})")
        status = sc_laps.get(lap, "GREEN")
        if status != last_status:
            events.append(f"{status} deployed" if status != "GREEN" else "back to GREEN")
            last_status = status
        if row["action"].startswith("PIT"):
            events.append(
                f"{agent_name} BOX -> {row['action'][4:]} ({row['status']}, wetness {row['wetness']:.2f}, "
                f"wear {row['wear'] * 100:.0f}%, pit loss {row['pit_loss']:.0f}s)"
            )
        h_row = h_log.get(lap)
        if h_row and h_row["action"].startswith("PIT"):
            events.append(
                f"Heuristic BOX -> {h_row['action'][4:]} ({h_row['status']}, wetness {h_row['wetness']:.2f})"
            )
        if row["is_spin"]:
            events.append(f"{agent_name} spins")
        if h_row and h_row["is_spin"]:
            events.append("Heuristic spins")
        if events:
            gap = gaps.get(lap)
            gap_txt = f" | gap vs heuristic {gap:+.1f}s" if gap is not None else ""
            lines.append(f"L{lap:02d}: " + "; ".join(events) + gap_txt)
    if agent.dnf:
        lines.append(f"{agent_name} DNF ({agent.dnf_reason}) on lap {agent.laps}")
    if heur.dnf:
        lines.append(f"Heuristic DNF ({heur.dnf_reason}) on lap {heur.laps}")
    return lines
