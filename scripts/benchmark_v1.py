"""50-seed stochastic benchmark for RaceStrategy-v1 (PPO vs Double-DQN vs heuristic vs random).

Usage:
    python scripts/benchmark_v1.py                       # seeds 20,000..20,049 (unseen)
    python scripts/benchmark_v1.py --ppo checkpoints/v1_ppo.pt --ddqn checkpoints/v1_ddqn.pt

Writes ``results/v1/benchmark.json``, ``results/v1/benchmark.md`` and
``results/v1/highlight_seeds.json`` and prints the tables and the top-3 most
dramatic seeds (PPO vs ReactiveHeuristicBot).
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import src.envs  # noqa: F401 - registers RaceStrategy-v0/v1
from src.agents.forecast_heuristic_v1 import ForecastAwareHeuristicBot, ForecastHeuristicConfig
from src.agents.dqn_v1 import DQNAgentV1
from src.agents.ppo_v1 import PPOAgentV1
from src.agents.reactive_heuristic_v1 import ReactiveHeuristicBot
from src.envs.race_strategy_env_v1 import RaceStrategyV1Env
from src.envs.race_v1_config import RaceConfigV1
from src.evaluation.benchmark_v1 import (
    POLICY_LABELS,
    build_benchmark_table,
    find_highlights,
    format_markdown_table,
    paired_deltas,
    paired_summary,
    subset_seeds,
    summarize_policy,
    timeline,
)
from src.evaluation.calibrate_forecast_v1 import calibrate_forecast
from src.evaluation.race_runner_v1 import (
    REGIME_DRY,
    AgentPolicy,
    BotPolicy,
    DryThreeStopPolicy,
    Policy,
    RandomPolicy,
    RaceResult,
    run_many,
)
from src.training.vec_env import TEST_SEEDS, TRAIN_SEED_START, VALIDATION_SEEDS

RESULTS_DIR = PROJECT_ROOT / "results" / "v1"
FORECAST_CALIBRATION = RESULTS_DIR / "forecast_calibration.json"


def build_policies(
    ppo_path: Path,
    ddqn_path: Path,
    forecast_path: Path,
) -> dict[str, Policy]:
    frozen = json.loads(forecast_path.read_text(encoding="utf-8"))
    if tuple(frozen["validation_seeds"]) != VALIDATION_SEEDS:
        raise ValueError("Forecast baseline must be calibrated on the fixed validation split.")
    forecast = ForecastAwareHeuristicBot(ForecastHeuristicConfig(**frozen["selected"]))
    ppo = PPOAgentV1(device="cpu")
    ppo.load(ppo_path)
    ddqn = DQNAgentV1(device="cpu")
    ddqn.load(ddqn_path)
    return {
        "ppo": AgentPolicy(ppo, "ppo"),
        "ddqn": AgentPolicy(ddqn, "ddqn"),
        "heuristic": BotPolicy(ReactiveHeuristicBot()),
        "forecast": BotPolicy(forecast, name="forecast"),
        "random": RandomPolicy(),
    }


def evaluate(
    policies: dict[str, Policy], seeds: tuple[int, ...]
) -> dict[str, list[RaceResult]]:
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Benchmark seeds must be non-empty and unique.")
    if set(seeds) & set(VALIDATION_SEEDS) or max(seeds) >= TRAIN_SEED_START:
        raise ValueError("Benchmark seeds overlap validation or training.")
    env = RaceStrategyV1Env()
    results = {name: run_many(env, pol, seeds, keep_log=True) for name, pol in policies.items()}
    dry = [race.seed for race in results["heuristic"] if race.regime == REGIME_DRY]
    results["dry_fixed"] = run_many(env, DryThreeStopPolicy(), dry, keep_log=True)
    return results


def run_benchmark(
    ppo_path: Path,
    ddqn_path: Path,
    seeds: tuple[int, ...] = TEST_SEEDS,
    forecast_path: Path = FORECAST_CALIBRATION,
) -> dict[str, list[RaceResult]]:
    return evaluate(build_policies(ppo_path, ddqn_path, forecast_path), seeds)


def paired_report(
    results: dict[str, list[RaceResult]],
) -> tuple[str, dict[str, dict[str, Any]]]:
    lines = [
        "## PPO paired finish-time comparisons",
        "",
        "Positive seconds favour PPO. W/N counts strict PPO wins among joint finishers. "
        "IQR lists the 25th and 75th percentiles. The 95% percentile bootstrap resamples "
        "paired seed deltas (20,000 draws, RNG seed 42). It measures race-seed variation "
        "for these checkpoints.",
        "",
        "| Regime | Reference | Paired N | PPO wins/N | Mean saved (s) | IQR (s) | 95% CI (s) |",
        "|:--|:--|--:|--:|--:|:--|:--|",
    ]
    metrics = {}
    for regime in ("overall", REGIME_DRY, "safety_car", "wet_mixed", "wet_and_sc"):
        seeds = set(subset_seeds(results, regime))
        if regime == "wet_and_sc":
            seeds = {r.seed for r in results["heuristic"] if r.regime == "wet_mixed" and r.neutral_laps}
        sample = [r for r in results["ppo"] if r.seed in seeds]
        metrics[regime] = {}
        for key in ("forecast", "heuristic", "ddqn", "dry_fixed"):
            if key == "dry_fixed" and regime != REGIME_DRY:
                continue
            pairs = paired_deltas(sample, results[key])
            m = paired_summary(pairs)
            metrics[regime][key] = {**m, "deltas": pairs}
            if m["n"]:
                q1, q3 = m["iqr"]
                lo, hi = m["ci95"]
                lines.append(
                    f"| {regime} | {POLICY_LABELS[key]} | {m['n']} | {m['wins']}/{m['n']} | "
                    f"{m['mean']:+.1f} | [{q1:+.1f}, {q3:+.1f}] | [{lo:+.1f}, {hi:+.1f}] |"
                )
    return "\n".join(lines), metrics


def sensitivity_report(
    policies: dict[str, Policy], baseline: dict[str, list[RaceResult]]
) -> tuple[str, dict[str, Any]]:
    lines = [
        "## Frozen-checkpoint sensitivity",
        "",
        "The main tables use v2.0 physics. The following replays use the same checkpoints and "
        "seeds with the listed switches. Fuel enforcement retires the car on the first attempted "
        "lap whose burn exceeds the remaining fuel. Post-lap tyre credit counts a compound after "
        "a completed lap on that compound. It also updates the rule flag in the policy observation.",
        "",
        "| Rules | Policy | DNF | FIA rule among finishers | Mean finish time (s) | Finishers at zero fuel |",
        "|:--|:--|:--|:--|--:|:--|",
    ]
    audit = {}
    default = RaceConfigV1()
    for mode, config in (
        ("v2.0 baseline", default),
        ("Strict fuel", replace(default, enforce_fuel_budget=True)),
        ("Post-lap tyre credit", replace(default, tyre_credit_after_lap=True)),
        ("Both", replace(default, enforce_fuel_budget=True, tyre_credit_after_lap=True)),
    ):
        audit[mode] = {}
        for name in ("ppo", "ddqn"):
            seeds = [race.seed for race in baseline[name]]
            races = baseline[name] if mode == "v2.0 baseline" else run_many(
                RaceStrategyV1Env(config), policies[name], seeds
            )
            m = summarize_policy(races, baseline["heuristic"], seeds)
            reasons = Counter(r.dnf_reason for r in races if r.dnf)
            zero_fuel = sum(r.fuel_at_finish == 0.0 for r in races)
            audit[mode][name] = {
                **m,
                "dnf_reasons": dict(reasons),
                "zero_fuel_finishers": zero_fuel,
                "per_seed": [compact_result(r) for r in races],
            }
            n = m["n_finishers"]
            reason_text = ", ".join(f"{k}: {v}" for k, v in sorted(reasons.items()))
            dnf = f"{m['n'] - n}/{m['n']}" + (f" ({reason_text})" if reasons else "")
            compliance = f"{m['n_compliant_finishers']}/{n}" if n else "—"
            time = f"{m['mean_race_time']:.1f}" if n else "—"
            lines.append(f"| {mode} | {POLICY_LABELS[name]} | {dnf} | {compliance} | {time} | {zero_fuel}/{n} |")
    lines.extend(("", "Mean finish times in this table use each row’s finishers. The seed set can change across rows."))
    return "\n".join(lines), audit


def compact_result(race: RaceResult) -> dict[str, Any]:
    return {
        "seed": race.seed, "regime": race.regime, "return": race.total_reward,
        "time": race.race_time, "laps": race.laps, "dnf": race.dnf_reason,
        "fia_ok": race.fia_ok, "pit_calls": race.pit_calls,
        "fuel_at_finish": race.fuel_at_finish, "tyres_run": race.tyres_run,
    }


def crash_report(results: dict[str, list[RaceResult]]) -> str:
    lines = [
        "## Seed 20036 failure replay",
        "",
        "The shared lap-2 incident draw was below the crash threshold for PPO, DDQN and "
        "the reactive heuristic. A pit call changes the compound after the timed lap, "
        "so a lap-2 WET call still evaluates lap-2 risk on INTER.",
        "",
        "| Policy | Lap | Action | Tyre on entry | Wetness | Incident draw | Crash threshold | Outcome |",
        "|:--|--:|:--|:--|--:|--:|--:|:--|",
    ]
    for name in ("ppo", "ddqn", "heuristic", "forecast"):
        race = next(r for r in results[name] if r.seed == 20036)
        row = race.laps_log[1]
        outcome = race.dnf_reason if race.laps == 2 and race.dnf else "Survived lap"
        lines.append(
            f"| {POLICY_LABELS[name]} | {row['lap']} | {row['action']} | "
            f"{row['compound']} | {row['wetness']:.1%} | {row['incident_draw']:.6f} | "
            f"{row['crash_threshold']:.6f} | {outcome} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ppo", type=Path, default=PROJECT_ROOT / "checkpoints" / "v1_ppo.pt")
    parser.add_argument("--ddqn", type=Path, default=PROJECT_ROOT / "checkpoints" / "v1_ddqn.pt")
    parser.add_argument("--out", type=Path, default=RESULTS_DIR)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--forecast-config", type=Path, default=FORECAST_CALIBRATION)
    parser.add_argument("--calibrate-forecast", action="store_true", help="Fit on validation seeds and exit.")
    parser.add_argument("--smoke", action="store_true", help="Run two test seeds without writing artifacts.")
    parser.add_argument("--plot", type=Path, help="Write a PNG of the paired PPO time deltas.")
    args = parser.parse_args()

    if args.calibrate_forecast:
        calibration = calibrate_forecast()
        args.forecast_config.parent.mkdir(parents=True, exist_ok=True)
        args.forecast_config.write_text(json.dumps(calibration, indent=2) + "\n", encoding="utf-8")
        print(f"Frozen validation configuration saved to {args.forecast_config}")
        return

    import torch

    torch.set_num_threads(1)
    policies = build_policies(args.ppo, args.ddqn, args.forecast_config)
    seeds = (20001, 20003) if args.smoke else TEST_SEEDS
    results = evaluate(policies, seeds)
    if args.smoke:
        for name, races in results.items():
            print(f"{name}: {len(races)} races, {sum(r.dnf for r in races)} DNF")
        return

    table = build_benchmark_table(results)
    seeds_info = f"(seeds {TEST_SEEDS[0]}..{TEST_SEEDS[-1]})"
    paired_md, pairs = paired_report(results)
    sensitivity_md, sensitivity = sensitivity_report(policies, results)
    calibration = json.loads(args.forecast_config.read_text(encoding="utf-8"))
    intro = (
        "# PitWall RL v2.1 benchmark\n\n"
        "The 50 test seeds were held out from checkpoint selection and heuristic calibration. "
        "Policies share seeded weather, neutralizations and random draws. The forecast-aware "
        "baseline uses the same noisy five-lap wetness scalar and remaining neutralization laps "
        "as the learned policies. Its thresholds were selected by mean validation return over "
        f"64 validation seeds and frozen before evaluation ({len(calibration['trials'])} candidates). "
        "[Calibration record](forecast_calibration.json)\n\n"
        "The dry three-stop reference pushes between SOFT stops on laps 13, 26 and 39. "
        "It is a diagnostic for the dry-green regime and was examined during the earlier release audit.\n\n"
    )
    md = "\n\n".join((intro.rstrip(), paired_md, "## By race regime\n\n" + format_markdown_table(table, seeds_info),
                       crash_report(results), sensitivity_md))
    print(paired_md)

    highlights = find_highlights(results["ppo"], results["heuristic"], top_k=args.top_k)
    h_by_seed = {r.seed: r for r in results["heuristic"]}
    p_by_seed = {r.seed: r for r in results["ppo"]}
    d_by_seed = {r.seed: r for r in results["ddqn"]}
    out: list[dict[str, Any]] = []
    md_h = ["", "## Top highlight seeds (PPO vs ReactiveHeuristicBot)", ""]
    for rank, h in enumerate(highlights, start=1):
        lines = timeline(p_by_seed[h.seed], h_by_seed[h.seed], "PPO")
        s = h.summary
        d = d_by_seed[h.seed]
        gap = "n/a (DNF)" if h.time_gap is None else f"{h.time_gap:+.1f}s"
        header = (
            f"### #{rank} — seed {h.seed} ({s['climate']}, score {h.score:.1f}, "
            f"final gap PPO vs Heuristic {gap})"
        )
        print(header)
        md_h.append(header)
        body = [
            f"- Tags: {'; '.join(h.tags)}",
            f"- Rain onset lap: {s['rain_onset_lap']}, dries out lap: {s['dry_out_lap']}, "
            f"max wetness {s['max_wetness']}",
            f"- SC/VSC windows: {s['neutral_windows']}",
            f"- PPO stints {s['agent_stints']} | pits {s['agent_pits']} | time {s['agent_time']}s "
            f"| return {s['agent_return']}",
            f"- Heuristic stints {s['heuristic_stints']} | pits {s['heuristic_pits']} | time "
            f"{s['heuristic_time']}s | return {s['heuristic_return']}",
            f"- Double-DQN: time {d.race_time:.1f}s, return {d.total_reward:.1f}, pits {d.pit_calls}",
            "- Timeline:",
            *[f"    - {line}" for line in lines],
        ]
        print("\n".join(body), flush=True)
        md_h.extend(body + [""])
        entry = asdict(h)
        entry["timeline"] = lines
        entry["ddqn"] = {
            "race_time": d.race_time,
            "return": d.total_reward,
            "pit_calls": d.pit_calls,
            "dnf": d.dnf_reason,
        }
        out.append(entry)

    args.out.mkdir(parents=True, exist_ok=True)
    report = (md + "\n" + "\n".join(md_h)).rstrip()
    (args.out / "benchmark.md").write_text(report + "\n", encoding="utf-8")
    (args.out / "highlight_seeds.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    (args.out / "benchmark.json").write_text(
        json.dumps(
            {
                "seeds": list(TEST_SEEDS),
                "table": table,
                "paired_ppo": pairs,
                "sensitivity": sensitivity,
                "per_seed": {name: [compact_result(r) for r in rs] for name, rs in results.items()},
            },
            indent=1, allow_nan=False,
        ),
        encoding="utf-8",
    )
    if args.plot:
        from src.evaluation.plot_benchmark_v1 import plot_paired_deltas

        plot_paired_deltas(pairs, args.plot)
    print(f"\nSaved results to {args.out}")


if __name__ == "__main__":
    main()
