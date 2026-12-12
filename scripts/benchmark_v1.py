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
from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import src.envs  # noqa: F401 - registers RaceStrategy-v0/v1
from src.agents.dqn_v1 import DQNAgentV1
from src.agents.ppo_v1 import PPOAgentV1
from src.agents.reactive_heuristic_v1 import ReactiveHeuristicBot
from src.envs.race_strategy_env_v1 import RaceStrategyV1Env
from src.evaluation.benchmark_v1 import (
    build_benchmark_table,
    find_highlights,
    format_markdown_table,
    timeline,
)
from src.evaluation.race_runner_v1 import (
    AgentPolicy,
    BotPolicy,
    RandomPolicy,
    RaceResult,
    run_many,
)
from src.training.vec_env import TEST_SEEDS, TRAIN_SEED_START, VALIDATION_SEEDS

RESULTS_DIR = PROJECT_ROOT / "results" / "v1"


def run_benchmark(
    ppo_path: Path,
    ddqn_path: Path,
    seeds: tuple[int, ...] = TEST_SEEDS,
) -> dict[str, list[RaceResult]]:
    assert not set(seeds) & set(VALIDATION_SEEDS), "benchmark seeds overlap validation seeds"
    assert min(seeds) < TRAIN_SEED_START and max(seeds) < TRAIN_SEED_START
    env = RaceStrategyV1Env()
    ppo = PPOAgentV1(device="cpu")
    ppo.load(ppo_path)
    ddqn = DQNAgentV1(device="cpu")
    ddqn.load(ddqn_path)
    policies = {
        "ppo": AgentPolicy(ppo, "ppo"),
        "ddqn": AgentPolicy(ddqn, "ddqn"),
        "heuristic": BotPolicy(ReactiveHeuristicBot()),
        "random": RandomPolicy(),
    }
    return {name: run_many(env, pol, seeds, keep_log=True) for name, pol in policies.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ppo", type=Path, default=PROJECT_ROOT / "checkpoints" / "v1_ppo.pt")
    parser.add_argument("--ddqn", type=Path, default=PROJECT_ROOT / "checkpoints" / "v1_ddqn.pt")
    parser.add_argument("--out", type=Path, default=RESULTS_DIR)
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    results = run_benchmark(args.ppo, args.ddqn)
    table = build_benchmark_table(results)
    seeds_info = f"(seeds {TEST_SEEDS[0]}..{TEST_SEEDS[-1]})"
    md = format_markdown_table(table, seeds_info)
    print(md)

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
    (args.out / "benchmark.md").write_text(md + "\n".join(md_h), encoding="utf-8")
    (args.out / "highlight_seeds.json").write_text(json.dumps(out, indent=1, default=str))
    compact = {
        regime: {name: m for name, m in block.items()} for regime, block in table.items()
    }
    (args.out / "benchmark.json").write_text(
        json.dumps(
            {
                "seeds": list(TEST_SEEDS),
                "table": compact,
                "per_seed": {
                    name: [
                        {
                            "seed": r.seed,
                            "regime": r.regime,
                            "return": r.total_reward,
                            "time": r.race_time,
                            "dnf": r.dnf_reason,
                            "fia_ok": r.fia_ok,
                            "pit_calls": r.pit_calls,
                        }
                        for r in rs
                    ]
                    for name, rs in results.items()
                },
            },
            indent=1,
        )
    )
    print(f"\nSaved results to {args.out}")


if __name__ == "__main__":
    main()
