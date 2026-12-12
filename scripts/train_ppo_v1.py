"""Train PPO-Clip + GAE on RaceStrategy-v1 (vectorized, stochastic).

Usage:
    python scripts/train_ppo_v1.py --episodes 12000 --seed 42

Training seeds start at 1,000,000 (strictly increasing, one per episode); the
best checkpoint is selected on 64 validation seeds (10,000..10,063) with a greedy
policy; the final 50-seed benchmark uses seeds 20,000..20,049 that never appear
in training or validation.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys
import time
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

import src.envs  # noqa: F401 - registers RaceStrategy-v0/v1
from src.agents.ppo_v1 import PPOAgentV1, PPOV1Config
from src.agents.reactive_heuristic_v1 import ReactiveHeuristicBot
from src.envs.race_strategy_env_v1 import RaceStrategyV1Env
from src.evaluation.race_runner_v1 import AgentPolicy, BotPolicy, run_many
from src.training.vec_env import TRAIN_SEED_START, VALIDATION_SEEDS, VecRaceEnv

DEFAULT_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "v1_ppo.pt"


def validate(agent: PPOAgentV1, env: RaceStrategyV1Env) -> dict[str, float]:
    results = run_many(env, AgentPolicy(agent, "ppo"), VALIDATION_SEEDS)
    return {
        "val_return": float(np.mean([r.total_reward for r in results])),
        "val_dnf_pct": 100.0 * float(np.mean([r.dnf for r in results])),
        "val_fia_pct": 100.0 * float(np.mean([r.fia_ok for r in results])),
    }


def train_ppo_v1(
    episodes: int = 12_000,
    seed: int = 42,
    config: PPOV1Config | None = None,
    device: str = "cpu",
    eval_every: int = 10,
    checkpoint_path: Path | None = DEFAULT_CHECKPOINT,
    verbose: bool = True,
) -> dict[str, Any]:
    cfg = config or PPOV1Config()
    agent = PPOAgentV1(cfg, seed=seed, device=device)
    vec = VecRaceEnv(cfg.n_envs, seed_start=TRAIN_SEED_START + seed * 1_000_000)
    val_env = RaceStrategyV1Env()
    heuristic_val = float(
        np.mean([r.total_reward for r in run_many(val_env, BotPolicy(ReactiveHeuristicBot()), VALIDATION_SEEDS)])
    )
    if verbose:
        print(f"[PPO] validation return of ReactiveHeuristicBot: {heuristic_val:.2f}", flush=True)

    steps_per_update = cfg.n_envs * cfg.rollout_len
    laps = vec.config.total_laps
    n_updates = max(1, int(np.ceil(episodes * laps / steps_per_update)))
    obs = vec.reset()

    history: list[dict[str, Any]] = []
    best_val = -float("inf")
    recent: list[float] = []
    recent_dnf: list[float] = []
    episodes_done = 0
    t0 = time.time()

    for update in range(1, n_updates + 1):
        agent.update_schedules((update - 1) / n_updates)
        for _ in range(cfg.rollout_len):
            actions, logp, values = agent.act_batch(obs)
            next_obs, _, rewards, dones, finished = vec.step(actions)
            agent.store(obs, actions, logp, rewards, dones, values)
            obs = next_obs
            for rec in finished:
                episodes_done += 1
                recent.append(rec.total_reward)
                recent_dnf.append(float(rec.dnf))
        stats = agent.update(obs)

        row: dict[str, Any] = {
            "update": update,
            "episodes": episodes_done,
            "train_return": float(np.mean(recent[-200:])) if recent else 0.0,
            "train_dnf_pct": 100.0 * float(np.mean(recent_dnf[-200:])) if recent_dnf else 0.0,
            "lr": agent.current_lr,
            "ent_coef": agent.current_entropy_coef,
            **stats,
        }
        if update % eval_every == 0 or update == n_updates:
            val = validate(agent, val_env)
            row.update(val)
            if val["val_return"] > best_val:
                best_val = val["val_return"]
                row["best"] = True
                if checkpoint_path is not None:
                    agent.save(
                        checkpoint_path,
                        metadata={
                            "algo": "ppo",
                            "env": "RaceStrategy-v1",
                            "episodes": episodes_done,
                            "update": update,
                            "val_return": best_val,
                            "seed": seed,
                            "heuristic_val_return": heuristic_val,
                        },
                    )
            if verbose:
                print(
                    f"[PPO] upd {update:4d}/{n_updates} ep {episodes_done:6d} "
                    f"train {row['train_return']:8.1f} val {val['val_return']:8.1f} "
                    f"(best {best_val:8.1f}) dnf {val['val_dnf_pct']:4.1f}% "
                    f"fia {val['val_fia_pct']:5.1f}% ent {stats['entropy']:.3f} "
                    f"kl {stats['approx_kl']:.4f} | {time.time() - t0:6.1f}s",
                    flush=True,
                )
        history.append(row)

    summary = {
        "algo": "ppo",
        "episodes": episodes_done,
        "seed": seed,
        "best_val_return": best_val,
        "heuristic_val_return": heuristic_val,
        "train_seconds": time.time() - t0,
        "config": asdict(cfg),
        "history": history,
    }
    if checkpoint_path is not None:
        hist_path = Path(checkpoint_path).with_name(f"{Path(checkpoint_path).stem}_history.json")
        hist_path.write_text(json.dumps(summary, indent=1))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=12_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--n-envs", type=int, default=32)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--out", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override any PPOV1Config field, e.g. --set entropy_coef=0.03",
    )
    args = parser.parse_args()
    cfg = replace(PPOV1Config(), n_envs=args.n_envs, hidden_dim=args.hidden)
    for item in args.set:
        key, value = item.split("=", 1)
        current = getattr(cfg, key)
        cfg = replace(cfg, **{key: type(current)(value)})
    train_ppo_v1(
        episodes=args.episodes,
        seed=args.seed,
        config=cfg,
        device=args.device,
        eval_every=args.eval_every,
        checkpoint_path=args.out,
    )


if __name__ == "__main__":
    main()
