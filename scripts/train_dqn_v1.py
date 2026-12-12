"""Train Double-DQN on RaceStrategy-v1 (vectorized, stochastic).

Usage:
    python scripts/train_dqn_v1.py --episodes 12000 --seed 42

Seed hygiene is identical to ``train_ppo_v1``: training seeds start at 1,000,000,
checkpoints are selected on validation seeds 10,000..10,063 and the final
benchmark uses the disjoint seeds 20,000..20,049.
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
from src.agents.dqn_v1 import DQNAgentV1, DQNV1Config
from src.envs.race_strategy_env_v1 import RaceStrategyV1Env
from src.evaluation.race_runner_v1 import AgentPolicy, run_many
from src.training.vec_env import TRAIN_SEED_START, VALIDATION_SEEDS, VecRaceEnv

DEFAULT_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "v1_ddqn.pt"


def validate(agent: DQNAgentV1, env: RaceStrategyV1Env) -> dict[str, float]:
    results = run_many(env, AgentPolicy(agent, "ddqn"), VALIDATION_SEEDS)
    return {
        "val_return": float(np.mean([r.total_reward for r in results])),
        "val_dnf_pct": 100.0 * float(np.mean([r.dnf for r in results])),
        "val_fia_pct": 100.0 * float(np.mean([r.fia_ok for r in results])),
    }


def train_dqn_v1(
    episodes: int = 12_000,
    seed: int = 42,
    config: DQNV1Config | None = None,
    n_envs: int = 16,
    device: str = "cpu",
    eval_every_episodes: int = 300,
    checkpoint_path: Path | None = DEFAULT_CHECKPOINT,
    verbose: bool = True,
) -> dict[str, Any]:
    cfg = config or DQNV1Config()
    agent = DQNAgentV1(cfg, seed=seed, device=device)
    vec = VecRaceEnv(n_envs, seed_start=TRAIN_SEED_START + seed * 1_000_000 + 500_000)
    val_env = RaceStrategyV1Env()

    obs = vec.reset()
    history: list[dict[str, Any]] = []
    recent: list[float] = []
    recent_dnf: list[float] = []
    episodes_done = 0
    next_eval = eval_every_episodes
    best_val = -float("inf")
    env_steps = 0
    t0 = time.time()

    while episodes_done < episodes:
        eps = agent.epsilon_at(env_steps)
        agent.epsilon = eps
        actions = agent.act_batch(obs, epsilon=eps)
        next_obs_reset, true_next, rewards, dones, finished = vec.step(actions)
        agent.store_batch(obs, actions, rewards, true_next, dones)
        agent.learn()
        obs = next_obs_reset
        env_steps += n_envs
        for rec in finished:
            episodes_done += 1
            recent.append(rec.total_reward)
            recent_dnf.append(float(rec.dnf))

        if episodes_done >= next_eval or episodes_done >= episodes:
            next_eval += eval_every_episodes
            val = validate(agent, val_env)
            row: dict[str, Any] = {
                "episodes": episodes_done,
                "env_steps": env_steps,
                "epsilon": eps,
                "train_return": float(np.mean(recent[-300:])) if recent else 0.0,
                "train_dnf_pct": 100.0 * float(np.mean(recent_dnf[-300:])) if recent_dnf else 0.0,
                "loss": agent.last_loss,
                **val,
            }
            if val["val_return"] > best_val:
                best_val = val["val_return"]
                row["best"] = True
                if checkpoint_path is not None:
                    agent.save(
                        checkpoint_path,
                        metadata={
                            "algo": "double_dqn",
                            "env": "RaceStrategy-v1",
                            "episodes": episodes_done,
                            "env_steps": env_steps,
                            "val_return": best_val,
                            "seed": seed,
                        },
                    )
            history.append(row)
            if verbose:
                print(
                    f"[DDQN] ep {episodes_done:6d} eps {eps:.2f} "
                    f"train {row['train_return']:8.1f} val {val['val_return']:8.1f} "
                    f"(best {best_val:8.1f}) dnf {val['val_dnf_pct']:4.1f}% "
                    f"fia {val['val_fia_pct']:5.1f}% loss {agent.last_loss:.4f} | "
                    f"{time.time() - t0:6.1f}s",
                    flush=True,
                )

    summary = {
        "algo": "double_dqn",
        "episodes": episodes_done,
        "seed": seed,
        "best_val_return": best_val,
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
    parser.add_argument("--n-envs", type=int, default=16)
    parser.add_argument("--eval-every", type=int, default=300, help="episodes between validations")
    parser.add_argument("--out", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override any DQNV1Config field, e.g. --set lr=0.0003",
    )
    args = parser.parse_args()
    cfg = DQNV1Config()
    for item in args.set:
        key, value = item.split("=", 1)
        cfg = replace(cfg, **{key: type(getattr(cfg, key))(value)})
    train_dqn_v1(
        episodes=args.episodes,
        seed=args.seed,
        config=cfg,
        n_envs=args.n_envs,
        device=args.device,
        eval_every_episodes=args.eval_every,
        checkpoint_path=args.out,
    )


if __name__ == "__main__":
    main()
