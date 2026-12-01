"""Training and Evaluation Pipeline for PPO (Clip + GAE) on RaceStrategy-v0.

Trains PPOAgent for 2,000 episodes (matching Double-DQN's episode budget) with seed=42,
checkpoints the best deterministic policy on seeds 42..61 to `models/ppo_race_strategy.pt`,
and persists full per-episode training telemetry to `models/ppo_training_history.json`.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys
import time
from typing import Any

# Ensure repository root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

import src.envs  # noqa: F401 - Registers RaceStrategy-v0
from src.agents.ppo_agent import PPOAgent, PPOConfig
from src.envs.race_strategy_env import RaceAction, RaceStrategyEnv, TireCompound


@dataclass
class PPOEpisodeMetrics:
    """Per-episode telemetry summary collected during PPO training or evaluation."""

    episode: int
    total_reward: float
    cumulative_time: float
    laps_completed: int
    pit_stops: int
    fia_compliant: bool
    is_dnf: bool
    compounds_used: list[str]
    entropy: float
    lr: float


def heuristic_policy(lap_1idx: int) -> int:
    """Expert 1-stop Heuristic Strategy (Medium -> Hard at Lap 25, Push Laps 45-50)."""
    if lap_1idx == 25:
        return int(RaceAction.PIT_HARD)
    if lap_1idx >= 45:
        return int(RaceAction.PUSH)
    return int(RaceAction.BALANCED)


def run_ppo_rollout(
    env: RaceStrategyEnv,
    policy_type: str,
    seed: int,
    agent: PPOAgent | None = None,
) -> tuple[PPOEpisodeMetrics, list[dict[str, Any]]]:
    """Execute one complete deterministic episode rollout for evaluation."""
    obs, info = env.reset(
        seed=seed,
        options={"starting_compound": TireCompound.MEDIUM},
    )
    rng = np.random.default_rng(seed + 10_000)

    total_reward = 0.0
    done = False
    lap_idx = 0
    entropies: list[float] = []
    telemetry: list[dict[str, Any]] = []

    while not done:
        lap_1idx = lap_idx + 1
        compound_before = info["current_compound"]
        wear_before = float(info["tire_wear"])
        fuel_before = float(info["fuel_kg"])

        action_probs: list[float] | None = None
        state_value: float | None = None

        if policy_type == "random":
            action = int(rng.integers(0, env.action_space.n))
        elif policy_type == "heuristic":
            action = heuristic_policy(lap_1idx)
        elif policy_type == "ppo":
            if agent is None:
                raise ValueError("PPOAgent instance is required for 'ppo' rollout.")
            action, _, state_value, probs_np = agent.act(obs, deterministic=True)
            probs_clipped = np.clip(probs_np, 1e-8, 1.0)
            entropies.append(float(-np.sum(probs_clipped * np.log(probs_clipped))))
            action_probs = [float(p) for p in probs_np]
        else:
            raise ValueError(f"Unknown policy_type: {policy_type}")

        act_enum = RaceAction(action)
        is_pit = act_enum in (
            RaceAction.PIT_SOFT,
            RaceAction.PIT_MEDIUM,
            RaceAction.PIT_HARD,
        )
        comp_enum = TireCompound[compound_before]
        comp_props = env.config.compounds[comp_enum]
        pace_mult = (
            1.55
            if act_enum == RaceAction.PUSH
            else (0.70 if act_enum == RaceAction.CONSERVE else 1.00)
        )
        wear_end_of_stint_lap = float(
            np.clip(
                wear_before
                + comp_props.base_wear_rate * pace_mult * (1.0 + 0.5 * (wear_before**2)),
                0.0,
                1.0,
            )
        )

        next_obs, reward, terminated, truncated, step_info = env.step(action)
        total_reward += float(reward)
        done = bool(terminated or truncated)

        telemetry.append(
            {
                "lap": lap_1idx,
                "action": int(action),
                "action_name": act_enum.name,
                "stint_compound": compound_before,
                "post_compound": step_info["current_compound"],
                "wear_start": wear_before,
                "wear_stint_end": wear_end_of_stint_lap if is_pit else float(step_info["tire_wear"]),
                "wear_post": float(step_info["tire_wear"]),
                "cliff_threshold": comp_props.cliff_threshold,
                "fuel_kg": float(step_info["fuel_kg"]),
                "fuel_start_kg": fuel_before,
                "lap_time": float(step_info["lap_time"]),
                "cumulative_time": float(step_info["cumulative_time"]),
                "reward": float(reward),
                "is_pit_stop": bool(step_info["is_pit_stop"]),
                "is_puncture": bool(step_info["is_puncture"]),
                "action_probs": action_probs,
                "state_value": state_value,
            }
        )

        obs = next_obs
        info = step_info
        lap_idx += 1

    is_dnf = bool(info.get("is_puncture", False))
    fia_compliant = bool(info.get("valid_strategy", False)) and not is_dnf

    metrics = PPOEpisodeMetrics(
        episode=0,
        total_reward=total_reward,
        cumulative_time=float(info["cumulative_time"]),
        laps_completed=int(info["current_lap"]),
        pit_stops=int(info["pit_stops_count"]),
        fia_compliant=fia_compliant,
        is_dnf=is_dnf,
        compounds_used=list(info["compounds_used"]),
        entropy=float(np.mean(entropies)) if entropies else 0.0,
        lr=0.0,
    )
    return metrics, telemetry


def evaluate_ppo_suite(
    env: RaceStrategyEnv,
    policy_type: str,
    eval_seeds: list[int],
    agent: PPOAgent | None = None,
) -> dict[str, Any]:
    """Evaluate a policy across multiple fixed seeds and aggregate statistics."""
    episodes: list[PPOEpisodeMetrics] = []
    for s in eval_seeds:
        m, _ = run_ppo_rollout(env, policy_type=policy_type, seed=s, agent=agent)
        episodes.append(m)

    rewards = np.array([e.total_reward for e in episodes], dtype=np.float64)
    times = np.array([e.cumulative_time for e in episodes], dtype=np.float64)
    pits = np.array([e.pit_stops for e in episodes], dtype=np.float64)
    laps = np.array([e.laps_completed for e in episodes], dtype=np.float64)
    fia_rates = np.array([100.0 if e.fia_compliant else 0.0 for e in episodes], dtype=np.float64)
    dnf_rates = np.array([100.0 if e.is_dnf else 0.0 for e in episodes], dtype=np.float64)

    return {
        "policy": policy_type,
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "mean_time": float(np.mean(times)),
        "std_time": float(np.std(times)),
        "mean_pits": float(np.mean(pits)),
        "std_pits": float(np.std(pits)),
        "mean_laps": float(np.mean(laps)),
        "fia_compliance_pct": float(np.mean(fia_rates)),
        "dnf_rate_pct": float(np.mean(dnf_rates)),
        "episodes": episodes,
    }


def save_ppo_history(
    history: list[PPOEpisodeMetrics],
    evaluations: dict[str, dict[str, Any]],
    config: PPOConfig,
    checkpoint_meta: dict[str, Any],
    history_path: Path,
) -> None:
    """Persist PPO training history and evaluation summary as JSON."""
    history_path.parent.mkdir(parents=True, exist_ok=True)
    eval_clean: dict[str, Any] = {}
    for k, v in evaluations.items():
        eval_clean[k] = {
            metric_k: metric_v
            for metric_k, metric_v in v.items()
            if metric_k != "episodes"
        }

    payload = {
        "algorithm": "PPO-Clip+GAE",
        "config": asdict(config),
        "best_checkpoint": checkpoint_meta,
        "evaluations": eval_clean,
        "episodes": [asdict(m) for m in history],
    }
    history_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def train_ppo(
    num_episodes: int = 2000,
    seed: int = 42,
    config: PPOConfig | None = None,
    device: str = "cpu",
    model_save_path: Path = PROJECT_ROOT / "models" / "ppo_race_strategy.pt",
    history_save_path: Path = PROJECT_ROOT / "models" / "ppo_training_history.json",
) -> tuple[PPOAgent, list[PPOEpisodeMetrics], dict[str, dict[str, Any]]]:
    """Train PPOAgent on RaceStrategy-v0 for 2,000 episodes and save best checkpoint."""
    env = RaceStrategyEnv()
    eval_env = RaceStrategyEnv()

    cfg = config if config is not None else PPOConfig(
        state_dim=7,
        action_dim=6,
        hidden_dim=128,
        gamma=0.99,
        gae_lambda=0.95,
        clip_epsilon=0.2,
        lr=3e-4,
        lr_end=1e-5,
        rollout_steps=2000,
        ppo_epochs=10,
        minibatch_size=200,
        value_coef=0.5,
        entropy_coef=0.015,
        entropy_coef_end=0.001,
        max_grad_norm=0.5,
        value_scale=10.0,
        pit_logit_bias=-1.8,
    )
    agent = PPOAgent(config=cfg, seed=seed, device=device)

    eval_seeds = [42 + i for i in range(20)]
    random_eval = evaluate_ppo_suite(eval_env, "random", eval_seeds)
    heuristic_eval = evaluate_ppo_suite(eval_env, "heuristic", eval_seeds)

    print("=" * 82)
    print("TRAINING PROXIMAL POLICY OPTIMIZATION (PPO-CLIP + GAE) ON RaceStrategy-v0")
    print("=" * 82)
    print(f"Device:             {agent.device}")
    print(f"Episodes:           {num_episodes}")
    print(
        f"Architecture:       Actor 7->{cfg.hidden_dim}->{cfg.hidden_dim}->6 (Tanh) | "
        f"Critic 7->{cfg.hidden_dim}->{cfg.hidden_dim}->1 (Tanh)"
    )
    print(
        f"Hyperparameters:    gamma={cfg.gamma}, lambda={cfg.gae_lambda}, clip={cfg.clip_epsilon}, "
        f"lr={cfg.lr}->{cfg.lr_end}, rollout={cfg.rollout_steps}, epochs={cfg.ppo_epochs}, "
        f"mb={cfg.minibatch_size}, ent={cfg.entropy_coef}->{cfg.entropy_coef_end}"
    )
    print(
        f"Random Baseline:    Return = {random_eval['mean_reward']:7.2f} +/- {random_eval['std_reward']:5.2f} "
        f"| Time = {random_eval['mean_time']:7.2f}s"
    )
    print(
        f"Heuristic Baseline: Return = {heuristic_eval['mean_reward']:7.2f} +/- {heuristic_eval['std_reward']:5.2f} "
        f"| Time = {heuristic_eval['mean_time']:7.2f}s"
    )
    print("-" * 82)

    history: list[PPOEpisodeMetrics] = []
    best_eval_return = -float("inf")
    best_meta: dict[str, Any] = {}
    start_time = time.time()

    for ep in range(1, num_episodes + 1):
        progress = float(ep - 1) / float(max(1, num_episodes - 1))
        cur_lr, _ = agent.update_schedules(progress)

        obs, info = env.reset(
            seed=seed * 10_000 + ep,
            options={"starting_compound": TireCompound.MEDIUM},
        )

        ep_reward = 0.0
        done = False
        ep_entropies: list[float] = []
        updated_this_ep = False

        while not done:
            action, log_prob, value, probs_np = agent.act(obs, deterministic=False)
            probs_safe = np.clip(probs_np, 1e-8, 1.0)
            step_entropy = float(-np.sum(probs_safe * np.log(probs_safe)))
            ep_entropies.append(step_entropy)

            next_obs, reward, terminated, truncated, step_info = env.step(action)
            done = bool(terminated or truncated)

            agent.store_transition(
                state=obs,
                action=action,
                log_prob=log_prob,
                reward=float(reward),
                done=done,
                value=value,
            )

            if agent.buffer.is_full:
                last_val = 0.0 if done else agent.get_value(next_obs)
                agent.update(last_value=last_val)
                updated_this_ep = True

            obs = next_obs
            info = step_info
            ep_reward += float(reward)

        if ep == num_episodes and len(agent.buffer) >= cfg.minibatch_size:
            agent.update(last_value=0.0)
            updated_this_ep = True

        is_dnf = bool(info.get("is_puncture", False))
        fia_ok = bool(info.get("valid_strategy", False)) and not is_dnf

        ep_metrics = PPOEpisodeMetrics(
            episode=ep,
            total_reward=ep_reward,
            cumulative_time=float(info["cumulative_time"]),
            laps_completed=int(info["current_lap"]),
            pit_stops=int(info["pit_stops_count"]),
            fia_compliant=fia_ok,
            is_dnf=is_dnf,
            compounds_used=list(info["compounds_used"]),
            entropy=float(np.mean(ep_entropies)) if ep_entropies else 0.0,
            lr=cur_lr,
        )
        history.append(ep_metrics)

        # Evaluate deterministic policy after PPO updates or every 25 episodes
        if ep >= 120 and (updated_this_ep or ep % 25 == 0 or ep == num_episodes):
            ppo_eval = evaluate_ppo_suite(eval_env, "ppo", eval_seeds, agent=agent)
            if (
                ppo_eval["fia_compliance_pct"] == 100.0
                and ppo_eval["dnf_rate_pct"] == 0.0
                and ppo_eval["mean_reward"] > best_eval_return
            ):
                best_eval_return = ppo_eval["mean_reward"]
                best_meta = {
                    "episode": ep,
                    "mean_eval_reward": best_eval_return,
                    "std_eval_reward": ppo_eval["std_reward"],
                    "mean_eval_time": ppo_eval["mean_time"],
                    "mean_pits": ppo_eval["mean_pits"],
                    "fia_compliance_pct": ppo_eval["fia_compliance_pct"],
                    "dnf_rate_pct": ppo_eval["dnf_rate_pct"],
                }
                agent.save(model_save_path, metadata=best_meta)

        if ep % 100 == 0 or ep == 1:
            recent = history[-50:]
            avg_r = float(np.mean([m.total_reward for m in recent]))
            avg_t = float(np.mean([m.cumulative_time for m in recent]))
            avg_ent = float(np.mean([m.entropy for m in recent]))
            fia_r = float(np.mean([100.0 if m.fia_compliant else 0.0 for m in recent]))
            dnf_r = float(np.mean([100.0 if m.is_dnf else 0.0 for m in recent]))
            elapsed = time.time() - start_time
            best_str = f"{best_eval_return:7.2f}" if np.isfinite(best_eval_return) else "   -inf"
            print(
                f"Ep {ep:4d}/{num_episodes} | lr={cur_lr:.2e} | H={avg_ent:.3f} | "
                f"MA50 Return: {avg_r:7.2f} | MA50 Time: {avg_t:7.1f}s | "
                f"FIA: {fia_r:5.1f}% | DNF: {dnf_r:5.1f}% | "
                f"Best Eval: {best_str} ({elapsed:4.1f}s)"
            )

    if model_save_path.exists():
        best_meta = agent.load(model_save_path)
        print("-" * 82)
        print(
            f"[CHECKPOINT] Restored best PPO model from Episode {best_meta.get('episode')} "
            f"(Mean Eval Return: {best_meta.get('mean_eval_reward'):.2f})"
        )
    else:
        best_meta = {"episode": num_episodes}
        agent.save(model_save_path, metadata=best_meta)

    final_ppo_eval = evaluate_ppo_suite(eval_env, "ppo", eval_seeds, agent=agent)
    evaluations = {
        "random": random_eval,
        "heuristic": heuristic_eval,
        "ppo": final_ppo_eval,
    }

    save_ppo_history(
        history=history,
        evaluations=evaluations,
        config=cfg,
        checkpoint_meta=best_meta,
        history_path=history_save_path,
    )
    print(f"[SAVED] Training history -> {history_save_path}")

    return agent, history, evaluations


def main() -> None:
    """Parse CLI arguments and run PPO training and evaluation."""
    parser = argparse.ArgumentParser(description="Train PPO-Clip + GAE on RaceStrategy-v0")
    parser.add_argument("--episodes", type=int, default=2000, help="Number of training episodes")
    parser.add_argument("--seed", type=int, default=42, help="Master random seed")
    parser.add_argument("--device", type=str, default="cpu", help="Compute device (cpu or cuda)")
    parser.add_argument(
        "--model-path",
        type=Path,
        default=PROJECT_ROOT / "models" / "ppo_race_strategy.pt",
        help="Destination checkpoint path",
    )
    parser.add_argument(
        "--history-path",
        type=Path,
        default=PROJECT_ROOT / "models" / "ppo_training_history.json",
        help="Destination training history JSON path",
    )
    args = parser.parse_args()

    agent, _, evaluations = train_ppo(
        num_episodes=args.episodes,
        seed=args.seed,
        device=args.device,
        model_save_path=args.model_path,
        history_save_path=args.history_path,
    )

    eval_env = RaceStrategyEnv()
    ppo_s42, ppo_tele = run_ppo_rollout(eval_env, "ppo", seed=42, agent=agent)
    pit_laps = [t["lap"] for t in ppo_tele if t["is_pit_stop"]]
    pit_details = [
        f"Lap {t['lap']}->{t['post_compound']} ({t['wear_stint_end']*100:.1f}%)"
        for t in ppo_tele
        if t["is_pit_stop"]
    ]

    ev = evaluations["ppo"]
    print("\n" + "=" * 82)
    print("PPO DETERMINISTIC EVALUATION SUMMARY (20 SEEDS: 42..61, argmax)")
    print("=" * 82)
    print(
        f"PPO Agent (20 seeds): Return = {ev['mean_reward']:7.2f} +/- {ev['std_reward']:5.2f} | "
        f"Time = {ev['mean_time']:7.2f} +/- {ev['std_time']:5.2f}s | "
        f"Pits = {ev['mean_pits']:.2f} | FIA = {ev['fia_compliance_pct']:.1f}% | "
        f"DNF = {ev['dnf_rate_pct']:.1f}%"
    )
    print(
        f"Seed 42 Rollout    : Return = {ppo_s42.total_reward:7.2f} | "
        f"Time = {ppo_s42.cumulative_time:7.2f}s | Pits = {ppo_s42.pit_stops} "
        f"({pit_details or pit_laps}) | Compounds = {ppo_s42.compounds_used}"
    )
    print("=" * 82)


if __name__ == "__main__":
    main()
