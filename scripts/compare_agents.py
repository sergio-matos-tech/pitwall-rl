"""Comparative Benchmark: Double-DQN vs. PPO-Clip + GAE vs. Heuristic vs. Random.

Evaluates the 4 official competitors across 20 fixed seeds (42..61) and reference seed 42:
  1. Double-DQN (Off-Policy, Value-Based — Royal Blue #2563EB)
  2. PPO-Clip + GAE (On-Policy, Actor-Critic — Emerald #00B894)
  3. Heurística 1-Stop (M->H, Domain Expert Rule — Amber #D97706)
  4. Agente Aleatório (Uniform Baseline — Crimson Red #DC2626)

Prints the full comparative benchmark table and generates two 300 DPI presentation figures:
  1. `docs/figures/ppo_vs_dqn_learning_curves.png`
  2. `docs/figures/ppo_vs_dqn_telemetry_comparison.png`
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import sys
from typing import Any

# Ensure repository root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import src.envs  # noqa: F401 - Registers RaceStrategy-v0
from src.agents.dqn_agent import DQNAgent, DQNConfig
from src.agents.ppo_agent import PPOAgent, PPOConfig
from src.envs.race_strategy_env import RaceAction, RaceStrategyEnv, TireCompound

# Consistent Presentation Color Palette (300 DPI White-Background Figures)
COLOR_PPO = "#00B894"            # Emerald
COLOR_PPO_DARK = "#0F766E"
COLOR_PPO_BAND = "#5EEAD4"

COLOR_DOUBLE = "#2563EB"         # Royal Blue
COLOR_DOUBLE_DARK = "#1E3A8A"
COLOR_DOUBLE_BAND = "#93C5FD"

COLOR_HEURISTIC = "#D97706"      # Orange / Amber
COLOR_RANDOM = "#DC2626"         # Crimson Red


def _save_figure_300dpi(fig: plt.Figure, output_path: Path) -> None:
    """Render figure at 300 DPI via memory buffer and atomically write to `output_path`."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=300)
    data = buf.getvalue()
    try:
        output_path.write_bytes(data)
    except OSError:
        output_path.unlink(missing_ok=True)
        output_path.write_bytes(data)


def heuristic_policy(lap_1idx: int) -> int:
    """Expert 1-stop Heuristic Strategy (Medium -> Hard at Lap 25, Push Laps 45-50)."""
    if lap_1idx == 25:
        return int(RaceAction.PIT_HARD)
    if lap_1idx >= 45:
        return int(RaceAction.PUSH)
    return int(RaceAction.BALANCED)


def rollout_competitor(
    env: RaceStrategyEnv,
    competitor: str,
    seed: int,
    ppo_agent: PPOAgent | None = None,
    double_dqn_agent: DQNAgent | None = None,
    gamma: float = 0.99,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Execute one deterministic race rollout for a given competitor and seed."""
    obs, info = env.reset(
        seed=seed,
        options={"starting_compound": TireCompound.MEDIUM},
    )
    rng = np.random.default_rng(seed + 10_000)

    total_reward = 0.0
    discounted_return = 0.0
    gamma_pow = 1.0
    done = False
    lap_idx = 0
    telemetry: list[dict[str, Any]] = []
    stint_sequence: list[str] = [info["current_compound"][0]]

    while not done:
        lap_1idx = lap_idx + 1
        compound_before = info["current_compound"]
        wear_before = float(info["tire_wear"])

        if competitor == "ppo":
            if ppo_agent is None:
                raise ValueError("ppo_agent is required for competitor='ppo'.")
            action = ppo_agent.select_action(obs, eval_mode=True)
        elif competitor in ("double_dqn", "dqn"):
            if double_dqn_agent is None:
                raise ValueError("double_dqn_agent is required for competitor='double_dqn'.")
            action = double_dqn_agent.select_action(obs, eval_mode=True)
        elif competitor == "heuristic":
            action = heuristic_policy(lap_1idx)
        elif competitor == "random":
            action = int(rng.integers(0, env.action_space.n))
        else:
            raise ValueError(f"Unknown competitor: {competitor}")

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
        r_val = float(reward)
        total_reward += r_val
        discounted_return += gamma_pow * r_val
        gamma_pow *= gamma
        done = bool(terminated or truncated)

        if step_info["is_pit_stop"]:
            stint_sequence.append(step_info["current_compound"][0])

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
                "lap_time": float(step_info["lap_time"]),
                "cumulative_time": float(step_info["cumulative_time"]),
                "reward": r_val,
                "is_pit_stop": bool(step_info["is_pit_stop"]),
                "is_puncture": bool(step_info["is_puncture"]),
            }
        )

        obs = next_obs
        info = step_info
        lap_idx += 1

    is_dnf = bool(info.get("is_puncture", False))
    fia_ok = bool(info.get("valid_strategy", False)) and not is_dnf
    pit_laps = [t["lap"] for t in telemetry if t["is_pit_stop"]]

    summary = {
        "seed": seed,
        "total_reward": total_reward,
        "discounted_return": discounted_return,
        "cumulative_time": float(info["cumulative_time"]),
        "laps_completed": int(info["current_lap"]),
        "pit_stops": int(info["pit_stops_count"]),
        "pit_laps": pit_laps,
        "stint_str": "->".join(stint_sequence),
        "fia_compliant": fia_ok,
        "is_dnf": is_dnf,
    }
    return summary, telemetry


def evaluate_all_competitors(
    eval_seeds: list[int],
    ppo_agent: PPOAgent,
    double_dqn_agent: DQNAgent,
) -> dict[str, dict[str, Any]]:
    """Evaluate the 4 official competitors across `eval_seeds`."""
    env = RaceStrategyEnv()
    results: dict[str, dict[str, Any]] = {}

    competitors = ("double_dqn", "ppo", "heuristic", "random")

    for comp in competitors:
        runs: list[dict[str, Any]] = []
        for s in eval_seeds:
            summary, _ = rollout_competitor(
                env,
                competitor=comp,
                seed=s,
                ppo_agent=ppo_agent,
                double_dqn_agent=double_dqn_agent,
            )
            runs.append(summary)

        rewards = np.array([r["total_reward"] for r in runs], dtype=np.float64)
        disc_rewards = np.array([r["discounted_return"] for r in runs], dtype=np.float64)
        times = np.array([r["cumulative_time"] for r in runs], dtype=np.float64)
        pits = np.array([r["pit_stops"] for r in runs], dtype=np.float64)
        fia = np.array([100.0 if r["fia_compliant"] else 0.0 for r in runs], dtype=np.float64)
        dnf = np.array([100.0 if r["is_dnf"] else 0.0 for r in runs], dtype=np.float64)

        stint_display = runs[0]["stint_str"]
        if len(stint_display) > 12:
            stint_display = "Aleatório"

        results[comp] = {
            "mean_reward": float(np.mean(rewards)),
            "std_reward": float(np.std(rewards)),
            "mean_discounted_return": float(np.mean(disc_rewards)),
            "mean_time": float(np.mean(times)),
            "std_time": float(np.std(times)),
            "mean_pits": float(np.mean(pits)),
            "std_pits": float(np.std(pits)),
            "fia_compliance_pct": float(np.mean(fia)),
            "dnf_rate_pct": float(np.mean(dnf)),
            "stint_mode": stint_display,
            "runs": runs,
        }

    return results


def _rolling_stats(
    values: np.ndarray, window: int = 50
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute moving average and rolling standard deviation with `window`."""
    n = len(values)
    ma = np.empty(n - window + 1, dtype=np.float64)
    sd = np.empty(n - window + 1, dtype=np.float64)
    for i in range(n - window + 1):
        seg = values[i : i + window]
        ma[i] = float(np.mean(seg))
        sd[i] = float(np.std(seg))
    x = np.arange(window, n + 1, dtype=np.int32)
    return x, ma, sd


def _block_stats(
    episodes_list: list[dict[str, Any]],
    block_size: int = 50,
) -> tuple[list[float], list[float], list[float]]:
    """Aggregate FIA compliance (%) and completed-race mean time (s) in 50-episode blocks."""
    n_blocks = len(episodes_list) // block_size
    centers: list[float] = []
    fia_pcts: list[float] = []
    mean_times: list[float] = []

    for b in range(n_blocks):
        chunk = episodes_list[b * block_size : (b + 1) * block_size]
        centers.append(float(np.mean([ep["episode"] for ep in chunk])))
        fia_pcts.append(float(np.mean([100.0 if ep["fia_compliant"] else 0.0 for ep in chunk])))
        completed_times = [float(ep["cumulative_time"]) for ep in chunk if not ep["is_dnf"]]
        if completed_times:
            mean_times.append(float(np.mean(completed_times)))
        else:
            mean_times.append(float(np.mean([float(ep["cumulative_time"]) for ep in chunk])))

    return centers, fia_pcts, mean_times


def plot_learning_curves_comparison(
    ppo_history: dict[str, Any],
    double_history: dict[str, Any],
    benchmark: dict[str, dict[str, Any]],
    output_path: Path,
) -> None:
    """Generate `docs/figures/ppo_vs_dqn_learning_curves.png` (300 DPI, 2 side-by-side subplots)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    ppo_eps = ppo_history["episodes"]
    dbl_eps = double_history["episodes"]

    ppo_x, ppo_ma, ppo_sd = _rolling_stats(
        np.array([float(e["total_reward"]) for e in ppo_eps]), window=50
    )
    dbl_x, dbl_ma, dbl_sd = _rolling_stats(
        np.array([float(e["total_reward"]) for e in dbl_eps]), window=50
    )

    ppo_c, ppo_fia, ppo_t = _block_stats(ppo_eps, block_size=50)
    dbl_c, dbl_fia, dbl_t = _block_stats(dbl_eps, block_size=50)

    ppo_ret = benchmark["ppo"]["mean_reward"]
    dbl_ret = benchmark["double_dqn"]["mean_reward"]
    heur_ret = benchmark["heuristic"]["mean_reward"]
    rand_ret = benchmark["random"]["mean_reward"]
    heur_time = benchmark["heuristic"]["mean_time"]

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 10,
            "axes.titlesize": 11.8,
            "axes.labelsize": 10.8,
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.2, 6.5), dpi=300)
    fig.patch.set_facecolor("white")

    # =========================================================================
    # Left Subplot: Cumulative Return Curves (MA50 + Translucent Band)
    # =========================================================================
    ax1.fill_between(
        dbl_x,
        np.clip(dbl_ma - 0.65 * dbl_sd, -645.0, 15.0),
        np.clip(dbl_ma + 0.65 * dbl_sd, -645.0, 15.0),
        color=COLOR_DOUBLE_BAND,
        alpha=0.24,
    )
    ax1.fill_between(
        ppo_x,
        np.clip(ppo_ma - 0.65 * ppo_sd, -645.0, 15.0),
        np.clip(ppo_ma + 0.65 * ppo_sd, -645.0, 15.0),
        color=COLOR_PPO_BAND,
        alpha=0.24,
    )

    ax1.plot(
        dbl_x,
        dbl_ma,
        color=COLOR_DOUBLE,
        linewidth=2.5,
        label=f"Double-DQN — MA50 (Avaliado: {dbl_ret:.2f})",
        zorder=5,
    )
    ax1.plot(
        ppo_x,
        ppo_ma,
        color=COLOR_PPO,
        linewidth=2.6,
        label=f"PPO-Clip + GAE — MA50 (Avaliado: {ppo_ret:.2f})",
        zorder=6,
    )

    ax1.axhline(
        heur_ret,
        color=COLOR_HEURISTIC,
        linestyle="--",
        linewidth=1.9,
        label=f"Heurística 1-Stop (M→H): {heur_ret:.2f}",
        zorder=2,
    )
    ax1.axhline(
        rand_ret,
        color=COLOR_RANDOM,
        linestyle=":",
        linewidth=1.8,
        label=f"Agente Aleatório: {rand_ret:.2f}",
        zorder=2,
    )

    ax1.annotate(
        f"Convergência p/ Estratégia 2-Stop (M→S→S)\n"
        f"Double-DQN ({dbl_ret:.2f}) vs. PPO-Clip + GAE ({ppo_ret:.2f})",
        xy=(1680, dbl_ret),
        xytext=(790, -245),
        arrowprops={"arrowstyle": "->", "color": COLOR_DOUBLE_DARK, "lw": 1.4},
        fontsize=8.8,
        fontweight="bold",
        color="#0F172A",
        bbox={"boxstyle": "round,pad=0.38", "facecolor": "#F8FAFC", "edgecolor": "#94A3B8"},
        zorder=8,
    )

    ax1.set_title(
        "Curvas de Aprendizado: Retorno Acumulado (Double-DQN vs. PPO-Clip + GAE)",
        fontweight="bold",
        pad=10,
    )
    ax1.set_xlabel("Episódio de Treinamento")
    ax1.set_ylabel("Retorno Acumulado ($G_t$)")
    ax1.set_xlim(1, max(len(ppo_eps), len(dbl_eps)))
    ax1.set_ylim(-650.0, 15.0)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(
        loc="lower right",
        bbox_to_anchor=(0.985, 0.13),
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        framealpha=0.97,
        fontsize=8.8,
    )

    # =========================================================================
    # Right Subplot: FIA Compliance (%) & Mean Race Time (s) in 50-Ep Blocks
    # =========================================================================
    ax2_time = ax2.twinx()

    l1 = ax2.plot(
        dbl_c, dbl_fia, color=COLOR_DOUBLE, marker="s", markersize=3.8, linewidth=2.2,
        label="Double-DQN — Conformidade FIA (%)", zorder=5,
    )
    l2 = ax2.plot(
        ppo_c, ppo_fia, color=COLOR_PPO, marker="o", markersize=3.8, linewidth=2.2,
        label="PPO-Clip + GAE — Conformidade FIA (%)", zorder=6,
    )

    l3 = ax2_time.plot(
        dbl_c,
        dbl_t,
        color="#1D4ED8",
        linestyle="--",
        marker="^",
        markersize=4.8,
        markevery=2,
        linewidth=2.2,
        label="Double-DQN — Tempo Médio (s)",
        zorder=4,
    )
    l4 = ax2_time.plot(
        ppo_c,
        ppo_t,
        color="#00A878",
        linestyle="-.",
        marker="D",
        markersize=4.4,
        markevery=2,
        linewidth=2.2,
        label="PPO-Clip + GAE — Tempo Médio (s)",
        zorder=4,
    )
    l5 = ax2_time.axhline(
        heur_time, color=COLOR_HEURISTIC, linestyle=":", linewidth=2.1, alpha=0.95,
        label=f"Heurística 1-Stop ({heur_time:.1f} s)", zorder=2,
    )

    ax2.set_title(
        "Evolução por Blocos (50 Ep.): Regra FIA (%) e Tempo de Corrida (s)",
        fontweight="bold",
        pad=10,
    )
    ax2.set_xlabel("Episódio de Treinamento (Blocos de 50 Episódios)")
    ax2.set_ylabel("Conformidade Regulatória FIA (%)", color="#0F172A")
    ax2_time.set_ylabel("Tempo Médio de Corrida Concluída (s) [Menor é Melhor]", color="#334155")

    ax2.set_xlim(1, max(len(ppo_eps), len(dbl_eps)))
    ax2.set_ylim(-4.0, 108.0)

    all_t = ppo_t + dbl_t
    min_t = min(4555.0, min(min(all_t), heur_time) - 22.0)
    max_t = max(4765.0, max(max(all_t), heur_time + 40.0) + 18.0)
    ax2_time.set_ylim(min_t, max_t)
    ax2.grid(True, linestyle="--", alpha=0.35)

    handles = l1 + l2 + l3 + l4 + [l5]
    labels = [h.get_label() for h in handles]
    leg2 = ax2_time.legend(
        handles,
        labels,
        loc="center right",
        bbox_to_anchor=(0.98, 0.62),
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        framealpha=0.96,
        fontsize=8.5,
    )
    leg2.set_zorder(30)

    fig.suptitle(
        "Comparação Direta de Treinamento — Double-DQN vs. PPO-Clip + GAE em RaceStrategy-v0",
        fontsize=13.2,
        fontweight="bold",
        y=0.97,
    )
    fig.subplots_adjust(left=0.06, right=0.93, bottom=0.11, top=0.87, wspace=0.18)
    _save_figure_300dpi(fig, output_path)
    plt.close(fig)


def _plot_wear_trace_with_pits(
    ax: plt.Axes,
    telemetry: list[dict[str, Any]],
    color: str,
    label: str,
    linestyle: str = "-",
    marker: str = "o",
    linewidth: float = 2.3,
    zorder: int = 4,
) -> None:
    """Plot continuous tire wear (%) curve per stint with vertical drops at pit stops."""
    laps = [t["lap"] for t in telemetry]
    wear_pct = [t["wear_stint_end"] * 100.0 for t in telemetry]

    stint_start = 0
    first_segment = True
    for i in range(len(telemetry)):
        is_end = telemetry[i]["is_pit_stop"] or (i == len(telemetry) - 1)
        if is_end:
            seg_x = laps[stint_start : i + 1]
            seg_y = wear_pct[stint_start : i + 1]
            ax.plot(
                seg_x,
                seg_y,
                color=color,
                linestyle=linestyle,
                linewidth=linewidth,
                marker=marker,
                markersize=3.7,
                label=label if first_segment else None,
                zorder=zorder,
            )
            first_segment = False
            if telemetry[i]["is_pit_stop"] and i + 1 < len(telemetry):
                ax.plot(
                    [laps[i], laps[i]],
                    [wear_pct[i], 0.0],
                    color=color,
                    linestyle=":",
                    linewidth=1.5,
                    alpha=0.85,
                    zorder=zorder - 1,
                )
                ax.plot(
                    [laps[i], laps[i + 1]],
                    [0.0, wear_pct[i + 1]],
                    color=color,
                    linestyle=linestyle,
                    linewidth=linewidth * 0.9,
                    alpha=0.85,
                    zorder=zorder - 1,
                )
                stint_start = i + 1


def plot_telemetry_comparison(
    ppo_agent: PPOAgent,
    double_dqn_agent: DQNAgent,
    output_path: Path,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Generate `docs/figures/ppo_vs_dqn_telemetry_comparison.png` (300 DPI, 3 stacked subplots)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    env = RaceStrategyEnv()

    ppo_sum, ppo_tele = rollout_competitor(env, "ppo", seed=seed, ppo_agent=ppo_agent)
    dbl_sum, dbl_tele = rollout_competitor(
        env, "double_dqn", seed=seed, double_dqn_agent=double_dqn_agent
    )
    heur_sum, heur_tele = rollout_competitor(env, "heuristic", seed=seed)
    rand_sum, _ = rollout_competitor(env, "random", seed=seed)

    laps = np.array([t["lap"] for t in ppo_tele], dtype=np.int32)

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 10,
            "axes.titlesize": 11.4,
            "axes.labelsize": 10.4,
        }
    )

    fig, (ax1, ax2, ax3) = plt.subplots(
        3,
        1,
        figsize=(14.4, 10.6),
        dpi=300,
        sharex=True,
        gridspec_kw={"height_ratios": [1.28, 1.15, 1.02]},
    )
    fig.patch.set_facecolor("white")

    # =========================================================================
    # Subplot 1: Tire Wear (%) — Double-DQN vs. PPO-Clip + GAE vs. Heuristic
    # =========================================================================
    ax1.axhspan(65.0, 105.0, color="#FEE2E2", alpha=0.33, zorder=1)
    ax1.axhline(65.0, color="#DC2626", linestyle=":", linewidth=1.3, alpha=0.85)
    ax1.axhline(72.0, color="#D97706", linestyle="--", linewidth=1.3, alpha=0.85)
    ax1.axhline(80.0, color="#475569", linestyle="-.", linewidth=1.2, alpha=0.75)

    _plot_wear_trace_with_pits(
        ax1,
        heur_tele,
        color=COLOR_HEURISTIC,
        label=f"Heurística 1-Stop ({heur_sum['stint_str']}, Pit V{heur_sum['pit_laps']})",
        linestyle="--",
        marker="^",
        linewidth=2.0,
        zorder=3,
    )
    _plot_wear_trace_with_pits(
        ax1,
        dbl_tele,
        color=COLOR_DOUBLE,
        label=f"Double-DQN ({dbl_sum['stint_str']}, Undercut V{dbl_sum['pit_laps']})",
        linestyle="-",
        marker="s",
        linewidth=2.4,
        zorder=5,
    )
    _plot_wear_trace_with_pits(
        ax1,
        ppo_tele,
        color=COLOR_PPO,
        label=f"PPO-Clip + GAE ({ppo_sum['stint_str']}, Overcut V{ppo_sum['pit_laps']})",
        linestyle="-",
        marker="o",
        linewidth=2.4,
        zorder=6,
    )

    ax1.text(
        49.4,
        109.5,
        "Faixa Tire Cliff: Soft 65% | Med 72% | Hard 80%",
        ha="right",
        va="center",
        fontsize=8.3,
        color="#991B1B",
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FEF2F2", "edgecolor": "#FECACA"},
        zorder=8,
    )

    if len(dbl_sum["pit_laps"]) >= 2 and len(ppo_sum["pit_laps"]) >= 2:
        d_p1, d_p2 = dbl_sum["pit_laps"][0], dbl_sum["pit_laps"][1]
        p_p1, p_p2 = ppo_sum["pit_laps"][0], ppo_sum["pit_laps"][1]
        peak1_y = max(
            dbl_tele[d_p1 - 1]["wear_stint_end"] * 100.0,
            ppo_tele[p_p1 - 1]["wear_stint_end"] * 100.0,
        )
        peak2_y = max(
            dbl_tele[d_p2 - 1]["wear_stint_end"] * 100.0,
            ppo_tele[p_p2 - 1]["wear_stint_end"] * 100.0,
        )
        ax1.annotate(
            f"Pit 1: D-DQN V{d_p1} | PPO V{p_p1}",
            xy=(0.5 * (d_p1 + p_p1), peak1_y + 0.6),
            xytext=(max(d_p1, p_p1) + 1.4, 90.0),
            arrowprops={"arrowstyle": "->", "color": "#1E293B", "lw": 1.3},
            fontsize=8.3,
            fontweight="bold",
            color="#0F172A",
            bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "edgecolor": "#94A3B8", "alpha": 0.96},
            zorder=9,
        )
        ax1.annotate(
            f"Pit 2: D-DQN V{d_p2} | PPO V{p_p2}",
            xy=(0.5 * (d_p2 + p_p2), peak2_y + 0.6),
            xytext=(max(d_p2, p_p2) + 1.4, 90.0),
            arrowprops={"arrowstyle": "->", "color": "#1E293B", "lw": 1.3},
            fontsize=8.3,
            fontweight="bold",
            color="#0F172A",
            bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "edgecolor": "#94A3B8", "alpha": 0.96},
            zorder=9,
        )

    ax1.set_title(
        f"1. Curva de Desgaste dos Pneus (%) e Janelas de Pit Stop (Seed = {seed})",
        fontweight="bold",
    )
    ax1.set_ylabel("Desgaste do Pneu (%)")
    ax1.set_ylim(-4.0, 118.0)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(
        loc="upper left",
        ncol=3,
        fontsize=8.6,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        framealpha=0.95,
    )

    # =========================================================================
    # Subplot 2: Cumulative Time Gap vs. Heuristic (s; negative = faster/ahead)
    # =========================================================================
    heur_cum = np.array([t["cumulative_time"] for t in heur_tele], dtype=np.float64)
    ppo_gap = np.array([t["cumulative_time"] for t in ppo_tele], dtype=np.float64) - heur_cum
    dbl_gap = np.array([t["cumulative_time"] for t in dbl_tele], dtype=np.float64) - heur_cum

    ax2.axhline(
        0.0,
        color=COLOR_HEURISTIC,
        linestyle="--",
        linewidth=2.0,
        label=f"Referência Heurística 1-Stop (0.0s | Total: {heur_sum['cumulative_time']:.2f}s)",
        zorder=2,
    )
    ax2.fill_between(
        laps,
        0.0,
        np.minimum(0.0, dbl_gap),
        color=COLOR_DOUBLE_BAND,
        alpha=0.15,
        zorder=1,
    )
    ax2.plot(
        laps,
        dbl_gap,
        color=COLOR_DOUBLE,
        marker="s",
        markersize=3.6,
        linewidth=2.4,
        label=f"Double-DQN vs. Heurística (Final: {dbl_gap[-1]:+.2f}s | Total: {dbl_sum['cumulative_time']:.2f}s)",
        zorder=5,
    )
    ax2.plot(
        laps,
        ppo_gap,
        color=COLOR_PPO,
        marker="o",
        markersize=3.6,
        linewidth=2.4,
        label=f"PPO-Clip + GAE vs. Heurística (Final: {ppo_gap[-1]:+.2f}s | Total: {ppo_sum['cumulative_time']:.2f}s)",
        zorder=6,
    )

    min_gap = float(min(np.min(ppo_gap), np.min(dbl_gap)))
    max_gap = float(max(np.max(ppo_gap), np.max(dbl_gap), 5.0))
    ax2.set_title(
        "2. Gap Acumulado em Segundos vs. Heurística (Negativo = À Frente / Ganho de Tempo Real)",
        fontweight="bold",
    )
    ax2.set_ylabel("Gap p/ Heurística (s)")
    ax2.set_ylim(min_gap - 10.0, max_gap + 10.0)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(
        loc="lower left",
        fontsize=8.6,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        framealpha=0.95,
    )

    # =========================================================================
    # Subplot 3: Action Sequence A_t (Double-DQN vs. PPO-Clip + GAE vs. Heuristic)
    # =========================================================================
    heur_act = np.array([t["action"] for t in heur_tele], dtype=np.float64)
    dbl_act = np.array([t["action"] for t in dbl_tele], dtype=np.float64)
    ppo_act = np.array([t["action"] for t in ppo_tele], dtype=np.float64)

    action_labels = [
        "PUSH (0)",
        "BALANCED (1)",
        "CONSERVE (2)",
        "PIT_SOFT (3)",
        "PIT_MEDIUM (4)",
        "PIT_HARD (5)",
    ]

    ax3.step(
        laps, heur_act - 0.14, where="mid", color=COLOR_HEURISTIC, linestyle="--", lw=1.6, alpha=0.82, zorder=3
    )
    ax3.scatter(
        laps, heur_act - 0.14, color=COLOR_HEURISTIC, marker="^", s=26, label="Heurística 1-Stop ($A_t$)", zorder=4
    )

    ax3.step(laps, dbl_act, where="mid", color=COLOR_DOUBLE, lw=1.8, alpha=0.88, zorder=5)
    ax3.scatter(laps, dbl_act, color=COLOR_DOUBLE, marker="s", s=30, label="Double-DQN ($A_t$)", zorder=6)

    ax3.step(laps, ppo_act + 0.14, where="mid", color=COLOR_PPO, lw=1.8, alpha=0.92, zorder=7)
    ax3.scatter(laps, ppo_act + 0.14, color=COLOR_PPO, marker="o", s=32, label="PPO-Clip + GAE ($A_t$)", zorder=8)

    ax3.set_title(
        "3. Sequência de Ações ($A_t$): Double-DQN vs. PPO-Clip + GAE vs. Heurística",
        fontweight="bold",
    )
    ax3.set_xlabel("Volta da Corrida ($t \\in \\{1, \\dots, 50\\}$)")
    ax3.set_ylabel("Ação Escolhida ($A_t$)")
    ax3.set_yticks(range(6))
    ax3.set_yticklabels(action_labels, fontsize=8.8)
    ax3.set_ylim(-0.65, 5.65)
    ax3.set_xlim(1, 50)
    ax3.set_xticks([1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50])
    ax3.grid(True, linestyle="--", alpha=0.35)
    ax3.legend(
        loc="upper right",
        ncol=3,
        fontsize=8.6,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        framealpha=0.95,
    )

    fig.suptitle(
        f"Comparação de Telemetria em Corrida — Double-DQN vs. PPO-Clip + GAE vs. Heurística (50 Voltas, Seed = {seed})",
        fontsize=13.2,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.06, top=0.92, hspace=0.24)
    _save_figure_300dpi(fig, output_path)
    plt.close(fig)

    return {
        "double_dqn": dbl_sum,
        "ppo": ppo_sum,
        "heuristic": heur_sum,
        "random": rand_sum,
    }


def print_benchmark_table(
    benchmark: dict[str, dict[str, Any]],
    seed42_summary: dict[str, dict[str, Any]],
) -> None:
    """Print complete 4-competitor benchmark table across 20 seeds and reference seed 42."""
    print("\n" + "=" * 106)
    print("BENCHMARK COMPARATIVO FINAL — 4 COMPETIDORES OFICIAIS NAS 20 SEEDS (42..61, MODO DETERMINÍSTICO)")
    print("=" * 106)
    header = (
        f"{'Competidor':<28} | {'Retorno (Média ± DP)':<22} | "
        f"{'Tempo Total (s)':<20} | {'Pits':<5} | {'Stints':<9} | {'FIA (%)':<7} | {'DNF (%)':<7}"
    )
    print(header)
    print("-" * 106)

    rows = [
        ("double_dqn", "Double-DQN (Off-Policy)"),
        ("ppo", "PPO-Clip + GAE (On-Policy)"),
        ("heuristic", "Heurística 1-Stop (M->H)"),
        ("random", "Agente Aleatório (Random)"),
    ]
    for key, name in rows:
        ev = benchmark[key]
        print(
            f"{name:<28} | {ev['mean_reward']:8.2f} ± {ev['std_reward']:6.2f}     | "
            f"{ev['mean_time']:7.2f} ± {ev['std_time']:6.2f}   | "
            f"{ev['mean_pits']:4.2f}  | {ev['stint_mode']:<9} | "
            f"{ev['fia_compliance_pct']:6.1f}% | {ev['dnf_rate_pct']:6.1f}%"
        )
    print("-" * 106)

    heur_t42 = seed42_summary["heuristic"]["cumulative_time"]
    print("CORRIDA DE REFERÊNCIA (SEED = 42):")
    for key, name in rows:
        s42 = seed42_summary[key]
        gap_heur = s42["cumulative_time"] - heur_t42
        print(
            f"  • {name:<28}: Retorno = {s42['total_reward']:7.2f} | "
            f"Tempo = {s42['cumulative_time']:7.2f}s ({gap_heur:+6.2f}s vs Heur.) | "
            f"Pits = {s42['pit_stops']} (Voltas {s42['pit_laps']}) | Stints = {s42['stint_str']}"
        )
    print("=" * 106)


def main() -> None:
    """Load Double-DQN and PPO checkpoints/histories, run 4-way benchmark, and save 300-DPI figures."""
    parser = argparse.ArgumentParser(
        description="Compare Double-DQN vs. PPO-Clip + GAE vs. Heuristic vs. Random"
    )
    parser.add_argument(
        "--ppo-model",
        type=Path,
        default=PROJECT_ROOT / "models" / "ppo_race_strategy.pt",
    )
    parser.add_argument(
        "--dqn-model",
        type=Path,
        default=PROJECT_ROOT / "models" / "dqn_race_strategy.pt",
    )
    parser.add_argument(
        "--ppo-history",
        type=Path,
        default=PROJECT_ROOT / "models" / "ppo_training_history.json",
    )
    parser.add_argument(
        "--dqn-history",
        type=Path,
        default=PROJECT_ROOT / "models" / "dqn_training_history.json",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=PROJECT_ROOT / "docs" / "figures",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ppo_agent = PPOAgent(config=PPOConfig(), seed=42, device="cpu")
    ppo_agent.load(args.ppo_model)

    double_dqn_agent = DQNAgent(config=DQNConfig(), seed=42, device="cpu")
    double_dqn_agent.load(args.dqn_model)

    ppo_history = json.loads(args.ppo_history.read_text(encoding="utf-8"))
    double_history = json.loads(args.dqn_history.read_text(encoding="utf-8"))

    eval_seeds = [42 + i for i in range(20)]
    benchmark = evaluate_all_competitors(
        eval_seeds,
        ppo_agent=ppo_agent,
        double_dqn_agent=double_dqn_agent,
    )

    fig_curves = args.figures_dir / "ppo_vs_dqn_learning_curves.png"
    fig_telemetry = args.figures_dir / "ppo_vs_dqn_telemetry_comparison.png"

    plot_learning_curves_comparison(
        ppo_history, double_history, benchmark, fig_curves
    )
    print(f"[SAVED] {fig_curves}")

    seed42_summary = plot_telemetry_comparison(
        ppo_agent, double_dqn_agent, fig_telemetry, seed=args.seed
    )
    print(f"[SAVED] {fig_telemetry}")

    print_benchmark_table(benchmark, seed42_summary)


if __name__ == "__main__":
    main()
