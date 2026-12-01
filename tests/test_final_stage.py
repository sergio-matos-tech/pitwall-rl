"""Integration and regression tests for PPO pipeline, 4-way benchmark, and 3-car Pit Wall UI."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import pytest

from scripts.compare_agents import evaluate_all_competitors
from scripts.train_ppo import train_ppo
from src.agents.dqn_agent import DQNAgent, DQNConfig
from src.agents.ppo_agent import PPOAgent, PPOConfig
from src.ui.pitwall_app import PitWallApp
from src.ui.race_playback import AVAILABLE_SEEDS, RacePlayback

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PPO_CHECKPOINT = PROJECT_ROOT / "models" / "ppo_race_strategy.pt"
DQN_CHECKPOINT = PROJECT_ROOT / "models" / "dqn_race_strategy.pt"


def test_ppo_short_training_pipeline_smoke(tmp_path: Path) -> None:
    """Verify train_ppo executes end-to-end and saves valid checkpoint and history JSON."""
    model_path = tmp_path / "ppo_smoke.pt"
    hist_path = tmp_path / "ppo_history.json"
    cfg = PPOConfig(
        hidden_dim=32,
        rollout_steps=200,
        ppo_epochs=2,
        minibatch_size=50,
    )
    _, history, evaluations = train_ppo(
        num_episodes=10,
        seed=7,
        config=cfg,
        device="cpu",
        model_save_path=model_path,
        history_save_path=hist_path,
    )
    assert len(history) == 10
    assert model_path.exists() and model_path.stat().st_size > 0
    assert hist_path.exists() and hist_path.stat().st_size > 0
    assert set(evaluations.keys()) == {"random", "heuristic", "ppo"}


def test_race_playback_and_pitwall_headless(tmp_path: Path) -> None:
    """Verify 3-competitor RacePlayback interpolation, Heuristic X-Ray fields, and UI rendering."""
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

    ppo_ckpt = tmp_path / "ppo.pt"
    dqn_ckpt = tmp_path / "dqn.pt"
    PPOAgent(config=PPOConfig(hidden_dim=32), seed=42, device="cpu").save(ppo_ckpt)
    DQNAgent(config=DQNConfig(hidden_dim=32), seed=42, device="cpu").save(dqn_ckpt)

    playback = RacePlayback(
        ppo_checkpoint=ppo_ckpt,
        dqn_checkpoint=dqn_ckpt,
        seed=42,
    )
    f0 = playback.get_frame_state()
    assert len(f0.standings) == 3
    assert set(f0.by_key.keys()) == {"ppo", "double_dqn", "heuristic"}

    assert f0.by_key["ppo"].action_probs is not None
    assert len(f0.by_key["ppo"].action_probs) == 6
    assert f0.by_key["ppo"].state_value is not None

    assert f0.by_key["double_dqn"].q_values is not None
    assert len(f0.by_key["double_dqn"].q_values) == 6
    assert f0.by_key["double_dqn"].max_q is not None

    assert f0.by_key["heuristic"].rule_vector is not None
    assert len(f0.by_key["heuristic"].rule_vector) == 6
    assert sum(f0.by_key["heuristic"].rule_vector) == pytest.approx(1.0)
    assert f0.by_key["heuristic"].rule_tag == "V1-24"

    # Verify all 4 deterministic Heuristic rule branches across the 50-lap trace
    heu_recs = playback._traces["heuristic"]
    assert heu_recs[0].rule_tag == "V1-24"
    assert heu_recs[24].lap == 25 and heu_recs[24].rule_tag == "V==25"
    assert heu_recs[24].rule_vector is not None and heu_recs[24].rule_vector[heu_recs[24].action] == 1.0
    assert heu_recs[30].rule_tag == "V26-44"
    assert heu_recs[44].lap == 45 and heu_recs[44].rule_tag == "V>=45"

    f_step = playback.step_one_lap()
    assert f_step.sim_time > f0.sim_time

    f_seed = playback.cycle_seed()
    assert f_seed.seed == AVAILABLE_SEEDS[1]

    for res_w, res_h in ((1366, 768), (1440, 820)):
        app = PitWallApp(playback=playback, width=res_w, height=res_h, headless=True)
        app.render_frame(f_seed)
        shot = tmp_path / f"shot_{res_w}x{res_h}.png"
        app.save_screenshot(shot)
        app.close()
        assert shot.exists() and shot.stat().st_size > 0


@pytest.mark.skipif(
    not (PPO_CHECKPOINT.exists() and DQN_CHECKPOINT.exists()),
    reason="Trained PPO / Double-DQN checkpoints not yet persisted in models/.",
)
def test_saved_checkpoints_and_cli_headless_check() -> None:
    """Verify 4-competitor benchmark targets and 3-competitor Pit Wall CLI headless check."""
    ppo_agent = PPOAgent(config=PPOConfig(), seed=42, device="cpu")
    ppo_agent.load(PPO_CHECKPOINT)
    dqn_agent = DQNAgent(config=DQNConfig(), seed=42, device="cpu")
    dqn_agent.load(DQN_CHECKPOINT)

    seeds = [42 + i for i in range(20)]
    res = evaluate_all_competitors(
        seeds,
        ppo_agent=ppo_agent,
        double_dqn_agent=dqn_agent,
    )

    assert set(res.keys()) == {"double_dqn", "ppo", "heuristic", "random"}
    assert res["double_dqn"]["fia_compliance_pct"] == 100.0
    assert res["double_dqn"]["dnf_rate_pct"] == 0.0
    assert res["ppo"]["fia_compliance_pct"] == 100.0
    assert res["ppo"]["dnf_rate_pct"] == 0.0
    assert res["double_dqn"]["mean_reward"] > res["heuristic"]["mean_reward"] + 50.0
    assert res["ppo"]["mean_reward"] > res["heuristic"]["mean_reward"] + 50.0

    proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "scripts" / "run_pitwall_ui.py"), "--headless-check"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "PIT WALL 3-COMPETITOR UI HEADLESS CHECK PASSED" in proc.stdout
