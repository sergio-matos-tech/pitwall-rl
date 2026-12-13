"""Headless smoke and unit tests for the Phase 2 F1 Broadcast Pit Wall UI (v1)."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import pytest

import src.envs  # noqa: F401
from scripts.benchmark_v1 import run_benchmark
from src.envs.race_v1_config import CompoundV1, TrackStatus
from src.ui.pitwall_v1_ui import PitWallV1App
from src.ui.race_playback_v1 import HIGHLIGHT_SEEDS, RacePlaybackV1

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PPO_CKPT = PROJECT_ROOT / "checkpoints" / "v1_ppo.pt"
DDQN_CKPT = PROJECT_ROOT / "checkpoints" / "v1_ddqn.pt"


@pytest.mark.parametrize("seed", [20003, 20043, 20036])
def test_replay_actions_and_times_match_benchmark(seed: int) -> None:
    benchmark = run_benchmark(PPO_CKPT, DDQN_CKPT, (seed,))
    playback = RacePlaybackV1(PPO_CKPT, DDQN_CKPT, seed=seed, device="cpu")
    for replay_key, benchmark_key in (
        ("ppo", "ppo"), ("double_dqn", "ddqn"), ("heuristic", "heuristic")
    ):
        trace = playback.lap_trace(replay_key)
        race = benchmark[benchmark_key][0]
        assert [lap.action_name for lap in trace] == [lap["action"] for lap in race.laps_log]
        assert [lap.end_cum_time for lap in trace] == [lap["cum_time"] for lap in race.laps_log]
        assert trace[-1].end_cum_time == race.race_time
    if len(benchmark["ppo"][0].laps_log) >= 13:
        frame = playback.seek_to_lap(13, key="ppo")
        assert frame.track.forecast_5lap == benchmark["ppo"][0].laps_log[12]["forecast"]
        assert frame.by_key["ppo"].forecast_5lap == frame.track.forecast_5lap


@pytest.mark.skipif(
    not (PPO_CKPT.exists() and DDQN_CKPT.exists()),
    reason="v1 checkpoints not found",
)
def test_pitwall_v1_headless_renders_multiple_laps_at_1080p() -> None:
    """Verify headless 1080p rendering across >= 6 laps (green, pit box, rain, SC, finish)."""
    playback = RacePlaybackV1(
        ppo_checkpoint=PPO_CKPT,
        ddqn_checkpoint=DDQN_CKPT,
        seed=20003,
        device="cpu",
    )
    app = PitWallV1App(
        playback=playback,
        width=1920,
        height=1080,
        initial_speed=2.0,
        headless=True,
    )

    try:
        # Step through 6 distinct laps including Lap 13 forecast undercut pit stop & Lap 50 finish
        sample_points = [
            (1, 0.25),
            (6, 0.50),
            (13, 0.935),  # PPO in Pit Box swapping to INTER
            (14, 0.50),   # Rain onset
            (17, 0.50),   # VSC lap
            (32, 0.50),   # False-dry lull
            (50, 1.00),   # Checkered flag summary
        ]
        frames_checked = 0
        for lap, frac in sample_points:
            state = playback.seek_to_lap(lap, lap_fraction=frac, key="ppo")
            if lap == 50 and frac >= 1.0:
                playback.sim_time = playback.max_sim_time
                state = playback.get_frame_state()
            app.render_frame(state, dt_anim=1.0 / 60.0)
            arr = app.capture_rgb_array()
            assert arr.shape == (1080, 1920, 3)
            assert arr.dtype == np.uint8
            assert float(arr.std()) > 15.0  # Non-blank rich telemetry frame
            frames_checked += 1

        assert frames_checked >= 5
    finally:
        app.close()


@pytest.mark.skipif(
    not (PPO_CKPT.exists() and DDQN_CKPT.exists()),
    reason="v1 checkpoints not found",
)
def test_pitwall_v1_pit_detour_sc_alert_and_controls() -> None:
    """Verify pit-lane detour state, SC track state, seed cycling, and radio generation."""
    playback = RacePlaybackV1(
        ppo_checkpoint=PPO_CKPT,
        ddqn_checkpoint=DDQN_CKPT,
        seed=20043,
        device="cpu",
    )
    # Lap 45 on seed 20043: PPO takes a cheap 11.0s Safety Car pit stop for INTER
    frame = playback.seek_to_lap(45, lap_fraction=0.935, key="ppo")
    ppo_car = frame.by_key["ppo"]
    assert frame.track.track_status == TrackStatus.SC
    assert frame.track.current_pit_loss_s == pytest.approx(11.0)
    assert ppo_car.in_pit_lane is True
    assert ppo_car.pit_phase == "box"
    assert ppo_car.active_compound == CompoundV1.INTER
    assert len(frame.radio_feed) >= 3

    app = PitWallV1App(playback=playback, width=1920, height=1080, headless=True)
    try:
        app.render_frame(frame)
        arr = app.capture_rgb_array()
        assert arr.shape == (1080, 1920, 3)

        # Interactive controls: forecast toggle, step_lap, cycle_seed
        assert app.show_forecast_overlay is True
        app.trigger_control("toggle_forecast")
        assert app.show_forecast_overlay is False

        app.trigger_control("cycle_seed")
        assert playback.seed == HIGHLIGHT_SEEDS[2]  # 20043 -> 20016
        app.trigger_control("step_lap")
        assert playback.sim_time > 0.0
    finally:
        app.close()


@pytest.mark.skipif(
    not (PPO_CKPT.exists() and DDQN_CKPT.exists()),
    reason="v1 checkpoints not found",
)
def test_pitwall_v1_broadcast_mode_hides_shortcut_bar() -> None:
    """Verify `broadcast_mode=True` hides bottom keyboard controls while live mode shows them."""
    playback = RacePlaybackV1(
        ppo_checkpoint=PPO_CKPT,
        ddqn_checkpoint=DDQN_CKPT,
        seed=20003,
        device="cpu",
    )
    frame = playback.seek_to_lap(13, lap_fraction=0.935, key="ppo")

    live_app = PitWallV1App(
        playback=playback, width=1920, height=1080, headless=True, broadcast_mode=False
    )
    try:
        live_app.render_frame(frame)
        assert len(live_app.circuit.control_rects) >= 7
    finally:
        live_app.close()

    bcast_app = PitWallV1App(
        playback=playback, width=1920, height=1080, headless=True, broadcast_mode=True
    )
    try:
        bcast_app.render_frame(frame)
        assert len(bcast_app.circuit.control_rects) == 0
        arr = bcast_app.capture_rgb_array()
        assert arr.shape == (1080, 1920, 3)
    finally:
        bcast_app.close()
