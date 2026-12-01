"""CLI Entrypoint for the 3-Competitor Pit Wall Live Broadcast UI (`RaceStrategy-v0`).

Races PPO, Double-DQN, and Heurística simultaneously on the same seed.

Examples:
    python scripts/run_pitwall_ui.py --seed 42 --speed 2.0
    python scripts/run_pitwall_ui.py --headless-check
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

# Ensure repository root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main() -> None:
    """Parse CLI options and launch Pit Wall UI (or run headless validation)."""
    parser = argparse.ArgumentParser(
        description="PitWall RL — Interlagos Live Telemetry (PPO vs. Double-DQN vs. Heurística)"
    )
    parser.add_argument("--seed", type=int, default=42, help="Initial evaluation seed (e.g. 42..61)")
    parser.add_argument(
        "--speed",
        type=float,
        default=2.0,
        help="Initial playback speed multiplier (1.0, 2.0, 4.0, 8.0)",
    )
    parser.add_argument("--width", type=int, default=1440, help="Initial window width")
    parser.add_argument("--height", type=int, default=820, help="Initial window height")
    parser.add_argument(
        "--ppo-model",
        type=Path,
        default=PROJECT_ROOT / "models" / "ppo_race_strategy.pt",
        help="Path to trained PPO checkpoint",
    )
    parser.add_argument(
        "--dqn-model",
        type=Path,
        default=PROJECT_ROOT / "models" / "dqn_race_strategy.pt",
        help="Path to trained Double-DQN checkpoint",
    )
    parser.add_argument(
        "--headless-check",
        action="store_true",
        help="Validate 3-competitor loading, synchronized telemetry, and offscreen rendering",
    )
    parser.add_argument(
        "--preview-dir",
        type=Path,
        default=None,
        help="Optional directory to save preview PNG screenshots during --headless-check",
    )
    args = parser.parse_args()

    if args.headless_check:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

    from src.ui.pitwall_app import PitWallApp
    from src.ui.race_playback import RacePlayback

    playback = RacePlayback(
        ppo_checkpoint=args.ppo_model,
        dqn_checkpoint=args.dqn_model,
        seed=args.seed,
        device="cpu",
    )

    if args.headless_check:
        app = PitWallApp(
            playback=playback,
            width=args.width,
            height=args.height,
            initial_speed=args.speed,
            headless=True,
        )
        f_start = playback.get_frame_state()
        app.render_frame(f_start)
        if args.preview_dir is not None:
            app.save_screenshot(args.preview_dir / "pitwall_3cars_lap01.png")

        f_lap10 = playback.seek_to_lap(10, lap_fraction=0.45)
        app.render_frame(f_lap10)
        if args.preview_dir is not None:
            app.save_screenshot(args.preview_dir / "pitwall_3cars_lap10_pack.png")

        f_pit = playback.seek_to_lap(21, lap_fraction=0.86)
        app.render_frame(f_pit)
        if args.preview_dir is not None:
            app.save_screenshot(args.preview_dir / "pitwall_3cars_lap21_pit.png")

        playback.sim_time = playback.max_sim_time
        f_end = playback.get_frame_state()
        app.render_frame(f_end)
        if args.preview_dir is not None:
            app.save_screenshot(args.preview_dir / "pitwall_3cars_lap50_finish.png")

        app.close()

        print("=" * 92)
        print(
            f"PIT WALL 3-COMPETITOR UI HEADLESS CHECK PASSED "
            f"(Seed = {args.seed}, Resolution = {args.width}x{args.height})"
        )
        print("=" * 92)
        for car in sorted(f_end.standings, key=lambda c: c.total_race_time):
            gap = car.total_race_time - f_end.winner.total_race_time
            print(
                f"  P{car.position} {car.display_name:<12} [{car.short_tag:<5}] | "
                f"Time: {car.total_race_time:7.2f}s (+{gap:5.2f}s) | "
                f"Return: {car.total_reward:7.2f} | Pits: {car.pit_stops} {list(car.pit_laps)} | "
                f"Stints: {car.stint_sequence}"
            )
        print("=" * 92)
        return

    app = PitWallApp(
        playback=playback,
        width=args.width,
        height=args.height,
        initial_speed=args.speed,
        headless=False,
    )
    app.run()


if __name__ == "__main__":
    main()
