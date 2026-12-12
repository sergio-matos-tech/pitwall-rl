"""Interactive Live Pit Wall Broadcast CLI for RaceStrategy-v1.

Usage:
    python scripts/run_pitwall_v1.py                    # Default highlight seed 20003
    python scripts/run_pitwall_v1.py --seed 20043       # Safety Car cheap-stop thriller
    python scripts/run_pitwall_v1.py --seed 20016       # Late deluge -> Full Wet
    python scripts/run_pitwall_v1.py --check-headless   # Offscreen 1080p smoke check

Controls:
    [SPACE] Pause / Resume
    [->]    Step +1 Lap
    [1-4]   Playback speed (1x, 2x, 4x, 8x)
    [R]     Restart current seed
    [S]     Cycle highlight seeds (20003 -> 20043 -> 20016)
    [F]     Toggle on-circuit 5-lap weather forecast radar
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ppo",
        type=Path,
        default=PROJECT_ROOT / "checkpoints" / "v1_ppo.pt",
        help="Path to trained v1 PPO checkpoint",
    )
    parser.add_argument(
        "--ddqn",
        type=Path,
        default=PROJECT_ROOT / "checkpoints" / "v1_ddqn.pt",
        help="Path to trained v1 Double-DQN checkpoint",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20003,
        help="Stochastic RaceStrategy-v1 seed (highlights: 20003, 20043, 20016)",
    )
    parser.add_argument("--speed", type=float, default=2.0, help="Initial playback speed")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument(
        "--check-headless",
        action="store_true",
        help="Render 6 sample laps offscreen (SDL_VIDEODRIVER=dummy) and exit",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.check_headless:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

    import src.envs  # noqa: F401
    from src.ui.pitwall_v1_ui import PitWallV1App
    from src.ui.race_playback_v1 import RacePlaybackV1

    playback = RacePlaybackV1(
        ppo_checkpoint=args.ppo,
        ddqn_checkpoint=args.ddqn,
        seed=args.seed,
        device="cpu",
    )
    app = PitWallV1App(
        playback=playback,
        width=args.width,
        height=args.height,
        initial_speed=args.speed,
        headless=args.check_headless,
    )

    if args.check_headless:
        for lap in (1, 13, 14, 32, 45, 50):
            frame = playback.seek_to_lap(lap, lap_fraction=0.92 if lap in (13, 45) else 0.5)
            app.render_frame(frame)
        arr = app.capture_rgb_array()
        app.close()
        print(
            f"[PitWall v1 Headless OK] seed={args.seed} shape={arr.shape} "
            f"winner={frame.winner.display_name}"
        )
        return

    app.run()


if __name__ == "__main__":
    main()
