"""Headless 60 FPS 1080p H.264 MP4 Video & Screenshot Exporter for PitWall RL v2.

Renders `PitWallV1App` offscreen (`SDL_VIDEODRIVER=dummy`) at native `1920x1080`,
60 FPS and streams RGB frames directly into H.264 (`libx264`, `yuv420p`) via
`imageio-ffmpeg`.

Usage:
    # Record a single race MP4 (default seed 20003, 40.0s @ 60 FPS)
    python scripts/record_pitwall_v1_video.py --seed 20003 --duration 40 \
        --out docs/videos/pitwall_v1_seed20003.mp4

    # Record both Phase 2 highlight MP4s + both 1080p showcase PNG screenshots
    python scripts/record_pitwall_v1_video.py --phase2-bundle
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time

# Force headless SDL video driver before importing pygame
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import imageio_ffmpeg
import pygame
import numpy as np
from PIL import Image

import src.envs  # noqa: F401
from src.envs.race_v1_config import TrackStatus
from src.ui.pitwall_v1_ui import PitWallV1App
from src.ui.race_playback_v1 import RacePlaybackV1


def build_adaptive_schedule(
    playback: RacePlaybackV1,
    total_duration_s: float = 40.0,
    fps: int = 60,
    start_hold_s: float = 0.45,
    finish_freeze_s: float = 2.50,
) -> list[tuple[float, float]]:
    """Build `(sim_time, ui_speed_badge)` per frame with smooth drama slow-motion.

    Slows down smoothly during PPO pit-lane detours, rain onsets, and Safety Car
    windows so cars visibly peel into the pit box, pause at `BOX 2.4s`, swap tire
    ring colors, and rejoin after S do Senna, while cruising briskly through
    steady green stints to hit `total_duration_s` exact wall-clock length.
    """
    t_max = playback.max_sim_time
    n_start = max(1, int(round(start_hold_s * fps)))
    n_freeze = max(1, int(round(finish_freeze_s * fps)))
    n_total = max(n_start + n_freeze + 60, int(round(total_duration_s * fps)))
    n_motion = n_total - n_start - n_freeze

    # Discretize [0, t_max] on a fine grid and assign drama attention weights
    grid_n = 4000
    t_grid = np.linspace(0.0, t_max, grid_n)
    weight = np.ones(grid_n, dtype=np.float64)

    ppo_recs = playback.lap_trace("ppo")
    heu_recs = playback.lap_trace("heuristic")

    # Launch lap 1 slightly slower
    if ppo_recs:
        l1_end = ppo_recs[0].end_cum_time
        weight[t_grid <= l1_end] = np.maximum(weight[t_grid <= l1_end], 2.2)

    # Strong slow-motion focus around PPO pit-lane detours
    for idx, rec in enumerate(ppo_recs):
        if rec.is_pit_stop:
            t_in = rec.start_cum_time + 0.78 * rec.lap_time
            t_out = rec.end_cum_time + 16.0
            mask = (t_grid >= t_in) & (t_grid <= t_out)
            weight[mask] = np.maximum(weight[mask], 5.2)
        if rec.track_status != TrackStatus.GREEN:
            mask = (t_grid >= rec.start_cum_time) & (t_grid <= rec.end_cum_time)
            weight[mask] = np.maximum(weight[mask], 2.0)

    # Moderate focus on Heuristic rain/pit drama
    for rec in heu_recs:
        if rec.is_pit_stop:
            t_in = rec.start_cum_time + 0.80 * rec.lap_time
            t_out = rec.end_cum_time + 10.0
            mask = (t_grid >= t_in) & (t_grid <= t_out)
            weight[mask] = np.maximum(weight[mask], 2.6)

    # Smooth weights with a wide Hanning window for buttery camera speed transitions
    win = np.hanning(141)
    win /= win.sum()
    smooth_w = np.convolve(np.pad(weight, (70, 70), mode="edge"), win, mode="valid")

    cum_w = np.concatenate([[0.0], np.cumsum(0.5 * (smooth_w[:-1] + smooth_w[1:]))])
    cum_w /= cum_w[-1]
    t_samples = np.concatenate([[0.0], t_grid[1:]])

    u_frames = np.linspace(0.0, 1.0, n_motion + 1)[1:]
    sim_times = np.interp(u_frames, cum_w, t_samples)

    # Map instantaneous sim-seconds/real-second to nearest broadcast speed badge
    dt_real = 1.0 / float(fps)
    schedule: list[tuple[float, float]] = [(0.0, 2.0)] * n_start
    prev_t = 0.0
    for st in sim_times:
        rate = (st - prev_t) / max(1e-6, dt_real)
        mult_raw = rate / RacePlaybackV1.BASE_SIM_RATE
        badge = min((1.0, 2.0, 4.0, 8.0), key=lambda b: abs(b - mult_raw))
        schedule.append((float(min(t_max, st)), badge))
        prev_t = float(st)

    schedule.extend([(float(t_max), 1.0)] * n_freeze)
    return schedule


def record_mp4(
    seed: int,
    output_path: Path,
    ppo_checkpoint: Path,
    ddqn_checkpoint: Path,
    duration_s: float = 40.0,
    freeze_s: float = 2.5,
    fps: int = 60,
    size: tuple[int, int] = (1920, 1080),
) -> dict[str, object]:
    """Render full 50-lap race offscreen at 1080p60 and encode H.264 `.mp4`."""
    t0 = time.time()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    playback = RacePlaybackV1(
        ppo_checkpoint=ppo_checkpoint,
        ddqn_checkpoint=ddqn_checkpoint,
        seed=seed,
        device="cpu",
    )
    app = PitWallV1App(
        playback=playback,
        width=size[0],
        height=size[1],
        initial_speed=2.0,
        headless=True,
        broadcast_mode=True,
    )

    schedule = build_adaptive_schedule(
        playback=playback,
        total_duration_s=duration_s,
        fps=fps,
        finish_freeze_s=freeze_s,
    )

    writer = imageio_ffmpeg.write_frames(
        str(output_path),
        size=size,
        fps=fps,
        codec="libx264",
        pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p",
        macro_block_size=8,
        output_params=["-crf", "18", "-preset", "fast", "-movflags", "+faststart"],
    )
    writer.send(None)

    dt_anim = 1.0 / float(fps)
    try:
        for sim_t, badge_spd in schedule:
            playback.sim_time = sim_t
            app.speed_mult = badge_spd
            frame_state = playback.get_frame_state()
            app.render_frame(frame_state, dt_anim=dt_anim)
            rgb = app.capture_rgb_array()
            writer.send(np.ascontiguousarray(rgb))
    finally:
        writer.close()
        app.close()

    elapsed = time.time() - t0
    n_frames = len(schedule)
    actual_dur = n_frames / float(fps)
    size_mb = output_path.stat().st_size / (1024.0 * 1024.0)

    print(
        f"[MP4 Exported] {output_path} | seed={seed} | {size[0]}x{size[1]} @ {fps}fps | "
        f"frames={n_frames} ({actual_dur:.2f}s) | {size_mb:.2f} MB | wall={elapsed:.1f}s",
        flush=True,
    )
    return {
        "path": output_path,
        "seed": seed,
        "frames": n_frames,
        "fps": fps,
        "duration_s": actual_dur,
        "size_mb": size_mb,
    }


def export_dramatic_screenshot(
    seed: int,
    lap_1idx: int,
    lap_fraction: float,
    output_path: Path,
    ppo_checkpoint: Path,
    ddqn_checkpoint: Path,
    size: tuple[int, int] = (1920, 1080),
    anim_clock_s: float = 2.4,
) -> Path:
    """Render a single 1920x1080 dramatic broadcast frame and save as PNG."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    playback = RacePlaybackV1(
        ppo_checkpoint=ppo_checkpoint,
        ddqn_checkpoint=ddqn_checkpoint,
        seed=seed,
        device="cpu",
    )
    app = PitWallV1App(
        playback=playback,
        width=size[0],
        height=size[1],
        initial_speed=1.0,
        headless=True,
        broadcast_mode=True,
    )
    app.anim_clock_s = anim_clock_s
    frame = playback.seek_to_lap(lap_1idx, lap_fraction=lap_fraction, key="ppo")
    app.render_frame(frame, dt_anim=0.0)
    rgb = app.capture_rgb_array()
    app.close()

    Image.fromarray(rgb, mode="RGB").save(output_path, format="PNG")
    print(f"[PNG Exported] {output_path} (seed={seed}, L{lap_1idx} @ {lap_fraction:.2f})", flush=True)
    return output_path


def export_rain_undercut_crop(
    output_path: Path, ppo_checkpoint: Path, ddqn_checkpoint: Path
) -> None:
    """Render the launch preview from the annotated lap-13 PPO replay."""
    playback = RacePlaybackV1(ppo_checkpoint, ddqn_checkpoint, seed=20003, device="cpu")
    app = PitWallV1App(playback, width=1920, height=1080, headless=True, broadcast_mode=True)
    try:
        frame = playback.seek_to_lap(13, lap_fraction=0.935, key="ppo")
        app.render_frame(frame, dt_anim=0.0)
        view = pygame.Surface((1120, 392))
        view.fill((12, 20, 33))
        crop = app.screen.subsurface(pygame.Rect(690, 365, 280, 350))
        view.blit(crop, (20, 20))
        pygame.draw.rect(view, (58, 87, 104), (20, 20, 280, 350), width=1)
        pygame.draw.line(view, (69, 220, 174), (194, 291), (269, 291), width=2)
        pygame.draw.circle(view, (69, 220, 174), (184, 291), 10, width=2)

        def label(value: str, pos: tuple[int, int], size: int, *, accent: bool = False) -> None:
            font_path = pygame.font.match_font("segoeui,dejavusans", bold=accent)
            font = pygame.font.Font(font_path, size)
            color = (95, 239, 190) if accent else (229, 238, 250)
            view.blit(font.render(value, True, color), pos)

        ppo = playback.lap_trace("ppo")
        label("INTERLAGOS  /  REPLAY 20003", (335, 32), 22, accent=True)
        label("PPO pits one lap before the rain", (335, 68), 41, accent=True)
        pygame.draw.line(view, (58, 87, 104), (335, 132), (1078, 132))
        label("LAP 13   BOX FOR INTERMEDIATES", (335, 155), 25, accent=True)
        label(f"Track {ppo[12].wetness:.0%} wet  ·  PPO’s noisy forecast: {ppo[12].forecast_5lap:.3f}",
              (335, 196), 25)
        label("LAP 14   RAIN ARRIVES", (335, 254), 25, accent=True)
        label(f"Track {ppo[13].wetness:.0%} wet  ·  PPO starts the lap on INTER", (335, 295), 25)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        pygame.image.save(view, str(output_path))
    finally:
        app.close()
    print(f"[PNG Exported] {output_path}", flush=True)


def run_phase2_bundle(
    ppo_checkpoint: Path,
    ddqn_checkpoint: Path,
    videos_dir: Path,
    figures_dir: Path,
    duration_s: float = 40.0,
    fps: int = 60,
) -> None:
    """Generate both Phase 2 showcase MP4s and both 1080p PNG screenshots."""
    # 1. Screenshots first for instant visual inspection
    # Seed 20003 Lap 13 (u=0.935): PPO paused in Pit Box fitting INTER 1 lap before rain!
    export_dramatic_screenshot(
        seed=20003,
        lap_1idx=13,
        lap_fraction=0.935,
        output_path=figures_dir / "pitwall_v1_rain_undercut.png",
        ppo_checkpoint=ppo_checkpoint,
        ddqn_checkpoint=ddqn_checkpoint,
    )
    # Seed 20043 Lap 45 (u=0.935): Safety Car deployed (11.0s loss) + rain + PPO in Pit Box!
    export_dramatic_screenshot(
        seed=20043,
        lap_1idx=45,
        lap_fraction=0.935,
        output_path=figures_dir / "pitwall_v1_sc_window.png",
        ppo_checkpoint=ppo_checkpoint,
        ddqn_checkpoint=ddqn_checkpoint,
        anim_clock_s=1.25,
    )

    # 2. Full 60 FPS 1080p MP4 videos
    record_mp4(
        seed=20003,
        output_path=videos_dir / "pitwall_v1_seed20003.mp4",
        ppo_checkpoint=ppo_checkpoint,
        ddqn_checkpoint=ddqn_checkpoint,
        duration_s=duration_s,
        fps=fps,
    )
    record_mp4(
        seed=20043,
        output_path=videos_dir / "pitwall_v1_seed20043.mp4",
        ppo_checkpoint=ppo_checkpoint,
        ddqn_checkpoint=ddqn_checkpoint,
        duration_s=duration_s,
        fps=fps,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ppo",
        type=Path,
        default=PROJECT_ROOT / "checkpoints" / "v1_ppo.pt",
    )
    parser.add_argument(
        "--ddqn",
        type=Path,
        default=PROJECT_ROOT / "checkpoints" / "v1_ddqn.pt",
    )
    parser.add_argument("--seed", type=int, default=20003)
    parser.add_argument(
        "--duration",
        type=float,
        default=40.0,
        help="Target MP4 duration in seconds (includes 2.5s Lap 50 freeze-frame)",
    )
    parser.add_argument("--freeze", type=float, default=2.5)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument(
        "--out",
        type=Path,
        default=PROJECT_ROOT / "docs" / "videos" / "pitwall_v1_seed20003.mp4",
    )
    parser.add_argument(
        "--phase2-bundle",
        action="store_true",
        help="Export both Phase 2 MP4 clips (20003 & 20043) and both 1080p PNG screenshots",
    )
    parser.add_argument(
        "--screenshots-only",
        action="store_true",
        help="Export only the two 1080p PNG screenshots for quick visual QA",
    )
    parser.add_argument("--rain-undercut-crop", action="store_true", help="Export only the README preview PNG.")
    parser.add_argument(
        "--videos-dir",
        type=Path,
        default=PROJECT_ROOT / "docs" / "videos",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=PROJECT_ROOT / "docs" / "figures",
    )
    args = parser.parse_args()

    if args.rain_undercut_crop:
        export_rain_undercut_crop(
            args.figures_dir / "pitwall_v1_rain_undercut_crop.png", args.ppo, args.ddqn
        )
        return

    if args.screenshots_only:
        export_dramatic_screenshot(
            seed=20003,
            lap_1idx=13,
            lap_fraction=0.935,
            output_path=args.figures_dir / "pitwall_v1_rain_undercut.png",
            ppo_checkpoint=args.ppo,
            ddqn_checkpoint=args.ddqn,
        )
        export_dramatic_screenshot(
            seed=20043,
            lap_1idx=45,
            lap_fraction=0.935,
            output_path=args.figures_dir / "pitwall_v1_sc_window.png",
            ppo_checkpoint=args.ppo,
            ddqn_checkpoint=args.ddqn,
            anim_clock_s=1.25,
        )
        return

    if args.phase2_bundle:
        run_phase2_bundle(
            ppo_checkpoint=args.ppo,
            ddqn_checkpoint=args.ddqn,
            videos_dir=args.videos_dir,
            figures_dir=args.figures_dir,
            duration_s=args.duration,
            fps=args.fps,
        )
        return

    record_mp4(
        seed=args.seed,
        output_path=args.out,
        ppo_checkpoint=args.ppo,
        ddqn_checkpoint=args.ddqn,
        duration_s=args.duration,
        freeze_s=args.freeze,
        fps=args.fps,
    )


if __name__ == "__main__":
    main()
