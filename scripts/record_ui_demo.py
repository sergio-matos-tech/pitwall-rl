"""Deterministic Offscreen Recorder for the Pit Wall Live Telemetry UI (`seed = 42`).

Renders the synchronized 3-competitor Interlagos race (PPO vs. Double-DQN vs. Heurística)
directly via `PitWallApp` (`SDL_VIDEODRIVER=dummy`) at native `1366x768`, following a
curated ~20-second presentation timeline:
  - Grid launch (Lap 1)
  - Fast stint progression (Laps 2-19)
  - Slow-motion Pit Window 1: Double-DQN Undercut (V21), PPO Overcut (V22), Heuristic Pit (V25)
  - Fast stint 2 progression (Laps 26-34)
  - Slow-motion Pit Window 2: Double-DQN (V36) vs. PPO (V37)
  - Final sprint to checkered flag (Laps 39-50)
  - End-of-Race classification banner hold (~3.5s)

Outputs:
  1. Versioned animated GIF: `docs/figures/pitwall_ui_demo.gif` (`960x540`, LANCZOS,
     global 256-color palette without dithering noise, guaranteed < 7.5 MB).
  2. Optional HD MP4: `.local_vault/pitwall_ui_demo.mp4` (`1366x768`) when `cv2` or
     `imageio`+`ffmpeg` is available in the environment (gracefully skipped otherwise).
"""

from __future__ import annotations

import argparse
import io
import os
from pathlib import Path
import shutil
import sys

# Force deterministic headless SDL driver before importing pygame
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from PIL import Image
import pygame

from src.ui.pitwall_app import PitWallApp
from src.ui.race_playback import RacePlayback

MAX_GIF_BYTES = int(7.5 * 1024 * 1024)  # Strict 7.5 MB ceiling for instant GitHub load


def _surface_to_rgb_image(surface: pygame.Surface) -> Image.Image:
    """Convert a Pygame RGB surface to a Pillow RGB Image."""
    raw_bytes = pygame.image.tobytes(surface, "RGB")
    w, h = surface.get_size()
    return Image.frombytes("RGB", (w, h), raw_bytes)


def _build_timeline(playback: RacePlayback, fps: int) -> list[tuple[float, float, int]]:
    """Construct `(sim_time, ui_speed_badge, duration_ms)` schedule (~20.4s total)."""
    dbl_recs = playback._traces["double_dqn"]
    ppo_recs = playback._traces["ppo"]
    heu_recs = playback._traces["heuristic"]
    t_max = playback.max_sim_time

    # Key race timestamps on Seed 42
    t_lap1_end = dbl_recs[0].end_cum_time
    t_pit1_start = dbl_recs[19].start_cum_time + 0.35 * dbl_recs[19].lap_time   # Mid Lap 20
    t_pit1_rl_end = ppo_recs[21].end_cum_time + 12.0                            # Post PPO V22 out-lap
    t_heu25_start = heu_recs[24].start_cum_time + 0.45 * heu_recs[24].lap_time  # Heurística V25 approach
    t_heu25_end = heu_recs[24].end_cum_time + 8.0                               # Heurística V25 exit
    t_pit2_start = dbl_recs[34].start_cum_time + 0.45 * dbl_recs[34].lap_time   # Mid Lap 35
    t_pit2_end = ppo_recs[36].end_cum_time + 12.0                               # Post PPO V37 out-lap

    frame_ms = int(round(1000.0 / float(fps)))

    # Segments: (t_start, t_end, real_seconds, ui_speed_mult)
    segments: list[tuple[float, float, float, float]] = [
        (0.0, t_lap1_end, 0.85, 2.0),             # Lap 1 launch (~0.85s)
        (t_lap1_end, t_pit1_start, 3.60, 8.0),    # Laps 2-20 fast sprint (~3.6s)
        (t_pit1_start, t_pit1_rl_end, 3.30, 1.0), # Pit 1 duel: D-DQN V21 vs PPO V22 (~3.3s)
        (t_pit1_rl_end, t_heu25_start, 0.80, 4.0),# Transition to Heuristic V25 (~0.8s)
        (t_heu25_start, t_heu25_end, 1.35, 1.0),  # Heuristic V25 Pit Hard (~1.35s)
        (t_heu25_end, t_pit2_start, 2.10, 8.0),   # Laps 26-35 fast stint 2 (~2.1s)
        (t_pit2_start, t_pit2_end, 2.90, 1.0),    # Pit 2 duel: D-DQN V36 vs PPO V37 (~2.9s)
        (t_pit2_end, t_max, 2.40, 8.0),           # Laps 38-50 sprint + Heur. V>=45 PUSH (~2.4s)
    ]

    schedule: list[tuple[float, float, int]] = [(0.0, 2.0, 320)]  # Brief grid hold at start
    for seg_start, seg_end, real_dur, badge_speed in segments:
        if seg_end <= seg_start:
            continue
        n_frames = max(2, int(round(real_dur * fps)))
        times = np.linspace(seg_start, seg_end, n_frames + 1)[1:]
        for t_val in times:
            schedule.append((float(min(t_max, t_val)), badge_speed, frame_ms))

    # Final Lap 50 Finish Banner frozen hold (~3.5s)
    schedule.append((t_max, 1.0, 3500))
    return schedule


def _encode_gif_bytes(
    rgb_frames: list[Image.Image],
    durations_ms: list[int],
    target_size: tuple[int, int],
) -> bytes:
    """Downsample frames with LANCZOS and encode an optimized, speckle-free GIF89a."""
    resized = [
        im.resize(target_size, resample=Image.Resampling.LANCZOS) for im in rgb_frames
    ]

    # Build a representative multi-phase composite (start, pit box alert, cliff red, finish banner)
    # using 255 colors so index 255 is reserved for lossless inter-frame delta transparency.
    n = len(resized)
    sample_indices = sorted(
        {0, n // 4, int(n * 0.36), n // 2, int(n * 0.72), max(0, n - 3), n - 1}
    )
    tw, th = target_size
    strip = Image.new("RGB", (tw, th * len(sample_indices)))
    for idx_pos, frame_idx in enumerate(sample_indices):
        strip.paste(resized[frame_idx], (0, idx_pos * th))

    palette_255 = strip.quantize(
        colors=255,
        method=Image.Quantize.MEDIANCUT,
        dither=Image.Dither.NONE,
    )
    raw_pal = list(palette_255.getpalette() or [])
    if len(raw_pal) < 768:
        raw_pal.extend([0] * (768 - len(raw_pal)))

    quantized_arrays = [
        np.asarray(
            im.quantize(palette=palette_255, dither=Image.Dither.NONE), dtype=np.uint8
        )
        for im in resized
    ]

    delta_frames: list[Image.Image] = []
    for idx, cur_arr in enumerate(quantized_arrays):
        if idx == 0:
            out_arr = cur_arr
        else:
            prev_arr = quantized_arrays[idx - 1]
            out_arr = np.where(cur_arr == prev_arr, np.uint8(255), cur_arr)
        p_img = Image.fromarray(out_arr, mode="P")
        p_img.putpalette(raw_pal)
        p_img.info["transparency"] = 255
        delta_frames.append(p_img)

    buf = io.BytesIO()
    delta_frames[0].save(
        buf,
        format="GIF",
        save_all=True,
        append_images=delta_frames[1:],
        duration=durations_ms,
        loop=0,
        optimize=True,
        disposal=1,
        transparency=255,
    )
    return buf.getvalue()


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write binary payload safely on Windows/OneDrive paths."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.write_bytes(data)
    except OSError:
        path.unlink(missing_ok=True)
        path.write_bytes(data)


def _try_export_optional_mp4(
    rgb_frames: list[Image.Image],
    durations_ms: list[int],
    mp4_path: Path,
    fps: int = 24,
) -> bool:
    """Export optional 1366x768 MP4 if `cv2` or `imageio`+`ffmpeg` is installed."""
    frame_unit_ms = 1000.0 / float(fps)

    try:
        import cv2  # type: ignore[import-not-found]

        mp4_path.parent.mkdir(parents=True, exist_ok=True)
        w, h = rgb_frames[0].size
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(mp4_path), fourcc, float(fps), (w, h))
        if writer.isOpened():
            for im, dur in zip(rgb_frames, durations_ms):
                repeats = max(1, int(round(dur / frame_unit_ms)))
                bgr = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
                for _ in range(repeats):
                    writer.write(bgr)
            writer.release()
            if mp4_path.exists() and mp4_path.stat().st_size > 0:
                return True
    except ImportError:
        pass

    try:
        import imageio.v2 as iio  # type: ignore[import-not-found]

        if shutil.which("ffmpeg") is not None:
            mp4_path.parent.mkdir(parents=True, exist_ok=True)
            with iio.get_writer(str(mp4_path), fps=fps, codec="libx264", quality=8) as writer:
                for im, dur in zip(rgb_frames, durations_ms):
                    repeats = max(1, int(round(dur / frame_unit_ms)))
                    arr = np.asarray(im)
                    for _ in range(repeats):
                        writer.append_data(arr)
            if mp4_path.exists() and mp4_path.stat().st_size > 0:
                return True
    except Exception:
        pass

    return False


def record_demo(
    ppo_model: Path,
    dqn_model: Path,
    gif_output: Path,
    mp4_output: Path,
    seed: int = 42,
    fps: int = 16,
    native_size: tuple[int, int] = (1366, 768),
    gif_size: tuple[int, int] = (960, 540),
    keyframes_dir: Path | None = None,
) -> dict[str, object]:
    """Render offscreen race timeline and export GIF (< 7.5 MB) and optional MP4."""
    playback = RacePlayback(
        ppo_checkpoint=ppo_model,
        dqn_checkpoint=dqn_model,
        seed=seed,
        device="cpu",
    )
    app = PitWallApp(
        playback=playback,
        width=native_size[0],
        height=native_size[1],
        initial_speed=2.0,
        headless=True,
    )

    schedule = _build_timeline(playback, fps=fps)
    rgb_frames: list[Image.Image] = []
    durations_ms: list[int] = []

    saved_lap21 = False
    saved_lap22 = False

    for sim_t, badge_spd, dur_ms in schedule:
        playback.sim_time = sim_t
        app.speed_mult = badge_spd
        frame_state = playback.get_frame_state()
        app.render_frame(frame_state)
        img = _surface_to_rgb_image(app.screen)
        rgb_frames.append(img)
        durations_ms.append(dur_ms)

        if keyframes_dir is not None:
            dbl_car = frame_state.by_key["double_dqn"]
            ppo_car = frame_state.by_key["ppo"]
            if not saved_lap21 and dbl_car.current_lap == 21 and dbl_car.in_pit_lane:
                keyframes_dir.mkdir(parents=True, exist_ok=True)
                img.resize(gif_size, Image.Resampling.LANCZOS).save(
                    keyframes_dir / "keyframe_lap21_ddqn_pit.png"
                )
                saved_lap21 = True
            if not saved_lap22 and ppo_car.current_lap == 22 and ppo_car.in_pit_lane:
                keyframes_dir.mkdir(parents=True, exist_ok=True)
                img.resize(gif_size, Image.Resampling.LANCZOS).save(
                    keyframes_dir / "keyframe_lap22_ppo_pit.png"
                )
                saved_lap22 = True

    if keyframes_dir is not None:
        keyframes_dir.mkdir(parents=True, exist_ok=True)
        rgb_frames[-1].resize(gif_size, Image.Resampling.LANCZOS).save(
            keyframes_dir / "keyframe_lap50_finish.png"
        )

    app.close()

    # Encode GIF and strictly enforce < 7.5 MB ceiling
    candidate_configs: list[tuple[tuple[int, int], int]] = [
        (gif_size, 1),
        (gif_size, 2),
        ((880, 495), 2),
        ((800, 450), 2),
    ]
    gif_bytes = b""
    used_size = gif_size
    used_stride = 1

    for cand_size, stride in candidate_configs:
        if stride == 1:
            sub_frames = rgb_frames
            sub_durs = durations_ms
        else:
            # Subsample motion frames while preserving first and final freeze frames
            sub_frames = [rgb_frames[0]]
            sub_durs = [durations_ms[0]]
            for idx in range(1, len(rgb_frames) - 1, stride):
                chunk_dur = sum(durations_ms[idx : min(idx + stride, len(rgb_frames) - 1)])
                sub_frames.append(rgb_frames[idx])
                sub_durs.append(chunk_dur)
            sub_frames.append(rgb_frames[-1])
            sub_durs.append(durations_ms[-1])

        gif_bytes = _encode_gif_bytes(sub_frames, sub_durs, target_size=cand_size)
        used_size = cand_size
        used_stride = stride
        if len(gif_bytes) < MAX_GIF_BYTES:
            break

    if len(gif_bytes) >= MAX_GIF_BYTES:
        raise RuntimeError(
            f"Generated GIF ({len(gif_bytes) / (1024 * 1024):.2f} MB) exceeded 7.5 MB limit."
        )

    _atomic_write_bytes(gif_output, gif_bytes)

    mp4_saved = _try_export_optional_mp4(rgb_frames, durations_ms, mp4_output, fps=24)
    total_duration_s = sum(durations_ms) / 1000.0
    gif_mb = len(gif_bytes) / (1024.0 * 1024.0)

    print("=" * 88)
    print("PIT WALL UI OFFSCREEN DEMO RECORDING COMPLETE")
    print("=" * 88)
    print(f"  Seed:            {seed}")
    print(f"  Native Render:   {native_size[0]}x{native_size[1]}")
    print(f"  GIF Output:      {gif_output} ({used_size[0]}x{used_size[1]}, stride={used_stride})")
    print(f"  GIF Frames:      {len(rgb_frames) if used_stride == 1 else (len(rgb_frames) // used_stride + 2)}")
    print(f"  Total Duration:  {total_duration_s:.2f} s (includes 3.50 s Lap 50 banner freeze)")
    print(f"  GIF File Size:   {gif_mb:.2f} MB (< 7.50 MB limit OK)")
    if mp4_saved:
        mp4_mb = mp4_output.stat().st_size / (1024.0 * 1024.0)
        print(f"  Optional MP4:    {mp4_output} ({mp4_mb:.2f} MB)")
    else:
        print(
            "  Optional MP4:    Skipped (no cv2 / imageio+ffmpeg video encoder installed; "
            "requirements.txt kept lightweight)"
        )
    print("=" * 88)

    return {
        "gif_path": gif_output,
        "gif_mb": gif_mb,
        "duration_s": total_duration_s,
        "mp4_saved": mp4_saved,
    }


def main() -> None:
    """CLI entrypoint for deterministic Pit Wall UI GIF/MP4 demo generation."""
    parser = argparse.ArgumentParser(
        description="Record deterministic offscreen Pit Wall UI demo GIF (and optional MP4)"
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
        "--gif-output",
        type=Path,
        default=PROJECT_ROOT / "docs" / "figures" / "pitwall_ui_demo.gif",
    )
    parser.add_argument(
        "--mp4-output",
        type=Path,
        default=PROJECT_ROOT / ".local_vault" / "pitwall_ui_demo.mp4",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument(
        "--keyframes-dir",
        type=Path,
        default=None,
        help="Optional directory to export key PNG frames for visual QA",
    )
    args = parser.parse_args()

    record_demo(
        ppo_model=args.ppo_model,
        dqn_model=args.dqn_model,
        gif_output=args.gif_output,
        mp4_output=args.mp4_output,
        seed=args.seed,
        fps=args.fps,
        keyframes_dir=args.keyframes_dir,
    )


if __name__ == "__main__":
    main()
