"""Animated Interlagos Circuit, Pit-Lane Detour, Weather & SC Renderer (v1).

Renders the Left ~52% broadcast panel of `PitWallV1App`:
  1. True-arc-length Interlagos circuit spline + distinct Pit Lane branch
     (entry before Curva do Café / pit straight, Pit Box apron, exit after S do Senna).
  2. Real Pit-Lane Detour animation: peel off -> decelerate -> pause at Pit Box
     with live `BOX 2.4s` & pit-loss badge -> live Pirelli tire-ring color swap ->
     rejoin after S do Senna.
  3. Dynamic Interlagos weather visuals: dry charcoal -> wet slate-blue asphalt
     shader + specular water groove + animated diagonal rain streaks scaled by
     `CLEAR` / `DRIZZLE` / `SHOWER` / `HEAVY`.
  4. Safety Car / VSC broadcast alerts: pulsing amber track border, official F1
     top banner (`SAFETY CAR DEPLOYED — PIT LOSS: 11.0s`), and animated yellow
     `SC` pace-car marker leading P1 during SC laps.
"""

from __future__ import annotations

import math
import pygame

from src.envs.race_v1_config import RainRegime, TrackStatus
from src.ui.race_playback_v1 import CompetitorLiveStateV1, RaceFrameStateV1
from src.ui.theme_v1 import (
    AGENT_COLORS_V1,
    COL_BG,
    COL_BORDER,
    COL_BORDER_BRIGHT,
    COL_CARD,
    COL_CARD_ALT,
    COL_CARD_INNER,
    COL_GREEN_OK,
    COL_MUTED,
    COL_RAIN_BLUE,
    COL_SC_AMBER,
    COL_SC_BRIGHT,
    COL_TEXT,
    COL_TEXT_SOFT,
    COL_WET_DEEP,
    COMPOUND_COLORS_V1,
    COMPOUND_SHORT_V1,
    BroadcastFonts,
    lerp_color,
)

# Interlagos 4.309 km layout in 660x640 design coordinates (counter-clockwise)
_RAW_INTERLAGOS_LOOP: tuple[tuple[float, float], ...] = (
    (618.0, 380.0),  # Start / Finish (Reta Principal)
    (618.0, 260.0),
    (618.0, 165.0),
    (598.0, 105.0),  # S do Senna entry
    (530.0, 90.0),
    (472.0, 116.0),
    (452.0, 162.0),  # S do Senna apex 2
    (468.0, 212.0),  # S do Senna exit (Pit Exit merge)
    (442.0, 250.0),  # Curva do Sol
    (375.0, 264.0),
    (305.0, 274.0),  # Reta Oposta
    (235.0, 294.0),
    (168.0, 334.0),
    (108.0, 392.0),
    (74.0, 460.0),
    (68.0, 528.0),   # Descida do Lago
    (94.0, 590.0),
    (158.0, 614.0),
    (228.0, 610.0),
    (286.0, 572.0),  # Ferradura
    (330.0, 512.0),
    (340.0, 448.0),
    (320.0, 400.0),  # Laranjinha
    (315.0, 355.0),
    (350.0, 345.0),  # Pinheirinho
    (390.0, 365.0),
    (430.0, 405.0),
    (458.0, 445.0),  # Bico de Pato
    (434.0, 485.0),
    (390.0, 510.0),  # Mergulho
    (405.0, 555.0),
    (448.0, 585.0),  # Juncao
    (518.0, 590.0),  # Subida dos Boxes (Pit Entry peel-off right after)
    (575.0, 565.0),  # Curva do Cafe
    (616.0, 495.0),
)

# Interior Pit-Lane waypoints between peel-off (before Curva do Cafe) and Senna exit
_RAW_PIT_ENTRY_TO_BOX: tuple[tuple[float, float], ...] = (
    (568.0, 540.0),
    (578.0, 488.0),
    (578.0, 438.0),
    (578.0, 392.0),  # Pit Box Zone (parallel to Reta Principal)
)

_RAW_PIT_BOX_TO_EXIT: tuple[tuple[float, float], ...] = (
    (578.0, 392.0),  # Pit Box Zone
    (578.0, 295.0),
    (576.0, 200.0),
    (560.0, 146.0),  # Smooth sweeping Senna pit-exit tunnel arc
    (520.0, 152.0),
    (488.0, 184.0),
)


def _catmull_rom_closed(
    waypoints: list[tuple[float, float]], num_samples: int = 720
) -> list[tuple[float, float]]:
    n = len(waypoints)
    pts: list[tuple[float, float]] = []
    steps = max(4, num_samples // n)
    for i in range(n):
        p0 = waypoints[(i - 1) % n]
        p1 = waypoints[i]
        p2 = waypoints[(i + 1) % n]
        p3 = waypoints[(i + 2) % n]
        for s in range(steps):
            t = s / float(steps)
            t2 = t * t
            t3 = t2 * t
            x = 0.5 * (
                2.0 * p1[0]
                + (-p0[0] + p2[0]) * t
                + (2.0 * p0[0] - 5.0 * p1[0] + 4.0 * p2[0] - p3[0]) * t2
                + (-p0[0] + 3.0 * p1[0] - 3.0 * p2[0] + p3[0]) * t3
            )
            y = 0.5 * (
                2.0 * p1[1]
                + (-p0[1] + p2[1]) * t
                + (2.0 * p0[1] - 5.0 * p1[1] + 4.0 * p2[1] - p3[1]) * t2
                + (-p0[1] + 3.0 * p1[1] - 3.0 * p2[1] + p3[1]) * t3
            )
            pts.append((x, y))
    return pts


def _resample_polyline(
    waypoints: list[tuple[float, float]], count: int, closed: bool = False
) -> list[tuple[float, float]]:
    pts = list(waypoints) + ([waypoints[0]] if closed else [])
    if len(pts) < 2 or count <= 1:
        return list(waypoints)
    dists = [0.0]
    for i in range(len(pts) - 1):
        dists.append(dists[-1] + math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]))
    total = max(1e-6, dists[-1])
    denom = float(count if closed else (count - 1))
    out: list[tuple[float, float]] = []
    seg = 0
    for k in range(count):
        target = (k / denom) * total
        while seg < len(dists) - 2 and dists[seg + 1] < target:
            seg += 1
        span = max(1e-6, dists[seg + 1] - dists[seg])
        alpha = (target - dists[seg]) / span
        p1, p2 = pts[seg], pts[seg + 1]
        out.append((p1[0] + alpha * (p2[0] - p1[0]), p1[1] + alpha * (p2[1] - p1[1])))
    return out


def _catmull_rom_open(
    waypoints: list[tuple[float, float]], steps_per_seg: int = 18
) -> list[tuple[float, float]]:
    """Generate a smooth open Catmull-Rom curve with clamped endpoints."""
    if len(waypoints) < 2:
        return list(waypoints)
    ext = [waypoints[0], *waypoints, waypoints[-1]]
    pts: list[tuple[float, float]] = []
    for i in range(1, len(ext) - 2):
        p0, p1, p2, p3 = ext[i - 1], ext[i], ext[i + 1], ext[i + 2]
        for s in range(steps_per_seg):
            t = s / float(steps_per_seg)
            t2 = t * t
            t3 = t2 * t
            x = 0.5 * (
                2.0 * p1[0]
                + (-p0[0] + p2[0]) * t
                + (2.0 * p0[0] - 5.0 * p1[0] + 4.0 * p2[0] - p3[0]) * t2
                + (-p0[0] + 3.0 * p1[0] - 3.0 * p2[0] + p3[0]) * t3
            )
            y = 0.5 * (
                2.0 * p1[1]
                + (-p0[1] + p2[1]) * t
                + (2.0 * p0[1] - 5.0 * p1[1] + 4.0 * p2[1] - p3[1]) * t2
                + (-p0[1] + 3.0 * p1[1] - 3.0 * p2[1] + p3[1]) * t3
            )
            pts.append((x, y))
    pts.append(waypoints[-1])
    return pts


class InterlagosRendererV1:
    """Dedicated renderer for the animated Interlagos circuit panel."""

    ENTRY_FRAC: float = 0.84
    EXIT_FRAC: float = 0.22

    def __init__(self, fonts: BroadcastFonts) -> None:
        self.fonts = fonts
        self._cached_box: tuple[int, int, int, int, bool] | None = None
        self._main_path: list[tuple[float, float]] = []
        self._pit_in_path: list[tuple[float, float]] = []
        self._pit_out_path: list[tuple[float, float]] = []
        self._pit_full_visual: list[tuple[float, float]] = []
        self._pit_box_pt: tuple[float, float] = (0.0, 0.0)
        self._landmarks: list[tuple[str, tuple[int, int]]] = []
        self.control_rects: list[tuple[pygame.Rect, str]] = []

        # Deterministic pseudo-random rain drop seeds (x_frac, y_frac, speed_mult, len_mult)
        self._rain_seeds: list[tuple[float, float, float, float]] = [
            (
                ((i * 73 + 19) % 997) / 997.0,
                ((i * 137 + 43) % 991) / 991.0,
                0.80 + 0.55 * (((i * 29) % 101) / 101.0),
                0.75 + 0.65 * (((i * 53) % 89) / 89.0),
            )
            for i in range(150)
        ]

    def _ensure_geometry(self, rect: pygame.Rect, show_controls: bool = True) -> None:
        box_key = (rect.x, rect.y, rect.width, rect.height, bool(show_controls))
        if self._cached_box == box_key:
            return
        self._cached_box = box_key

        pad_x = 46.0
        pad_top = 108.0  # room for masthead + SC/VSC broadcast banner
        pad_bot = 68.0 if show_controls else 32.0
        avail_w = max(240.0, rect.width - 2.0 * pad_x)
        avail_h = max(240.0, rect.height - pad_top - pad_bot)

        raw_min_x, raw_max_x = 58.0, 634.0
        raw_min_y, raw_max_y = 80.0, 626.0
        raw_w = raw_max_x - raw_min_x
        raw_h = raw_max_y - raw_min_y

        scale = min(avail_w / raw_w, avail_h / raw_h)
        off_x = rect.x + pad_x + 0.5 * (avail_w - raw_w * scale)
        off_y = rect.y + pad_top + 0.5 * (avail_h - raw_h * scale)

        def tx(pt: tuple[float, float]) -> tuple[float, float]:
            return (
                off_x + (pt[0] - raw_min_x) * scale,
                off_y + (pt[1] - raw_min_y) * scale,
            )

        raw_smooth = _catmull_rom_closed([tx(p) for p in _RAW_INTERLAGOS_LOOP], num_samples=840)
        self._main_path = _resample_polyline(raw_smooth, 720, closed=True)
        n = len(self._main_path)

        entry_pt = self._main_path[int(self.ENTRY_FRAC * n)]
        exit_pt = self._main_path[int(self.EXIT_FRAC * n)]

        in_ctrl = [entry_pt] + [tx(p) for p in _RAW_PIT_ENTRY_TO_BOX]
        out_ctrl = [tx(p) for p in _RAW_PIT_BOX_TO_EXIT] + [exit_pt]

        self._pit_in_path = _resample_polyline(
            _catmull_rom_open(in_ctrl), 100, closed=False
        )
        self._pit_out_path = _resample_polyline(
            _catmull_rom_open(out_ctrl), 120, closed=False
        )
        self._pit_full_visual = self._pit_in_path + self._pit_out_path[1:]
        self._pit_box_pt = self._pit_in_path[-1]

        raw_labels = [
            ("S DO SENNA", (405.0, 82.0)),
            ("CURVA DO SOL", (375.0, 224.0)),
            ("RETA OPOSTA", (150.0, 268.0)),
            ("DESCIDA DO LAGO", (44.0, 616.0)),
            ("FERRADURA", (236.0, 624.0)),
            ("BICO DE PATO", (450.0, 376.0)),
            ("JUNÇÃO", (432.0, 608.0)),
            ("RETA DOS BOXES", (488.0, 316.0)),
        ]
        self._landmarks = []
        for label, rpt in raw_labels:
            sx, sy = tx(rpt)
            self._landmarks.append((label, (int(sx), int(sy))))

    def _sample_path(
        self, path: list[tuple[float, float]], u: float, closed: bool
    ) -> tuple[tuple[float, float], float]:
        n = len(path)
        if closed:
            pos = (u % 1.0) * n
            i0 = int(pos) % n
            i1 = (i0 + 1) % n
            alpha = pos - math.floor(pos)
            ahead = path[(i0 + 4) % n]
        else:
            pos = max(0.0, min(1.0, u)) * (n - 1)
            i0 = min(n - 2, int(pos))
            i1 = i0 + 1
            alpha = pos - i0
            ahead = path[min(n - 1, i0 + 4)]
        p0, p1 = path[i0], path[i1]
        pt = (p0[0] + alpha * (p1[0] - p0[0]), p0[1] + alpha * (p1[1] - p0[1]))
        ang = math.atan2(ahead[1] - p0[1], ahead[0] - p0[0])
        return pt, ang

    def _car_world_pose(
        self, car: CompetitorLiveStateV1, lane_offset: float
    ) -> tuple[float, float, float]:
        if car.in_pit_lane:
            if car.pit_lane_u <= 0.50:
                pt, ang = self._sample_path(
                    self._pit_in_path, car.pit_lane_u / 0.50, closed=False
                )
            else:
                pt, ang = self._sample_path(
                    self._pit_out_path, (car.pit_lane_u - 0.50) / 0.50, closed=False
                )
            return pt[0], pt[1], ang

        pt, ang = self._sample_path(self._main_path, car.lap_progress, closed=True)
        nx = -math.sin(ang) * lane_offset
        ny = math.cos(ang) * lane_offset
        return pt[0] + nx, pt[1] + ny, ang

    def draw(
        self,
        surface: pygame.Surface,
        rect: pygame.Rect,
        frame: RaceFrameStateV1,
        paused: bool,
        speed_mult: float,
        show_forecast_overlay: bool,
        anim_clock_s: float,
        show_controls: bool = True,
    ) -> None:
        """Render the complete Interlagos circuit panel."""
        self._ensure_geometry(rect, show_controls=show_controls)
        tr = frame.track
        status = tr.track_status
        wet = tr.track_wetness

        # Card container (pulses amber border when SC/VSC is active)
        pygame.draw.rect(surface, COL_CARD, rect, border_radius=12)
        pulse = 0.5 + 0.5 * math.sin(anim_clock_s * 6.5)
        if status in (TrackStatus.SC, TrackStatus.VSC):
            b_col = lerp_color(COL_SC_AMBER, COL_SC_BRIGHT, pulse)
            pygame.draw.rect(surface, b_col, rect, width=2, border_radius=12)
        else:
            pygame.draw.rect(surface, COL_BORDER, rect, width=1, border_radius=12)

        # 1. Top Broadcast Masthead
        self._draw_masthead(surface, rect, frame, paused, speed_mult)

        # 2. Official F1 Safety Car / VSC Broadcast Banner (or Track Status Strip)
        self._draw_status_banner(surface, rect, frame, pulse)

        # 3. Circuit Asphalt, Pit Lane Branch & Wetness Shader
        self._draw_track_surface(surface, frame, pulse)

        # 4. Optional Pace Car (SC) + 3 Synchronized Race Cars + Pit Detour Callouts
        self._draw_cars_and_pit_badges(
            surface, rect, frame, anim_clock_s, show_controls=show_controls
        )

        # 5. Diagonal Rain Streaks & Mist Overlay (clipped to circuit canvas)
        self._draw_rain_effects(
            surface, rect, frame, anim_clock_s, show_controls=show_controls
        )

        # 6. Optional On-Circuit 5-Lap Weather Radar Overlay ([F] toggle)
        if show_forecast_overlay:
            self._draw_circuit_radar_overlay(surface, rect, frame)

        # 7. Interactive Bottom Control Strip (hidden in clean F1 broadcast/video mode)
        if show_controls:
            self._draw_controls_bar(
                surface, rect, frame, paused, speed_mult, show_forecast_overlay
            )
        else:
            self.control_rects.clear()

    def _draw_masthead(
        self,
        surface: pygame.Surface,
        rect: pygame.Rect,
        frame: RaceFrameStateV1,
        paused: bool,
        speed_mult: float,
    ) -> None:
        f = self.fonts
        # F1 Red/Emerald accent stripe
        pygame.draw.rect(
            surface,
            (225, 6, 0),
            pygame.Rect(rect.x + 16, rect.y + 13, 4, 34),
            border_radius=2,
        )
        t_surf = f.title_lg.render("INTERLAGOS  •  PITWALL RL v2", True, COL_TEXT)
        surface.blit(t_surf, (rect.x + 28, rect.y + 10))

        climate_clean = frame.track.climate_name.replace("_", " ")
        sub_txt = (
            f"RaceStrategy-v1  •  Seed #{frame.seed} ({climate_clean})  •  "
            f"Common Random Numbers"
        )
        s_surf = f.small.render(sub_txt, True, COL_MUTED)
        surface.blit(s_surf, (rect.x + 28, rect.y + 34))

        # Lap counter pill & Live playback badge on right
        lap_txt = f"LAP {frame.leader_lap:02d} / {frame.total_laps:02d}"
        lap_s = f.mono_lg.render(lap_txt, True, COL_TEXT)

        live_txt = (
            "CHECKERED FLAG"
            if frame.race_finished
            else ("PAUSED" if paused else f"LIVE {speed_mult:g}x")
        )
        live_col = (
            COL_SC_BRIGHT
            if frame.race_finished
            else (COL_SC_AMBER if paused else COL_GREEN_OK)
        )
        live_s = f.small_bold.render(live_txt, True, live_col)

        live_w = live_s.get_width() + 26
        live_rect = pygame.Rect(rect.right - live_w - 16, rect.y + 15, live_w, 28)
        pygame.draw.rect(surface, COL_CARD_INNER, live_rect, border_radius=6)
        pygame.draw.rect(surface, live_col, live_rect, width=1, border_radius=6)
        pygame.draw.circle(surface, live_col, (live_rect.x + 11, live_rect.centery), 4)
        surface.blit(live_s, (live_rect.x + 19, live_rect.centery - live_s.get_height() // 2))

        lap_w = lap_s.get_width() + 24
        lap_rect = pygame.Rect(live_rect.x - lap_w - 10, rect.y + 15, lap_w, 28)
        pygame.draw.rect(surface, COL_CARD_ALT, lap_rect, border_radius=6)
        pygame.draw.rect(surface, COL_BORDER_BRIGHT, lap_rect, width=1, border_radius=6)
        surface.blit(lap_s, lap_s.get_rect(center=lap_rect.center))

    def _draw_status_banner(
        self,
        surface: pygame.Surface,
        rect: pygame.Rect,
        frame: RaceFrameStateV1,
        pulse: float,
    ) -> None:
        f = self.fonts
        tr = frame.track
        banner_rect = pygame.Rect(rect.x + 16, rect.y + 56, rect.width - 32, 34)

        if tr.track_status in (TrackStatus.SC, TrackStatus.VSC):
            is_sc = tr.track_status == TrackStatus.SC
            bg = lerp_color((195, 120, 6), (245, 168, 18), pulse)
            pygame.draw.rect(surface, bg, banner_rect, border_radius=7)
            pygame.draw.rect(surface, COL_SC_BRIGHT, banner_rect, width=2, border_radius=7)

            tag_rect = pygame.Rect(banner_rect.x + 6, banner_rect.y + 5, 52, 24)
            pygame.draw.rect(surface, COL_BG, tag_rect, border_radius=5)
            tag_s = f.body_bold.render("SC" if is_sc else "VSC", True, COL_SC_BRIGHT)
            surface.blit(tag_s, tag_s.get_rect(center=tag_rect.center))

            headline = (
                f"SAFETY CAR DEPLOYED — PIT LOSS: {tr.current_pit_loss_s:.1f}s  (SAVE 11.0s!)"
                if is_sc
                else f"VIRTUAL SAFETY CAR — PIT LOSS: {tr.current_pit_loss_s:.1f}s  (SAVE 8.0s!)"
            )
            h_surf = f.body_bold.render(headline, True, COL_BG)
            surface.blit(
                h_surf,
                (tag_rect.right + 12, banner_rect.centery - h_surf.get_height() // 2),
            )

            laps_lbl = (
                f"{tr.neutral_laps_left} LAP{'S' if tr.neutral_laps_left != 1 else ''} LEFT"
            )
            l_surf = f.mono_sm.render(laps_lbl, True, COL_SC_BRIGHT)
            lw = l_surf.get_width() + 18
            l_rect = pygame.Rect(banner_rect.right - lw - 6, banner_rect.y + 5, lw, 24)
            pygame.draw.rect(surface, COL_BG, l_rect, border_radius=5)
            surface.blit(l_surf, l_surf.get_rect(center=l_rect.center))
        else:
            # Sleek subtle Green Flag + Pit Loss + Surface Grip strip
            pygame.draw.rect(surface, COL_CARD_INNER, banner_rect, border_radius=7)
            pygame.draw.rect(surface, COL_BORDER, banner_rect, width=1, border_radius=7)

            flag_rect = pygame.Rect(banner_rect.x + 8, banner_rect.y + 6, 86, 22)
            pygame.draw.rect(surface, (16, 62, 36), flag_rect, border_radius=4)
            pygame.draw.rect(surface, COL_GREEN_OK, flag_rect, width=1, border_radius=4)
            fl_s = f.tiny.render("GREEN FLAG", True, COL_GREEN_OK)
            surface.blit(fl_s, fl_s.get_rect(center=flag_rect.center))

            wet_pct = int(round(tr.track_wetness * 100))
            opt_tire = (
                "FULL WET (BLUE)"
                if tr.track_wetness >= 0.65
                else ("INTERMEDIATE (GREEN)" if tr.track_wetness >= 0.20 else "SLICKS (S / M / H)")
            )
            info_txt = (
                f"PIT LOSS: 22.0s   •   SURFACE WETNESS: {wet_pct}%   •   "
                f"OPTIMAL TIRE: {opt_tire}"
            )
            i_surf = f.small_bold.render(info_txt, True, COL_TEXT_SOFT)
            surface.blit(
                i_surf,
                (flag_rect.right + 12, banner_rect.centery - i_surf.get_height() // 2),
            )

    def _draw_track_surface(
        self, surface: pygame.Surface, frame: RaceFrameStateV1, pulse: float
    ) -> None:
        tr = frame.track
        wet = tr.track_wetness
        is_neutral = tr.track_status in (TrackStatus.SC, TrackStatus.VSC)
        n_pts = len(self._main_path)

        # Dynamic asphalt color blend: dry charcoal -> damp slate -> wet slate-blue
        dry_asphalt = (42, 49, 62)
        damp_asphalt = (34, 56, 82)
        wet_asphalt = (25, 72, 114)
        if wet < 0.45:
            asphalt_col = lerp_color(dry_asphalt, damp_asphalt, wet / 0.45)
        else:
            asphalt_col = lerp_color(damp_asphalt, wet_asphalt, (wet - 0.45) / 0.55)

        outer_col = (
            lerp_color((145, 95, 14), COL_SC_BRIGHT, pulse)
            if is_neutral
            else lerp_color((27, 34, 46), (24, 58, 92), wet)
        )
        groove_col = lerp_color((31, 37, 48), (64, 156, 225), min(1.0, wet * 1.15))

        # 1. Outer Glow / SC Pulsing Border
        outer_w = 34 if is_neutral else 31
        for i in range(n_pts):
            p1 = self._main_path[i]
            p2 = self._main_path[(i + 1) % n_pts]
            pygame.draw.line(surface, outer_col, p1, p2, outer_w)

        # 2. Alternating Interlagos Curbs (Brazil Green/Gold/White & Red/White)
        for i in range(n_pts):
            p1 = self._main_path[i]
            p2 = self._main_path[(i + 1) % n_pts]
            curb = (212, 44, 38) if (i // 12) % 2 == 0 else (226, 232, 240)
            pygame.draw.line(surface, curb, p1, p2, 25)

        # 3. Distinct Pit-Lane Tarmac Branch (drawn underneath main overlaps, highlighted apron)
        pit_border = (210, 155, 24) if is_neutral else (72, 86, 110)
        pit_tarmac = lerp_color((30, 37, 49), (24, 56, 86), wet)
        for i in range(len(self._pit_full_visual) - 1):
            p1 = self._pit_full_visual[i]
            p2 = self._pit_full_visual[i + 1]
            pygame.draw.line(surface, pit_border, p1, p2, 15)
        for i in range(len(self._pit_full_visual) - 1):
            p1 = self._pit_full_visual[i]
            p2 = self._pit_full_visual[i + 1]
            pygame.draw.line(surface, pit_tarmac, p1, p2, 10)
        # Dashed pit-lane speed limit center line
        for i in range(0, len(self._pit_full_visual) - 1, 6):
            p1 = self._pit_full_visual[i]
            p2 = self._pit_full_visual[min(len(self._pit_full_visual) - 1, i + 3)]
            pygame.draw.line(surface, (125, 145, 175), p1, p2, 1)

        # 4. Main Circuit Asphalt + Wet Specular Racing Groove
        for i in range(n_pts):
            p1 = self._main_path[i]
            p2 = self._main_path[(i + 1) % n_pts]
            pygame.draw.line(surface, asphalt_col, p1, p2, 21)
            if i % 2 == 0:
                pygame.draw.circle(surface, asphalt_col, (int(p1[0]), int(p1[1])), 10)

        for i in range(0, n_pts, 2):
            p1 = self._main_path[i]
            p2 = self._main_path[(i + 1) % n_pts]
            pygame.draw.line(surface, groove_col, p1, p2, 2)

        # 5. Pit Entry ("PIT IN"), Pit Box Apron ("BOX"), and Pit Exit ("PIT OUT") markers
        p_in = self._pit_in_path[18]
        p_out = self._pit_out_path[-22]
        for lbl_txt, pt, offset in (
            ("PIT IN", p_in, (-46, -8)),
            ("PIT OUT", p_out, (-48, -14)),
        ):
            s_lbl = self.fonts.micro.render(lbl_txt, True, COL_SC_BRIGHT)
            bx = int(pt[0] + offset[0])
            by = int(pt[1] + offset[1])
            pill = pygame.Rect(bx - 3, by - 1, s_lbl.get_width() + 6, s_lbl.get_height() + 2)
            pygame.draw.rect(surface, COL_BG, pill, border_radius=3)
            pygame.draw.rect(surface, COL_BORDER_BRIGHT, pill, width=1, border_radius=3)
            surface.blit(s_lbl, (bx, by))

        pbx, pby = int(self._pit_box_pt[0]), int(self._pit_box_pt[1])
        box_rect = pygame.Rect(pbx - 36, pby - 11, 28, 22)
        box_col = COL_SC_BRIGHT if is_neutral else (250, 204, 21)
        pygame.draw.rect(surface, box_col, box_rect, border_radius=4)
        box_s = self.fonts.micro.render("BOX", True, COL_BG)
        surface.blit(box_s, box_s.get_rect(center=box_rect.center))
        # Pit stall bay bracket on the pit lane
        pygame.draw.rect(
            surface,
            box_col,
            pygame.Rect(pbx - 6, pby - 13, 12, 26),
            width=2,
            border_radius=3,
        )

        # 6. Sector Markers (S1, S2) & Start/Finish Checkered Line
        for sec_label, frac in (("S1", 0.33), ("S2", 0.69)):
            s_idx = int(frac * n_pts) % n_pts
            sp = self._main_path[s_idx]
            sp_n = self._main_path[(s_idx + 3) % n_pts]
            ang = math.atan2(sp_n[1] - sp[1], sp_n[0] - sp[0]) + math.pi / 2.0
            nx, ny = math.cos(ang), math.sin(ang)
            pygame.draw.line(
                surface,
                (158, 176, 202),
                (sp[0] - nx * 12, sp[1] - ny * 12),
                (sp[0] + nx * 12, sp[1] + ny * 12),
                2,
            )
            stxt = self.fonts.micro.render(sec_label, True, COL_MUTED)
            surface.blit(stxt, (int(sp[0] + nx * 16 - 7), int(sp[1] + ny * 16 - 6)))

        sf_pt = self._main_path[0]
        sf_x, sf_y = int(sf_pt[0]) - 12, int(sf_pt[1]) - 4
        for c_i in range(6):
            for r_i in range(2):
                c_col = (255, 255, 255) if (c_i + r_i) % 2 == 0 else COL_BG
                pygame.draw.rect(
                    surface, c_col, pygame.Rect(sf_x + c_i * 4, sf_y + r_i * 4, 4, 4)
                )

        # 7. Circuit Corner Landmarks (+25% mobile luminance)
        for lm_name, lm_pos in self._landmarks:
            lm_s = self.fonts.micro.render(lm_name, True, (160, 176, 200))
            surface.blit(lm_s, lm_pos)

    def _draw_cars_and_pit_badges(
        self,
        surface: pygame.Surface,
        rect: pygame.Rect,
        frame: RaceFrameStateV1,
        anim_clock_s: float,
        show_controls: bool = True,
    ) -> None:
        f = self.fonts
        # Animated Safety Car pace-car marker leading P1 during SC laps
        if frame.track.track_status == TrackStatus.SC and not frame.race_finished:
            leader = frame.standings[0]
            sc_u = (leader.lap_progress + 0.036) % 1.0
            sc_pt, sc_ang = self._sample_path(self._main_path, sc_u, closed=True)
            sx, sy = int(sc_pt[0]), int(sc_pt[1])
            pygame.draw.circle(surface, COL_BG, (sx, sy), 11)
            pygame.draw.circle(surface, COL_SC_BRIGHT, (sx, sy), 10)
            # Alternating amber/white roof strobe
            strobe = (255, 255, 255) if int(anim_clock_s * 10) % 2 == 0 else (225, 6, 0)
            pygame.draw.circle(surface, strobe, (sx, sy), 4)
            sc_pill = pygame.Rect(sx + 12, sy - 9, 24, 16)
            pygame.draw.rect(surface, COL_SC_BRIGHT, sc_pill, border_radius=4)
            sc_lbl = f.micro.render("SC", True, COL_BG)
            surface.blit(sc_lbl, sc_lbl.get_rect(center=sc_pill.center))
            _ = sc_ang

        lane_offsets = {"heuristic": -5.5, "double_dqn": 0.0, "ppo": 5.5}
        pref_offsets = {"ppo": (24, -26), "double_dqn": (-26, -26), "heuristic": (-24, 14)}

        badge_items: list[dict[str, object]] = []
        pit_callouts: list[CompetitorLiveStateV1] = []

        # Render P3 -> P1 so leader draws cleanly on top
        for car in reversed(frame.standings):
            cx, cy, ang = self._car_world_pose(car, lane_offsets.get(car.key, 0.0))
            ag_col = AGENT_COLORS_V1[car.key]
            comp_col = COMPOUND_COLORS_V1[car.active_compound]
            comp_let = COMPOUND_SHORT_V1[car.active_compound]

            # Wet spray wake behind car on wet asphalt
            if frame.track.track_wetness >= 0.22 and not car.finished and not car.in_pit_lane:
                cos_a, sin_a = math.cos(ang), math.sin(ang)
                for k in (1, 2, 3):
                    wx = int(cx - cos_a * (8 + k * 5))
                    wy = int(cy - sin_a * (8 + k * 5))
                    pygame.draw.circle(surface, (82, 168, 230), (wx, wy), max(1, 4 - k))

            # Outer Pirelli compound tire ring + inner agent arrow marker
            ix, iy = int(cx), int(cy)
            ring_r = 12 if car.pit_phase == "box" else 10
            pygame.draw.circle(surface, COL_BG, (ix, iy), ring_r + 1)
            pygame.draw.circle(surface, comp_col, (ix, iy), ring_r, width=3)

            cos_a, sin_a = math.cos(ang), math.sin(ang)
            nose = (cx + cos_a * 8.0, cy + sin_a * 8.0)
            rear_l = (cx - cos_a * 5.5 - sin_a * 4.8, cy - sin_a * 5.5 + cos_a * 4.8)
            rear_r = (cx - cos_a * 5.5 + sin_a * 4.8, cy - sin_a * 5.5 - cos_a * 4.8)
            pygame.draw.polygon(surface, ag_col, [nose, rear_l, rear_r])

            # Floating car tag with compound letter (`PPO [I]`)
            tag_txt = f"{car.short_tag}·{comp_let}"
            if car.in_pit_lane:
                tag_txt = f"{car.short_tag} BOX"
            tag_s = f.micro.render(tag_txt, True, COL_TEXT if car.in_pit_lane else ag_col)
            dx_p, dy_p = pref_offsets.get(car.key, (0, -22))
            tw = tag_s.get_width() + 10
            th = 16
            bot_pad = 66 if show_controls else 22
            tx_r = max(rect.x + 12, min(rect.right - tw - 12, int(cx + dx_p) - tw // 2))
            ty_r = max(rect.y + 98, min(rect.bottom - bot_pad - th, int(cy + dy_p)))

            badge_items.append(
                {
                    "car": car,
                    "cx": cx,
                    "cy": cy,
                    "ag_col": ag_col,
                    "comp_col": comp_col,
                    "surf": tag_s,
                    "rect": pygame.Rect(tx_r, ty_r, tw, th),
                }
            )
            if car.in_pit_lane:
                pit_callouts.append(car)

        # Pairwise badge de-confliction
        pbx, pby = int(self._pit_box_pt[0]), int(self._pit_box_pt[1])
        placed: list[pygame.Rect] = [pygame.Rect(pbx - 40, pby - 15, 52, 30)]
        bot_pad = 66 if show_controls else 22
        for item in reversed(badge_items):
            r: pygame.Rect = item["rect"]  # type: ignore[assignment]
            tries = 0
            while any(r.inflate(4, 3).colliderect(p) for p in placed) and tries < 8:
                shift = -18 if (tries % 2 == 0) else 19 * ((tries + 1) // 2)
                r = r.move(0, shift)
                r.y = max(rect.y + 98, min(rect.bottom - bot_pad - r.height, r.y))
                tries += 1
            item["rect"] = r
            placed.append(r)

        for item in badge_items:
            r = item["rect"]  # type: ignore[assignment]
            cx = float(item["cx"])  # type: ignore[arg-type]
            cy = float(item["cy"])  # type: ignore[arg-type]
            ag_col = item["ag_col"]  # type: ignore[assignment]
            comp_col = item["comp_col"]  # type: ignore[assignment]
            car = item["car"]  # type: ignore[assignment]
            tag_s = item["surf"]  # type: ignore[assignment]

            if math.hypot(r.centerx - cx, r.centery - cy) > 16.0:
                pygame.draw.line(surface, ag_col, (int(cx), int(cy)), r.center, 1)
            bg_c = (180, 28, 22) if car.in_pit_lane else COL_BG
            pygame.draw.rect(surface, bg_c, r, border_radius=4)
            pygame.draw.rect(
                surface, comp_col if car.in_pit_lane else ag_col, r, width=1, border_radius=4
            )
            surface.blit(tag_s, (r.x + 5, r.centery - tag_s.get_height() // 2))

        # Prominent live Pit-Stop Callout Banner(s) (`BOX 2.4s  •  PIT LOSS 11.0s SC -> INTER`)
        for idx, car in enumerate(reversed(pit_callouts)):
            target = car.pit_target_compound or car.active_compound
            comp_col = COMPOUND_COLORS_V1[target]
            ag_col = AGENT_COLORS_V1[car.key]

            if car.pit_phase == "box":
                phase_txt = f"BOX {car.pit_box_elapsed_s:0.1f}s"
            elif car.pit_phase == "entry":
                phase_txt = "PIT ENTRY"
            else:
                phase_txt = "PIT EXIT"

            loss_tag = (
                f"{car.pit_loss_s:.0f}s CHEAP SC!"
                if car.pit_loss_s <= 11.5
                else (
                    f"{car.pit_loss_s:.0f}s VSC"
                    if car.pit_loss_s <= 14.5
                    else f"{car.pit_loss_s:.0f}s LOSS"
                )
            )
            banner_txt = f"{car.short_tag}  {phase_txt}  •  FIT {target.name}  ({loss_tag})"
            b_surf = f.small_bold.render(banner_txt, True, COL_TEXT)

            bw = b_surf.get_width() + 34
            bh = 26
            bx = rect.right - bw - 18
            base_bot = 94 if show_controls else 44
            by = rect.bottom - base_bot - idx * 30
            b_rect = pygame.Rect(bx, by, bw, bh)
            pygame.draw.rect(surface, (15, 20, 30), b_rect, border_radius=6)
            pygame.draw.rect(surface, ag_col, b_rect, width=2, border_radius=6)
            # Compound dot inside callout
            pygame.draw.circle(surface, comp_col, (b_rect.x + 13, b_rect.centery), 6)
            surface.blit(b_surf, (b_rect.x + 24, b_rect.centery - b_surf.get_height() // 2))

    def _draw_rain_effects(
        self,
        surface: pygame.Surface,
        rect: pygame.Rect,
        frame: RaceFrameStateV1,
        anim_clock_s: float,
        show_controls: bool = True,
    ) -> None:
        tr = frame.track
        regime_level = {
            RainRegime.CLEAR: 0.0,
            RainRegime.DRIZZLE: 0.30,
            RainRegime.SHOWER: 0.65,
            RainRegime.HEAVY: 1.00,
        }[tr.rain_regime]
        intensity = max(regime_level, 0.75 * tr.track_wetness if tr.track_wetness >= 0.18 else 0.0)
        if intensity <= 0.04:
            return

        bot_trim = 156 if show_controls else 108
        canvas = pygame.Rect(rect.x + 12, rect.y + 94, rect.width - 24, rect.height - bot_trim)
        overlay = pygame.Surface((canvas.width, canvas.height), pygame.SRCALPHA)

        # Subtle cool atmospheric rain wash in heavy showers
        if intensity > 0.35:
            wash_alpha = int(24 * (intensity - 0.35))
            overlay.fill((40, 110, 175, wash_alpha))

        n_drops = int(18 + 125 * intensity)
        alpha = int(55 + 125 * intensity)
        base_len = 11.0 + 18.0 * intensity
        dx_dir, dy_dir = -0.36, 0.93  # angled Interlagos wind streaks

        for i in range(min(n_drops, len(self._rain_seeds))):
            sx, sy, spd, l_mult = self._rain_seeds[i]
            travel = anim_clock_s * (0.65 + 0.85 * intensity) * spd
            px = ((sx + dx_dir * travel) % 1.0) * canvas.width
            py = ((sy + dy_dir * travel) % 1.0) * canvas.height
            slen = base_len * l_mult
            x2 = px + dx_dir * slen
            y2 = py + dy_dir * slen
            pygame.draw.line(
                overlay,
                (148, 212, 255, alpha),
                (int(px), int(py)),
                (int(x2), int(y2)),
                1 if intensity < 0.72 else 2,
            )

        surface.blit(overlay, canvas.topleft)

    def _draw_circuit_radar_overlay(
        self,
        surface: pygame.Surface,
        rect: pygame.Rect,
        frame: RaceFrameStateV1,
    ) -> None:
        """Compact translucent 5-lap Weather Radar HUD in top-left of circuit canvas."""
        f = self.fonts
        tr = frame.track
        box = pygame.Rect(rect.x + 18, rect.y + 100, 198, 78)
        glass = pygame.Surface((box.width, box.height), pygame.SRCALPHA)
        pygame.draw.rect(glass, (11, 15, 23, 218), glass.get_rect(), border_radius=8)
        pygame.draw.rect(glass, (56, 189, 248, 130), glass.get_rect(), width=1, border_radius=8)
        surface.blit(glass, box.topleft)

        hdr = f.micro.render(
            f"RADAR 5L FORECAST: {tr.forecast_5lap * 100:2.0f}%", True, COL_RAIN_BLUE
        )
        surface.blit(hdr, (box.x + 10, box.y + 6))

        regime_txt = tr.rain_regime.name
        reg_col = (
            COL_WET_DEEP
            if tr.rain_regime == RainRegime.HEAVY
            else (
                COL_RAIN_BLUE
                if tr.rain_regime in (RainRegime.SHOWER, RainRegime.DRIZZLE)
                else COL_MUTED
            )
        )
        r_surf = f.micro.render(regime_txt, True, reg_col)
        surface.blit(r_surf, (box.right - r_surf.get_width() - 10, box.y + 6))

        bars = [tr.track_wetness, *tr.upcoming_wetness_5]
        labels = ("NOW", "+1", "+2", "+3", "+4", "+5")
        bar_y_bot = box.bottom - 16
        max_h = 34
        for idx, (val, lbl) in enumerate(zip(bars, labels)):
            bx = box.x + 12 + idx * 30
            bh = max(2, int(round(val * max_h)))
            b_col = (
                COL_WET_DEEP
                if val >= 0.65
                else (COL_GREEN_OK if val >= 0.20 else (94, 108, 132))
            )
            pygame.draw.rect(
                surface,
                (26, 33, 46),
                pygame.Rect(bx, bar_y_bot - max_h, 20, max_h),
                border_radius=3,
            )
            pygame.draw.rect(
                surface,
                b_col,
                pygame.Rect(bx, bar_y_bot - bh, 20, bh),
                border_radius=3,
            )
            ls = f.micro.render(lbl, True, COL_TEXT_SOFT if idx == 0 else COL_MUTED)
            surface.blit(ls, (bx + 10 - ls.get_width() // 2, bar_y_bot + 2))

    def _draw_controls_bar(
        self,
        surface: pygame.Surface,
        rect: pygame.Rect,
        frame: RaceFrameStateV1,
        paused: bool,
        speed_mult: float,
        show_forecast: bool,
    ) -> None:
        f = self.fonts
        self.control_rects.clear()
        bar = pygame.Rect(rect.x + 14, rect.bottom - 48, rect.width - 28, 36)
        pygame.draw.rect(surface, COL_CARD_INNER, bar, border_radius=8)
        pygame.draw.rect(surface, COL_BORDER, bar, width=1, border_radius=8)

        items: list[tuple[str, str, bool]] = [
            ("SPACE: Play" if paused else "SPACE: Pause", "toggle_pause", paused),
            ("->: +1 Lap", "step_lap", False),
            ("1: 1x", "speed_1", abs(speed_mult - 1.0) < 0.05),
            ("2: 2x", "speed_2", abs(speed_mult - 2.0) < 0.05),
            ("3: 4x", "speed_4", abs(speed_mult - 4.0) < 0.05),
            ("4: 8x", "speed_8", abs(speed_mult - 8.0) < 0.05),
            ("R: Restart", "restart", False),
            (f"S: Seed {frame.seed}", "cycle_seed", False),
            ("F: Radar", "toggle_forecast", show_forecast),
        ]

        x = bar.x + 8
        for label, action_id, active in items:
            txt_col = COL_BG if active else COL_TEXT_SOFT
            s = f.micro.render(label, True, txt_col)
            pw = s.get_width() + 14
            if x + pw > bar.right - 6:
                break
            pill = pygame.Rect(x, bar.y + 6, pw, 24)
            bg = COL_RAIN_BLUE if active else COL_CARD_ALT
            pygame.draw.rect(surface, bg, pill, border_radius=5)
            if not active:
                pygame.draw.rect(surface, COL_BORDER_BRIGHT, pill, width=1, border_radius=5)
            surface.blit(s, s.get_rect(center=pill.center))
            self.control_rects.append((pill, action_id))
            x += pw + 6
