"""F1 Broadcast Pit Wall Pygame UI for RaceStrategy-v0 (3 Simultaneous Competitors).

Renders a crisp, projector-ready Dark Mode F1 telemetry interface in two columns:
  - Left Column (~41%): Live Autódromo de Interlagos circuit with all 3 simultaneous
    interpolated cars (PPO, Double-DQN, Heurística), de-conflicted floating badges,
    Pit Lane entry/exit, sector markers, BOX alerts, and interactive controls.
  - Right Column (~59%):
      * Card 1: Live Timing / Classification leaderboard (P1..P3)
      * Card 2: Tire Health (%) & Compound-Specific Tire Cliff thresholds (3 bars)
      * Card 3: Real-Time Policy X-Ray in 3 equal side-by-side sub-cards:
          1) PPO — pi(a | s) + V(s)
          2) Double-DQN — Q(s, a) + max Q
          3) Heurística — Regra + active condition badge (V1-24, V==25, V26-44, V>=45)
      * End-of-Race Banner (Lap 50 summary highlighting Undercut vs. Overcut duel)
"""

from __future__ import annotations

import math
from pathlib import Path
import pygame

from src.envs.race_strategy_env import RaceAction, TireCompound
from src.ui.race_playback import CompetitorLiveState, RaceFrameState, RacePlayback

# =============================================================================
# F1 Broadcast Dark Mode Palette
# =============================================================================
COL_BG = (14, 17, 23)            # #0E1117
COL_CARD = (22, 27, 34)          # #161B22
COL_CARD_INNER = (17, 21, 28)    # Subtle recessed sub-panel
COL_BORDER = (42, 49, 61)        # #2A313D
COL_TEXT = (240, 246, 252)       # Crisp primary text
COL_MUTED = (139, 148, 158)      # Secondary telemetry labels

# Official Pirelli F1 Compound Colors
COL_SOFT = (225, 6, 0)           # #E10600 Red
COL_MEDIUM = (255, 215, 0)       # #FFD700 Yellow
COL_HARD = (240, 244, 248)       # #F0F4F8 White

# 3 Competitor Signature Colors
AGENT_COLORS: dict[str, tuple[int, int, int]] = {
    "ppo": (0, 212, 170),           # #00D4AA Cyan / Emerald
    "double_dqn": (59, 130, 246),   # #3B82F6 Royal Blue
    "heuristic": (245, 158, 11),    # #F59E0B Amber / Orange
}

AGENT_DIM_BAR_COLORS: dict[str, tuple[int, int, int]] = {
    "ppo": (42, 82, 78),
    "double_dqn": (46, 66, 98),
    "heuristic": (92, 66, 26),
}

COMPOUND_COLORS: dict[TireCompound, tuple[int, int, int]] = {
    TireCompound.SOFT: COL_SOFT,
    TireCompound.MEDIUM: COL_MEDIUM,
    TireCompound.HARD: COL_HARD,
}

# Compact Action Display Order for 3-Column Card 3 ("Raio-X das Políticas")
# Maps UI row -> (Compact Label, Exact RaceAction Enum Index)
ACTION_DISPLAY_ORDER: tuple[tuple[str, int], ...] = (
    ("CONS", int(RaceAction.CONSERVE)),
    ("BAL", int(RaceAction.BALANCED)),
    ("PUSH", int(RaceAction.PUSH)),
    ("PIT_S", int(RaceAction.PIT_SOFT)),
    ("PIT_M", int(RaceAction.PIT_MEDIUM)),
    ("PIT_H", int(RaceAction.PIT_HARD)),
)

# Reference Interlagos Waypoints (normalized from 660x600 design space)
_RAW_INTERLAGOS_WAYPOINTS: tuple[tuple[float, float], ...] = (
    (618.0, 380.0),  # Start/Finish (Reta Principal)
    (618.0, 260.0),
    (618.0, 165.0),
    (598.0, 105.0),  # S do Senna entry
    (530.0, 90.0),
    (472.0, 116.0),
    (452.0, 162.0),  # S do Senna switchback
    (468.0, 212.0),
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
    (448.0, 585.0),  # Junção
    (518.0, 590.0),  # Subida dos Boxes
    (575.0, 565.0),  # Curva do Café (Pit Entry)
    (616.0, 495.0),
)

_RAW_PIT_WAYPOINTS: tuple[tuple[float, float], ...] = (
    (575.0, 565.0),  # Pit Entry (Curva do Café)
    (582.0, 505.0),
    (582.0, 415.0),  # Pit Box
    (582.0, 335.0),
    (582.0, 240.0),
    (556.0, 172.0),
    (468.0, 212.0),  # Pit Exit (S do Senna exit)
)

PIT_BRANCH_PROGRESS = 0.80


def _catmull_rom_closed(
    waypoints: list[tuple[float, float]],
    num_samples: int = 640,
) -> list[tuple[float, float]]:
    """Generate a smooth closed loop through `waypoints` via Catmull-Rom splines."""
    n = len(waypoints)
    pts: list[tuple[float, float]] = []
    steps = max(3, num_samples // n)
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
    waypoints: list[tuple[float, float]],
    count: int,
) -> list[tuple[float, float]]:
    """Uniformly sample `count` points by arc length along an open polyline."""
    if len(waypoints) < 2 or count <= 1:
        return list(waypoints)
    dists = [0.0]
    for i in range(len(waypoints) - 1):
        dists.append(
            dists[-1]
            + math.hypot(
                waypoints[i + 1][0] - waypoints[i][0],
                waypoints[i + 1][1] - waypoints[i][1],
            )
        )
    total = max(1e-6, dists[-1])
    out: list[tuple[float, float]] = []
    seg = 0
    for k in range(count):
        target = (k / float(count - 1)) * total
        while seg < len(dists) - 2 and dists[seg + 1] < target:
            seg += 1
        span = max(1e-6, dists[seg + 1] - dists[seg])
        alpha = (target - dists[seg]) / span
        p1, p2 = waypoints[seg], waypoints[seg + 1]
        out.append((p1[0] + alpha * (p2[0] - p1[0]), p1[1] + alpha * (p2[1] - p1[1])))
    return out


class PitWallApp:
    """Interactive 60-FPS Pygame F1 Pit Wall Broadcast Application (3 Competitors)."""

    SPEED_OPTIONS: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0)

    def __init__(
        self,
        playback: RacePlayback,
        width: int = 1440,
        height: int = 820,
        initial_speed: float = 2.0,
        headless: bool = False,
    ) -> None:
        """Initialize Pygame surfaces, fonts, scaled Interlagos geometry, and state."""
        self.playback = playback
        self.width = max(1240, int(width))
        self.height = max(720, int(height))
        self.speed_mult = float(initial_speed)
        self.paused = False
        self.headless = headless
        self.dismissed_finish_banner = False

        pygame.init()
        pygame.font.init()

        if self.headless:
            self.screen = pygame.Surface((self.width, self.height))
        else:
            self.screen = pygame.display.set_mode(
                (self.width, self.height),
                pygame.RESIZABLE,
            )
            pygame.display.set_caption(
                "PitWall RL — Interlagos Live Telemetry (PPO vs. Double-DQN vs. Heurística)"
            )

        self.clock = pygame.time.Clock()
        self._init_fonts()

        self._cached_track_box: tuple[int, int, int, int] | None = None
        self._main_path: list[tuple[float, float]] = []
        self._pit_visual_path: list[tuple[float, float]] = []
        self._pit_lap_path: list[tuple[float, float]] = []
        self._pit_box_pt: tuple[float, float] = (0.0, 0.0)
        self._landmarks: list[tuple[str, tuple[int, int]]] = []
        self._control_rects: list[tuple[pygame.Rect, str]] = []

    def _init_fonts(self) -> None:
        """Initialize clean sans-serif and monospace fonts."""
        sans = "Segoe UI, Arial, Helvetica"
        mono = "Consolas, Courier New, monospace"
        self.f_header = pygame.font.SysFont(sans, 18, bold=True)
        self.f_card_title = pygame.font.SysFont(sans, 14, bold=True)
        self.f_body = pygame.font.SysFont(sans, 13)
        self.f_body_bold = pygame.font.SysFont(sans, 13, bold=True)
        self.f_small = pygame.font.SysFont(sans, 11)
        self.f_small_bold = pygame.font.SysFont(sans, 11, bold=True)
        self.f_tiny = pygame.font.SysFont(sans, 10, bold=True)
        self.f_mono = pygame.font.SysFont(mono, 13, bold=True)
        self.f_mono_sm = pygame.font.SysFont(mono, 11, bold=True)
        self.f_mono_xs = pygame.font.SysFont(mono, 10, bold=True)

    def _build_track_geometry(self, rect: pygame.Rect) -> None:
        """Scale Interlagos spline and pit lane cleanly inside `rect`."""
        box_key = (rect.x, rect.y, rect.width, rect.height)
        if self._cached_track_box == box_key:
            return
        self._cached_track_box = box_key

        pad_x = 42.0
        pad_top = 64.0
        pad_bot = 68.0
        avail_w = max(200.0, rect.width - 2.0 * pad_x)
        avail_h = max(200.0, rect.height - pad_top - pad_bot)

        raw_min_x, raw_max_x = 64.0, 626.0
        raw_min_y, raw_max_y = 86.0, 620.0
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

        scaled_wp = [tx(p) for p in _RAW_INTERLAGOS_WAYPOINTS]
        self._main_path = _catmull_rom_closed(scaled_wp, num_samples=665)

        scaled_pit_wp = [tx(p) for p in _RAW_PIT_WAYPOINTS]
        self._pit_visual_path = _resample_polyline(scaled_pit_wp, 180)
        self._pit_box_pt = tx((582.0, 415.0))

        branch_idx = int(PIT_BRANCH_PROGRESS * len(self._main_path))
        rem = len(self._main_path) - branch_idx
        b_pt = self._main_path[branch_idx]
        p_entry = tx((575.0, 565.0))
        p_mid = tx((582.0, 500.0))
        p_box = self._pit_box_pt
        p_out = tx((582.0, 380.0))
        p_sf = self._main_path[0]

        approach = _resample_polyline([b_pt, p_entry, p_mid, p_box], max(10, int(rem * 0.45)))
        dwell = [p_box] * max(8, int(rem * 0.25))
        rejoin = _resample_polyline([p_box, p_out, p_sf], max(6, rem - len(approach) - len(dwell)))
        self._pit_lap_path = self._main_path[:branch_idx] + approach + dwell + rejoin

        # Properly accented Portuguese circuit landmarks placed clear of curbs/asphalt
        raw_labels = [
            ("S DO SENNA", (396.0, 90.0)),
            ("RETA OPOSTA", (124.0, 244.0)),
            ("DESCIDA DO LAGO", (44.0, 632.0)),
            ("FERRADURA", (234.0, 626.0)),
            ("BICO DE PATO", (454.0, 366.0)),
            ("JUNÇÃO", (424.0, 612.0)),
        ]
        self._landmarks = []
        for name, rpt in raw_labels:
            sx, sy = tx(rpt)
            self._landmarks.append((name, (int(sx), int(sy))))

    def render_frame(self, frame: RaceFrameState) -> None:
        """Render a complete broadcast frame onto `self.screen`."""
        self.screen.fill(COL_BG)

        margin = 12
        gap = 12
        left_w = int((self.width - 2 * margin - gap) * 0.41)
        right_w = self.width - 2 * margin - gap - left_w
        full_h = self.height - 2 * margin

        left_rect = pygame.Rect(margin, margin, left_w, full_h)
        right_x = margin + left_w + gap

        # 1. Left Column: Interlagos Live Circuit + 3 Cars + Controls
        self._draw_circuit_panel(left_rect, frame)

        # 2. Right Column: Top Header + 3 Telemetry Cards
        hdr_h = 44
        hdr_rect = pygame.Rect(right_x, margin, right_w, hdr_h)
        self._draw_right_header(hdr_rect, frame)

        rem_y = margin + hdr_h + 8
        rem_h = margin + full_h - rem_y

        c1_h = int((rem_h - 16) * 0.29)
        c2_h = int((rem_h - 16) * 0.26)
        c3_h = rem_h - c1_h - c2_h - 16

        c1_rect = pygame.Rect(right_x, rem_y, right_w, c1_h)
        c2_rect = pygame.Rect(right_x, rem_y + c1_h + 8, right_w, c2_h)
        c3_rect = pygame.Rect(right_x, rem_y + c1_h + c2_h + 16, right_w, c3_h)

        self._draw_card_live_timing(c1_rect, frame)
        self._draw_card_tire_health(c2_rect, frame)
        self._draw_card_ai_xray(c3_rect, frame)

        # 3. End-of-Race Summary Banner (Lap 50)
        if frame.race_finished and not self.dismissed_finish_banner:
            self._draw_finish_banner(left_rect, frame)

        if not self.headless:
            pygame.display.flip()

    def _draw_card_frame(self, rect: pygame.Rect, title: str, right_subtitle: str = "") -> int:
        """Draw standard broadcast card container and header, returning content start y."""
        pygame.draw.rect(self.screen, COL_CARD, rect, border_radius=10)
        pygame.draw.rect(self.screen, COL_BORDER, rect, width=1, border_radius=10)

        t_surf = self.f_card_title.render(title, True, COL_TEXT)
        self.screen.blit(t_surf, (rect.x + 14, rect.y + 7))

        if right_subtitle:
            sub_surf = self.f_small.render(right_subtitle, True, COL_MUTED)
            self.screen.blit(
                sub_surf,
                (rect.right - sub_surf.get_width() - 14, rect.y + 9),
            )

        div_y = rect.y + 29
        pygame.draw.line(
            self.screen,
            COL_BORDER,
            (rect.x + 12, div_y),
            (rect.right - 12, div_y),
            1,
        )
        return div_y + 6

    def _draw_compound_circle(
        self,
        cx: int,
        cy: int,
        compound: TireCompound,
        radius: int = 9,
    ) -> None:
        """Draw Pirelli-style circular compound indicator (S / M / H)."""
        col = COMPOUND_COLORS[compound]
        letter = compound.name[0]
        pygame.draw.circle(self.screen, (14, 17, 23), (cx, cy), radius)
        pygame.draw.circle(self.screen, col, (cx, cy), radius, width=2)
        lbl = self.f_tiny.render(letter, True, col)
        self.screen.blit(lbl, lbl.get_rect(center=(cx, cy)))

    def _draw_check_icon(self, cx: int, cy: int, color: tuple[int, int, int]) -> None:
        """Draw crisp vector checkmark (never relies on missing OS Unicode glyphs)."""
        pts = [(cx - 5, cy), (cx - 1, cy + 4), (cx + 6, cy - 4)]
        pygame.draw.lines(self.screen, color, False, pts, 2)

    def _draw_circuit_panel(self, rect: pygame.Rect, frame: RaceFrameState) -> None:
        """Render Interlagos track, Pit Lane, sectors, 3 interpolated cars, and controls."""
        pygame.draw.rect(self.screen, COL_CARD, rect, border_radius=10)
        pygame.draw.rect(self.screen, COL_BORDER, rect, width=1, border_radius=10)

        self._build_track_geometry(rect)

        title_s = self.f_card_title.render(
            "AUTÓDROMO DE INTERLAGOS • AO VIVO", True, COL_TEXT
        )
        self.screen.blit(title_s, (rect.x + 14, rect.y + 10))

        sub_s = self.f_small.render(
            "4.309 km • 3 Competidores Sincronizados • S1 / S2 / S3", True, COL_MUTED
        )
        self.screen.blit(sub_s, (rect.x + 14, rect.y + 29))

        status_label = (
            "CORRIDA ENCERRADA"
            if frame.race_finished
            else ("PAUSADO" if self.paused else f"AO VIVO {self.speed_mult:g}x")
        )
        status_col = (
            (0, 212, 170)
            if not self.paused and not frame.race_finished
            else (245, 158, 11)
        )
        st_surf = self.f_small_bold.render(status_label, True, status_col)
        pill_w = st_surf.get_width() + 26
        pill_rect = pygame.Rect(rect.right - pill_w - 14, rect.y + 11, pill_w, 24)
        pygame.draw.rect(self.screen, COL_CARD_INNER, pill_rect, border_radius=6)
        pygame.draw.rect(self.screen, status_col, pill_rect, width=1, border_radius=6)
        pygame.draw.circle(
            self.screen, status_col, (pill_rect.x + 10, pill_rect.centery), 4
        )
        self.screen.blit(st_surf, (pill_rect.x + 18, pill_rect.y + 4))

        n_pts = len(self._main_path)

        # 1. Track Outer Border & Subtle Curbs
        for i in range(n_pts):
            p1 = self._main_path[i]
            p2 = self._main_path[(i + 1) % n_pts]
            pygame.draw.line(self.screen, (31, 38, 49), p1, p2, 30)

        for i in range(n_pts):
            p1 = self._main_path[i]
            p2 = self._main_path[(i + 1) % n_pts]
            curb = (205, 42, 42) if (i // 11) % 2 == 0 else (226, 232, 240)
            pygame.draw.line(self.screen, curb, p1, p2, 24)

        # 2. Pit Lane Tarmac
        for i in range(len(self._pit_visual_path) - 1):
            p1 = self._pit_visual_path[i]
            p2 = self._pit_visual_path[i + 1]
            pygame.draw.line(self.screen, (28, 35, 46), p1, p2, 14)
        for i in range(len(self._pit_visual_path) - 1):
            p1 = self._pit_visual_path[i]
            p2 = self._pit_visual_path[i + 1]
            pygame.draw.line(self.screen, (58, 69, 86), p1, p2, 9)

        # 3. Main Circuit Asphalt & Racing Groove
        for i in range(n_pts):
            p1 = self._main_path[i]
            p2 = self._main_path[(i + 1) % n_pts]
            pygame.draw.line(self.screen, (43, 51, 64), p1, p2, 20)
            if i % 2 == 0:
                pygame.draw.circle(
                    self.screen, (43, 51, 64), (int(p1[0]), int(p1[1])), 10
                )

        for i in range(0, n_pts, 2):
            p1 = self._main_path[i]
            p2 = self._main_path[(i + 1) % n_pts]
            pygame.draw.line(self.screen, (33, 40, 52), p1, p2, 2)

        # 4. Sector Tick Indicators (S1 at 32%, S2 at 70%)
        for sec_label, frac in (("S1", 0.32), ("S2", 0.70)):
            s_idx = int(frac * n_pts) % n_pts
            sp = self._main_path[s_idx]
            sp_next = self._main_path[(s_idx + 2) % n_pts]
            ang = math.atan2(sp_next[1] - sp[1], sp_next[0] - sp[0]) + math.pi / 2.0
            nx, ny = math.cos(ang), math.sin(ang)
            pygame.draw.line(
                self.screen,
                (100, 116, 139),
                (sp[0] - nx * 12, sp[1] - ny * 12),
                (sp[0] + nx * 12, sp[1] + ny * 12),
                2,
            )
            stxt = self.f_tiny.render(sec_label, True, (148, 163, 184))
            self.screen.blit(stxt, (int(sp[0] + nx * 15 - 6), int(sp[1] + ny * 15 - 6)))

        # 5. Pit Box Badge & Checkered Start/Finish Line
        pbx, pby = int(self._pit_box_pt[0]), int(self._pit_box_pt[1])
        pit_rect = pygame.Rect(pbx - 15, pby - 12, 30, 24)
        pygame.draw.rect(self.screen, (255, 215, 0), pit_rect, border_radius=4)
        pit_lbl = self.f_tiny.render("PIT", True, (14, 17, 23))
        self.screen.blit(pit_lbl, pit_lbl.get_rect(center=pit_rect.center))

        sf_pt = self._main_path[0]
        sf_x, sf_y = int(sf_pt[0]) - 12, int(sf_pt[1]) - 4
        for c_i in range(6):
            for r_i in range(2):
                col = (255, 255, 255) if (c_i + r_i) % 2 == 0 else (14, 17, 23)
                pygame.draw.rect(
                    self.screen,
                    col,
                    pygame.Rect(sf_x + c_i * 4, sf_y + r_i * 4, 4, 4),
                )

        # 6. Discrete Landmark Labels
        for lm_name, lm_pos in self._landmarks:
            lm_s = self.f_tiny.render(lm_name, True, (118, 130, 148))
            self.screen.blit(lm_s, lm_pos)

        # 7. Compute 3 Car Positions & De-conflict Floating Badges
        lane_offsets = {
            "heuristic": -5.0,
            "double_dqn": 0.0,
            "ppo": 5.0,
        }
        # Preferred badge anchor offsets per competitor so bunched cars fan out cleanly
        pref_tag_offsets = {
            "ppo": (20, -24),
            "double_dqn": (-22, -26),
            "heuristic": (-22, 12),
        }

        car_draw_items: list[dict[str, object]] = []
        pit_banners: list[tuple[str, tuple[int, int, int], TireCompound]] = []

        # Draw cars from P3 -> P1 so P1 renders cleanly on top
        for car in reversed(frame.standings):
            path = self._pit_lap_path if car.in_pit_lane else self._main_path
            idx = int(car.lap_progress * (len(path) - 1))
            idx = max(0, min(len(path) - 1, idx))
            p_cur = path[idx]
            p_nxt = path[(idx + 3) % len(path)]
            ang = math.atan2(p_nxt[1] - p_cur[1], p_nxt[0] - p_cur[0])

            lat = 0.0 if car.in_pit_lane else lane_offsets.get(car.key, 0.0)
            nx = -math.sin(ang) * lat
            ny = math.cos(ang) * lat
            cx = p_cur[0] + nx
            cy = p_cur[1] + ny

            ag_col = AGENT_COLORS[car.key]
            comp_col = COMPOUND_COLORS[car.active_compound]

            cos_a, sin_a = math.cos(ang), math.sin(ang)
            nose = (cx + cos_a * 10.5, cy + sin_a * 10.5)
            rear_l = (cx - cos_a * 7.5 - sin_a * 6.0, cy - sin_a * 7.5 + cos_a * 6.0)
            rear_r = (cx - cos_a * 7.5 + sin_a * 6.0, cy - sin_a * 7.5 - cos_a * 6.0)

            pygame.draw.circle(self.screen, (10, 12, 16), (int(cx), int(cy)), 9)
            pygame.draw.polygon(self.screen, ag_col, [nose, rear_l, rear_r])
            pygame.draw.polygon(self.screen, (14, 17, 23), [nose, rear_l, rear_r], width=1)
            pygame.draw.circle(self.screen, comp_col, (int(cx), int(cy)), 3)

            tag_s = self.f_tiny.render(car.short_tag, True, ag_col)
            dx_pref, dy_pref = pref_tag_offsets.get(car.key, (0, -22))
            tw, th = tag_s.get_width() + 6, 13
            tx_rect = int(cx + dx_pref) - tw // 2
            ty_rect = int(cy + dy_pref)
            tx_rect = max(rect.x + 8, min(rect.right - tw - 8, tx_rect))
            ty_rect = max(rect.y + 52, min(rect.bottom - 66 - th, ty_rect))

            car_draw_items.append(
                {
                    "car": car,
                    "cx": cx,
                    "cy": cy,
                    "col": ag_col,
                    "surf": tag_s,
                    "rect": pygame.Rect(tx_rect, ty_rect, tw, th),
                }
            )

            if car.in_pit_lane and car.pit_target_compound is not None:
                pit_banners.append((car.display_name, ag_col, car.pit_target_compound))

        # Deterministic pairwise de-confliction pass for car badges (including PIT box)
        placed_rects: list[pygame.Rect] = [pit_rect.inflate(4, 4)]
        # Process leader first so P1 keeps its closest anchor
        for item in reversed(car_draw_items):
            r: pygame.Rect = item["rect"]  # type: ignore[assignment]
            attempts = 0
            while any(r.inflate(4, 2).colliderect(pr) for pr in placed_rects) and attempts < 8:
                shift = -15 if (attempts % 2 == 0) else 16 * ((attempts + 1) // 2)
                r = r.move(0, shift)
                r.x = max(rect.x + 8, min(rect.right - r.width - 8, r.x))
                r.y = max(rect.y + 52, min(rect.bottom - 66 - r.height, r.y))
                attempts += 1
            item["rect"] = r
            placed_rects.append(r)

        # Render subtle connector lines & de-conflicted badges
        for item in car_draw_items:
            r = item["rect"]          # type: ignore[assignment]
            cx = float(item["cx"])    # type: ignore[arg-type]
            cy = float(item["cy"])    # type: ignore[arg-type]
            ag_col = item["col"]      # type: ignore[assignment]
            tag_s = item["surf"]      # type: ignore[assignment]

            if math.hypot(r.centerx - cx, r.centery - cy) > 15.0:
                pygame.draw.line(
                    self.screen,
                    ag_col,
                    (int(cx), int(cy)),
                    r.center,
                    1,
                )
            pygame.draw.rect(self.screen, (14, 17, 23), r, border_radius=3)
            pygame.draw.rect(self.screen, ag_col, r, width=1, border_radius=3)
            self.screen.blit(tag_s, (r.x + 3, r.y))

        # 8. Temporary Visual PIT STOP Badge(s) when any agent enters Pit Lane
        for b_idx, (ag_name, ag_col, target_comp) in enumerate(pit_banners):
            comp_col = COMPOUND_COLORS[target_comp]
            txt = f"BOX! {ag_name.upper()} -> PIT {target_comp.name}"
            b_surf = self.f_small_bold.render(txt, True, (14, 17, 23))
            bw = b_surf.get_width() + 20
            bx = rect.x + 14
            by = rect.bottom - 80 - b_idx * 26
            b_rect = pygame.Rect(bx, by, bw, 23)
            pygame.draw.rect(self.screen, comp_col, b_rect, border_radius=6)
            pygame.draw.rect(self.screen, ag_col, b_rect, width=2, border_radius=6)
            self.screen.blit(b_surf, b_surf.get_rect(center=b_rect.center))

        # 9. Clean Controls Bar at Bottom of Circuit Card
        self._draw_controls_bar(rect)

    def _draw_controls_bar(self, panel_rect: pygame.Rect) -> None:
        """Render interactive hotkey bar along the base of the circuit panel."""
        bar_h = 42
        bar_rect = pygame.Rect(
            panel_rect.x + 10,
            panel_rect.bottom - bar_h - 8,
            panel_rect.width - 20,
            bar_h,
        )
        pygame.draw.rect(self.screen, COL_CARD_INNER, bar_rect, border_radius=8)
        pygame.draw.rect(self.screen, COL_BORDER, bar_rect, width=1, border_radius=8)

        items = [
            ("play", "[SPACE] Pause" if not self.paused else "[SPACE] Play"),
            ("step", "[->] +1 Volta"),
            ("speed", f"[1-4] {self.speed_mult:g}x"),
            ("reset", "[R] Reiniciar"),
            ("seed", f"[S] Seed {self.playback.seed}"),
        ]

        self._control_rects.clear()
        n = len(items)
        pad = 6
        btn_w = (bar_rect.width - pad * (n + 1)) // n
        btn_h = bar_rect.height - 10

        for i, (cmd, label) in enumerate(items):
            bx = bar_rect.x + pad + i * (btn_w + pad)
            by = bar_rect.y + 5
            brect = pygame.Rect(bx, by, btn_w, btn_h)
            self._control_rects.append((brect, cmd))

            active = cmd == "play" and self.paused
            bg = (35, 44, 58) if active else (24, 30, 39)
            pygame.draw.rect(self.screen, bg, brect, border_radius=6)
            pygame.draw.rect(self.screen, COL_BORDER, brect, width=1, border_radius=6)
            t_s = self.f_tiny.render(label, True, COL_TEXT)
            self.screen.blit(t_s, t_s.get_rect(center=brect.center))

    def _draw_right_header(self, rect: pygame.Rect, frame: RaceFrameState) -> None:
        """Render top telemetry bar with race title, lap counter, seed badge, and progress bar."""
        pygame.draw.rect(self.screen, COL_CARD, rect, border_radius=10)
        pygame.draw.rect(self.screen, COL_BORDER, rect, width=1, border_radius=10)

        hdr = self.f_header.render("PIT WALL RL • TELEMETRIA & CÉREBRO DAS IAs", True, COL_TEXT)
        self.screen.blit(hdr, (rect.x + 14, rect.y + 7))

        lap_str = f"VOLTA {frame.leader_lap:02d}/{frame.total_laps:02d}  •  SEED #{frame.seed}"
        lap_surf = self.f_mono.render(lap_str, True, (0, 212, 170))
        self.screen.blit(
            lap_surf,
            (rect.right - lap_surf.get_width() - 14, rect.y + 9),
        )

        p_rect = pygame.Rect(rect.x + 14, rect.bottom - 8, rect.width - 28, 4)
        pygame.draw.rect(self.screen, COL_BORDER, p_rect, border_radius=2)
        ratio = min(1.0, frame.sim_time / max(1e-6, frame.max_sim_time))
        fill_w = int(p_rect.width * ratio)
        if fill_w > 0:
            pygame.draw.rect(
                self.screen,
                (0, 212, 170),
                pygame.Rect(p_rect.x, p_rect.y, fill_w, 4),
                border_radius=2,
            )

    def _draw_card_live_timing(self, rect: pygame.Rect, frame: RaceFrameState) -> None:
        """Render Card 1: Live Timing / Classification Leaderboard (3 rows: P1..P3)."""
        y0 = self._draw_card_frame(
            rect,
            "LIVE TIMING • CLASSIFICAÇÃO EM PISTA",
            "PPO vs. Double-DQN vs. Heurística",
        )

        w = rect.width
        cols = [
            (16, "POS"),
            (68, "AGENTE"),
            (int(w * 0.34), "PNEU"),
            (int(w * 0.45), "PITS"),
            (int(w * 0.56), "REGRA FIA"),
            (int(w * 0.72), "ÚLT. VOLTA"),
            (int(w * 0.86), "GAP AO VIVO"),
        ]

        for cx, cname in cols:
            cs = self.f_tiny.render(cname, True, COL_MUTED)
            self.screen.blit(cs, (rect.x + cx, y0))

        row_y = y0 + 17
        n_rows = max(1, len(frame.standings))
        avail_h = rect.bottom - row_y - 6
        row_h = max(24, avail_h // n_rows)

        for car in frame.standings:
            r_rect = pygame.Rect(rect.x + 12, row_y, rect.width - 24, row_h - 4)
            pygame.draw.rect(self.screen, COL_CARD_INNER, r_rect, border_radius=5)
            ag_col = AGENT_COLORS[car.key]

            pygame.draw.rect(
                self.screen,
                ag_col,
                pygame.Rect(r_rect.x, r_rect.y, 4, r_rect.height),
                border_radius=2,
            )

            cy = r_rect.centery

            pos_s = self.f_mono.render(f"P{car.position}", True, COL_TEXT)
            self.screen.blit(pos_s, (rect.x + 18, cy - pos_s.get_height() // 2))

            ag_s = self.f_body_bold.render(car.display_name, True, ag_col)
            self.screen.blit(ag_s, (rect.x + 68, cy - ag_s.get_height() // 2))

            self._draw_compound_circle(
                rect.x + int(w * 0.34) + 14,
                cy,
                car.active_compound,
                radius=9,
            )

            pit_s = self.f_mono.render(f"{car.pit_stops}", True, COL_TEXT)
            self.screen.blit(
                pit_s,
                (rect.x + int(w * 0.45) + 8, cy - pit_s.get_height() // 2),
            )

            fia_x = rect.x + int(w * 0.56)
            if car.fia_compliant:
                self._draw_check_icon(fia_x + 7, cy, (34, 197, 94))
                fia_s = self.f_small_bold.render("OK", True, (34, 197, 94))
                self.screen.blit(fia_s, (fia_x + 17, cy - fia_s.get_height() // 2))
            else:
                fia_s = self.f_small_bold.render("...", True, (245, 158, 11))
                self.screen.blit(fia_s, (fia_x + 8, cy - fia_s.get_height() // 2))

            ll_s = self.f_mono.render(f"{car.last_lap_time:5.1f}s", True, COL_TEXT)
            self.screen.blit(
                ll_s,
                (rect.x + int(w * 0.72), cy - ll_s.get_height() // 2),
            )

            if car.position == 1:
                gap_txt = "LEADER"
                gap_col = (0, 212, 170)
            else:
                gap_txt = f"+{car.gap_to_leader_s:4.1f}s"
                gap_col = COL_TEXT if car.gap_to_leader_s < 10.0 else (245, 158, 11)
            g_s = self.f_mono.render(gap_txt, True, gap_col)
            self.screen.blit(
                g_s,
                (rect.x + int(w * 0.86), cy - g_s.get_height() // 2),
            )

            row_y += row_h

    def _draw_card_tire_health(self, rect: pygame.Rect, frame: RaceFrameState) -> None:
        """Render Card 2: Tire Wear (%) Progress Bars & Tire Cliff Markers for all 3 cars."""
        y0 = self._draw_card_frame(
            rect,
            "SAÚDE DOS PNEUS & LIMIAR DE TIRE CLIFF",
            "Linha Vermelha = Tire Cliff (Soft 65% | Med 72% | Hard 80%)",
        )

        ordered_keys = ("ppo", "double_dqn", "heuristic")
        avail_h = rect.bottom - y0 - 6
        row_h = max(24, avail_h // len(ordered_keys))

        label_w = 142
        bar_x = rect.x + label_w + 18
        bar_w = rect.width - label_w - 118

        for idx, key in enumerate(ordered_keys):
            car = frame.by_key[key]
            ry = y0 + idx * row_h
            cy = ry + row_h // 2
            ag_col = AGENT_COLORS[key]

            ag_s = self.f_body_bold.render(car.display_name, True, ag_col)
            self.screen.blit(ag_s, (rect.x + 14, cy - ag_s.get_height() // 2))
            self._draw_compound_circle(
                rect.x + label_w - 2,
                cy,
                car.active_compound,
                radius=8,
            )

            bh = 13
            by = cy - bh // 2
            b_rect = pygame.Rect(bar_x, by, bar_w, bh)
            pygame.draw.rect(self.screen, COL_CARD_INNER, b_rect, border_radius=4)

            cliff_x = bar_x + int(bar_w * car.cliff_threshold)
            cliff_zone = pygame.Rect(cliff_x, by, bar_x + bar_w - cliff_x, bh)
            pygame.draw.rect(self.screen, (58, 20, 24), cliff_zone, border_radius=4)

            wear_clamped = min(1.0, max(0.0, car.live_wear))
            fill_w = int(bar_w * wear_clamped)
            in_cliff = wear_clamped >= car.cliff_threshold
            bar_col = (
                COL_SOFT
                if in_cliff
                else ((245, 158, 11) if wear_clamped >= car.cliff_threshold - 0.12 else ag_col)
            )
            if fill_w > 0:
                pygame.draw.rect(
                    self.screen,
                    bar_col,
                    pygame.Rect(bar_x, by, fill_w, bh),
                    border_radius=4,
                )

            pygame.draw.rect(self.screen, COL_BORDER, b_rect, width=1, border_radius=4)

            pygame.draw.line(
                self.screen,
                COL_SOFT,
                (cliff_x, by - 3),
                (cliff_x, by + bh + 3),
                2,
            )

            pct_txt = f"{car.live_wear * 100:4.1f}% / {int(car.cliff_threshold * 100)}%"
            pct_col = COL_SOFT if in_cliff else COL_TEXT
            pct_s = self.f_mono_sm.render(pct_txt, True, pct_col)
            self.screen.blit(pct_s, (bar_x + bar_w + 10, cy - pct_s.get_height() // 2))

    def _select_xray_fonts(
        self, col_w: int
    ) -> tuple[pygame.font.Font, pygame.font.Font, pygame.font.Font]:
        """Select crisp uniform fonts for all 3 X-Ray sub-cards without header collision."""
        probe_left = self.f_small_bold.size("Double-DQN — Q(s, a)")[0]
        probe_right = self.f_mono_sm.size("max Q=-99.9")[0]
        if probe_left + probe_right + 20 <= col_w:
            return self.f_small_bold, self.f_mono_sm, self.f_mono_sm

        probe_right_xs = self.f_mono_xs.size("max Q=-99.9")[0]
        if probe_left + probe_right_xs + 18 <= col_w:
            return self.f_small_bold, self.f_mono_xs, self.f_mono_xs

        return self.f_tiny, self.f_mono_xs, self.f_mono_xs

    def _draw_q_subpanel(
        self,
        box: pygame.Rect,
        car: CompetitorLiveState,
        header_title: str,
        f_hdr: pygame.font.Font,
        f_hdr_val: pygame.font.Font,
        f_row_val: pygame.font.Font,
    ) -> None:
        """Render the Double-DQN Q(s, a) sub-card inside Card 3."""
        ag_col = AGENT_COLORS[car.key]
        dim_col = AGENT_DIM_BAR_COLORS[car.key]

        pygame.draw.rect(self.screen, COL_CARD_INNER, box, border_radius=8)
        pygame.draw.rect(self.screen, COL_BORDER, box, width=1, border_radius=8)

        hdr_s = f_hdr.render(header_title, True, ag_col)
        q_vals = car.q_values or (0.0,) * 6
        q_min = min(q_vals)
        q_max = car.max_q if car.max_q is not None else max(q_vals)
        q_span = max(1e-4, max(q_vals) - q_min)

        mq_s = f_hdr_val.render(f"max Q={q_max:+.1f}", True, COL_TEXT)
        hdr_cy = box.y + 13
        self.screen.blit(hdr_s, (box.x + 8, hdr_cy - hdr_s.get_height() // 2))
        self.screen.blit(
            mq_s, (box.right - mq_s.get_width() - 8, hdr_cy - mq_s.get_height() // 2)
        )
        pygame.draw.line(
            self.screen,
            (30, 37, 48),
            (box.x + 7, box.y + 24),
            (box.right - 7, box.y + 24),
            1,
        )

        rows_top = box.y + 27
        row_step = max(18, (box.height - 31) // 6)
        pad_x = 8
        lbl_w = 38
        val_w = f_row_val.size("-99.9")[0] + 5
        bx_start = box.x + pad_x + lbl_w + 5
        bw_max = max(36, box.width - 2 * pad_x - lbl_w - val_w - 9)

        for i, (act_label, act_idx) in enumerate(ACTION_DISPLAY_ORDER):
            ry = rows_top + i * row_step
            cy = ry + row_step // 2
            qv = float(q_vals[act_idx])
            is_best = car.chosen_action == act_idx

            norm_q = 0.08 + 0.92 * ((qv - q_min) / q_span)
            l_col = ag_col if is_best else COL_MUTED
            ls = self.f_tiny.render(act_label, True, l_col)
            self.screen.blit(ls, (box.x + pad_x, cy - ls.get_height() // 2))

            bh = min(12, row_step - 5)
            track_r = pygame.Rect(bx_start, cy - bh // 2, bw_max, bh)
            pygame.draw.rect(self.screen, (26, 32, 42), track_r, border_radius=4)

            fw = int(bw_max * norm_q)
            f_col = ag_col if is_best else dim_col
            pygame.draw.rect(
                self.screen,
                f_col,
                pygame.Rect(bx_start, cy - bh // 2, fw, bh),
                border_radius=4,
            )
            if is_best:
                pygame.draw.rect(
                    self.screen, ag_col, track_r, width=1, border_radius=4
                )

            qs = f_row_val.render(f"{qv:+.1f}", True, l_col)
            self.screen.blit(
                qs, (box.right - pad_x - qs.get_width(), cy - qs.get_height() // 2)
            )

    def _draw_heuristic_subpanel(
        self,
        box: pygame.Rect,
        car: CompetitorLiveState,
        f_hdr: pygame.font.Font,
        f_hdr_val: pygame.font.Font,
        f_row_val: pygame.font.Font,
    ) -> None:
        """Render Heuristic deterministic rule sub-card inside Card 3."""
        ag_col = AGENT_COLORS["heuristic"]

        pygame.draw.rect(self.screen, COL_CARD_INNER, box, border_radius=8)
        pygame.draw.rect(self.screen, COL_BORDER, box, width=1, border_radius=8)

        hdr_s = f_hdr.render("Heurística — Regra", True, ag_col)
        hdr_cy = box.y + 13
        self.screen.blit(hdr_s, (box.x + 8, hdr_cy - hdr_s.get_height() // 2))

        rule_tag = car.rule_tag or (
            "V==25"
            if car.current_lap == 25
            else (
                "V>=45"
                if car.current_lap >= 45
                else ("V1-24" if car.current_lap < 25 else "V26-44")
            )
        )
        tag_s = f_hdr_val.render(rule_tag, True, ag_col)
        badge_w = tag_s.get_width() + 10
        badge_h = 16
        badge_r = pygame.Rect(
            box.right - badge_w - 7, hdr_cy - badge_h // 2, badge_w, badge_h
        )
        pygame.draw.rect(self.screen, (38, 29, 16), badge_r, border_radius=4)
        pygame.draw.rect(self.screen, ag_col, badge_r, width=1, border_radius=4)
        self.screen.blit(tag_s, tag_s.get_rect(center=badge_r.center))

        pygame.draw.line(
            self.screen,
            (30, 37, 48),
            (box.x + 7, box.y + 24),
            (box.right - 7, box.y + 24),
            1,
        )

        rule_vec = car.rule_vector or tuple(
            1.0 if idx == car.chosen_action else 0.0 for idx in range(len(RaceAction))
        )
        rows_top = box.y + 27
        row_step = max(18, (box.height - 31) // 6)
        pad_x = 8
        lbl_w = 38
        val_w = f_row_val.size("100%")[0] + 5
        bx_start = box.x + pad_x + lbl_w + 5
        bw_max = max(36, box.width - 2 * pad_x - lbl_w - val_w - 9)

        for i, (act_label, act_idx) in enumerate(ACTION_DISPLAY_ORDER):
            ry = rows_top + i * row_step
            cy = ry + row_step // 2
            rv = float(rule_vec[act_idx])
            is_active = rv >= 0.5

            l_col = ag_col if is_active else COL_MUTED
            ls = self.f_tiny.render(act_label, True, l_col)
            self.screen.blit(ls, (box.x + pad_x, cy - ls.get_height() // 2))

            bh = min(12, row_step - 5)
            track_r = pygame.Rect(bx_start, cy - bh // 2, bw_max, bh)
            pygame.draw.rect(self.screen, (26, 32, 42), track_r, border_radius=4)

            fw = int(bw_max * min(1.0, max(0.0, rv)))
            if fw > 0:
                pygame.draw.rect(
                    self.screen,
                    ag_col,
                    pygame.Rect(bx_start, cy - bh // 2, fw, bh),
                    border_radius=4,
                )
            if is_active:
                pygame.draw.rect(
                    self.screen, ag_col, track_r, width=1, border_radius=4
                )

            txt = "ON" if is_active else "--"
            vs = f_row_val.render(txt, True, l_col)
            self.screen.blit(
                vs, (box.right - pad_x - vs.get_width(), cy - vs.get_height() // 2)
            )

    def _draw_card_ai_xray(self, rect: pygame.Rect, frame: RaceFrameState) -> None:
        """Render Card 3: 3-Column Policy X-Ray (PPO | Double-DQN | Heurística)."""
        y0 = self._draw_card_frame(
            rect,
            "RAIO-X DAS POLÍTICAS EM TEMPO REAL",
            "PPO pi(a|s)  •  Double-DQN Q(s,a)  •  Heurística Regra",
        )

        ppo_car = frame.by_key["ppo"]
        dbl_car = frame.by_key["double_dqn"]
        heu_car = frame.by_key["heuristic"]

        outer_pad = 10
        col_gap = 8
        total_w = rect.width - 2 * outer_pad - 2 * col_gap
        base_w = total_w // 3
        rem_w = total_w - 3 * base_w
        col_h = rect.bottom - y0 - 8

        boxes: list[pygame.Rect] = []
        cur_x = rect.x + outer_pad
        for idx in range(3):
            w_i = base_w + (1 if idx < rem_w else 0)
            boxes.append(pygame.Rect(cur_x, y0, w_i, col_h))
            cur_x += w_i + col_gap

        box1, box2, box3 = boxes
        f_hdr, f_hdr_val, f_row_val = self._select_xray_fonts(base_w)

        # ---------------------------------------------------------------------
        # Sub-panel 1 (Left): PPO — pi(a | s) + V(s)
        # ---------------------------------------------------------------------
        pygame.draw.rect(self.screen, COL_CARD_INNER, box1, border_radius=8)
        pygame.draw.rect(self.screen, COL_BORDER, box1, width=1, border_radius=8)

        ppo_hdr = f_hdr.render("PPO — pi(a | s)", True, AGENT_COLORS["ppo"])
        v_val = ppo_car.state_value if ppo_car.state_value is not None else 0.0
        v_surf = f_hdr_val.render(f"V(s)={v_val:+.1f}", True, COL_TEXT)
        hdr_cy = box1.y + 13
        self.screen.blit(ppo_hdr, (box1.x + 8, hdr_cy - ppo_hdr.get_height() // 2))
        self.screen.blit(
            v_surf, (box1.right - v_surf.get_width() - 8, hdr_cy - v_surf.get_height() // 2)
        )
        pygame.draw.line(
            self.screen,
            (30, 37, 48),
            (box1.x + 7, box1.y + 24),
            (box1.right - 7, box1.y + 24),
            1,
        )

        probs = ppo_car.action_probs or (0.0,) * 6
        rows_top = box1.y + 27
        row_step = max(18, (box1.height - 31) // 6)
        pad_x = 8
        lbl_w = 38
        val_w = f_row_val.size("100%")[0] + 5
        bx_start = box1.x + pad_x + lbl_w + 5
        bw_max = max(36, box1.width - 2 * pad_x - lbl_w - val_w - 9)

        for i, (act_label, act_idx) in enumerate(ACTION_DISPLAY_ORDER):
            ry = rows_top + i * row_step
            cy = ry + row_step // 2
            prob = float(probs[act_idx])
            is_chosen = ppo_car.chosen_action == act_idx

            l_col = AGENT_COLORS["ppo"] if is_chosen else COL_MUTED
            ls = self.f_tiny.render(act_label, True, l_col)
            self.screen.blit(ls, (box1.x + pad_x, cy - ls.get_height() // 2))

            bh = min(12, row_step - 5)
            track_r = pygame.Rect(bx_start, cy - bh // 2, bw_max, bh)
            pygame.draw.rect(self.screen, (26, 32, 42), track_r, border_radius=4)

            fw = int(bw_max * min(1.0, max(0.0, prob)))
            if fw > 0:
                f_col = AGENT_COLORS["ppo"] if is_chosen else AGENT_DIM_BAR_COLORS["ppo"]
                pygame.draw.rect(
                    self.screen,
                    f_col,
                    pygame.Rect(bx_start, cy - bh // 2, fw, bh),
                    border_radius=4,
                )
            if is_chosen:
                pygame.draw.rect(
                    self.screen, AGENT_COLORS["ppo"], track_r, width=1, border_radius=4
                )

            ps = f_row_val.render(f"{prob * 100:3.0f}%", True, l_col)
            self.screen.blit(
                ps, (box1.right - pad_x - ps.get_width(), cy - ps.get_height() // 2)
            )

        # ---------------------------------------------------------------------
        # Sub-panel 2 (Center): Double-DQN — Q(s, a)
        # ---------------------------------------------------------------------
        self._draw_q_subpanel(
            box2, dbl_car, "Double-DQN — Q(s, a)", f_hdr, f_hdr_val, f_row_val
        )

        # ---------------------------------------------------------------------
        # Sub-panel 3 (Right): Heurística — Regra
        # ---------------------------------------------------------------------
        self._draw_heuristic_subpanel(box3, heu_car, f_hdr, f_hdr_val, f_row_val)

    def _draw_finish_banner(self, left_rect: pygame.Rect, frame: RaceFrameState) -> None:
        """Render clean End-of-Race 3-competitor summary banner at Lap 50."""
        bw = left_rect.width - 24
        bh = 196
        bx = left_rect.x + 12
        by = left_rect.bottom - bh - 56

        banner = pygame.Rect(bx, by, bw, bh)
        overlay = pygame.Surface((bw, bh), pygame.SRCALPHA)
        overlay.fill((14, 17, 23, 242))
        self.screen.blit(overlay, (bx, by))

        win_col = AGENT_COLORS[frame.winner.key]
        pygame.draw.rect(self.screen, win_col, banner, width=2, border_radius=10)

        banner_title = f"FIM DE CORRIDA (50 VOLTAS) • VENCEDOR: {frame.winner.display_name.upper()}"
        t_surf = self.f_header.render(banner_title, True, win_col)
        if t_surf.get_width() > bw - 24:
            t_surf = self.f_card_title.render(banner_title, True, win_col)
        self.screen.blit(t_surf, (bx + 12, by + 8))

        dbl_car = frame.by_key["double_dqn"]
        ppo_car = frame.by_key["ppo"]
        rl_delta = abs(dbl_car.total_race_time - ppo_car.total_race_time)
        heur_gain = frame.heuristic_total_time - frame.winner.total_race_time

        dbl_pits = "[" + ",".join(str(p) for p in dbl_car.pit_laps) + "]"
        ppo_pits = "[" + ",".join(str(p) for p in ppo_car.pit_laps) + "]"
        if dbl_car.pit_laps < ppo_car.pit_laps:
            duel_txt = f"Undercut {dbl_pits} vs Overcut {ppo_pits} (Δ={rl_delta:.2f}s)"
        elif ppo_car.pit_laps < dbl_car.pit_laps:
            duel_txt = f"Undercut {ppo_pits} vs Overcut {dbl_pits} (Δ={rl_delta:.2f}s)"
        else:
            duel_txt = f"Duelo D-DQN {dbl_pits} vs PPO {ppo_pits} (Δ={rl_delta:.2f}s)"

        sub_txt = f"Seed #{frame.seed} • {duel_txt} • -{heur_gain:.1f}s vs Heur."
        sub = self.f_small.render(sub_txt, True, COL_MUTED)
        if sub.get_width() > bw - 24:
            sub = self.f_tiny.render(sub_txt, True, COL_MUTED)
        self.screen.blit(sub, (bx + 12, by + 32))

        pygame.draw.line(
            self.screen, COL_BORDER, (bx + 10, by + 52), (banner.right - 10, by + 52), 1
        )

        final_order = sorted(frame.standings, key=lambda c: c.total_race_time)
        ry = by + 59
        for rank_idx, car in enumerate(final_order, start=1):
            ag_col = AGENT_COLORS[car.key]
            saved = frame.heuristic_total_time - car.total_race_time
            saved_str = (
                f"-{saved:.2f}s"
                if saved > 0.01
                else ("Base" if abs(saved) <= 0.01 else f"+{-saved:.2f}s")
            )
            pits_compact = ",".join(str(p) for p in car.pit_laps)
            stint_compact = car.stint_sequence.replace(" ", "")

            if car.key == "double_dqn" and dbl_car.pit_laps < ppo_car.pit_laps:
                strat_tag = f"Undercut V[{pits_compact}] {stint_compact}"
            elif car.key == "ppo" and dbl_car.pit_laps < ppo_car.pit_laps:
                strat_tag = f"Overcut V[{pits_compact}] {stint_compact}"
            else:
                strat_tag = f"V[{pits_compact}] {stint_compact}"

            line_rect = pygame.Rect(bx + 10, ry, bw - 20, 39)
            pygame.draw.rect(self.screen, COL_CARD, line_rect, border_radius=5)
            pygame.draw.rect(self.screen, COL_BORDER, line_rect, width=1, border_radius=5)

            p_lbl = self.f_mono.render(f"P{rank_idx}", True, COL_TEXT)
            n_lbl = self.f_body_bold.render(car.display_name, True, ag_col)
            t_lbl = self.f_mono_sm.render(
                f"{car.total_race_time:7.2f}s ({saved_str})", True, COL_TEXT
            )
            st_lbl = self.f_mono_xs.render(strat_tag, True, COL_MUTED)

            cy = line_rect.centery
            self.screen.blit(p_lbl, (line_rect.x + 8, cy - p_lbl.get_height() // 2))
            self.screen.blit(n_lbl, (line_rect.x + 36, cy - n_lbl.get_height() // 2))
            self.screen.blit(t_lbl, (line_rect.x + 142, cy - t_lbl.get_height() // 2))
            self.screen.blit(
                st_lbl,
                (line_rect.right - st_lbl.get_width() - 8, cy - st_lbl.get_height() // 2),
            )
            ry += 44

    def save_screenshot(self, path: str | Path) -> None:
        """Save current `self.screen` surface to a PNG file."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        pygame.image.save(self.screen, str(out))

    def _trigger_command(self, cmd: str) -> None:
        """Execute UI playback command."""
        if cmd == "play":
            if self.playback.is_finished:
                self.playback.reset()
                self.dismissed_finish_banner = False
                self.paused = False
            else:
                self.paused = not self.paused
        elif cmd == "step":
            self.paused = True
            self.playback.step_one_lap()
        elif cmd == "speed":
            if self.speed_mult in self.SPEED_OPTIONS:
                idx = (self.SPEED_OPTIONS.index(self.speed_mult) + 1) % len(self.SPEED_OPTIONS)
                self.speed_mult = self.SPEED_OPTIONS[idx]
            else:
                self.speed_mult = 2.0
        elif cmd == "reset":
            self.playback.reset()
            self.dismissed_finish_banner = False
        elif cmd == "seed":
            self.playback.cycle_seed()
            self.dismissed_finish_banner = False

    def run(self) -> None:
        """Execute main 60-FPS interactive event loop."""
        running = True
        while running:
            dt = self.clock.tick(60) / 1000.0

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                    break
                elif event.type == pygame.VIDEORESIZE and not self.headless:
                    self.width = max(1240, event.w)
                    self.height = max(720, event.h)
                    self.screen = pygame.display.set_mode(
                        (self.width, self.height),
                        pygame.RESIZABLE,
                    )
                    self._cached_track_box = None
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                        break
                    elif event.key == pygame.K_SPACE:
                        self._trigger_command("play")
                    elif event.key == pygame.K_RIGHT:
                        self._trigger_command("step")
                    elif event.key == pygame.K_1:
                        self.speed_mult = 1.0
                    elif event.key == pygame.K_2:
                        self.speed_mult = 2.0
                    elif event.key == pygame.K_3:
                        self.speed_mult = 4.0
                    elif event.key == pygame.K_4:
                        self.speed_mult = 8.0
                    elif event.key == pygame.K_r:
                        self._trigger_command("reset")
                    elif event.key == pygame.K_s:
                        self._trigger_command("seed")
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    for brect, cmd in self._control_rects:
                        if brect.collidepoint(event.pos):
                            self._trigger_command(cmd)
                            break

            if not self.paused:
                frame = self.playback.advance(dt, speed_mult=self.speed_mult)
            else:
                frame = self.playback.get_frame_state()

            self.render_frame(frame)

        self.close()

    def close(self) -> None:
        """Cleanly shut down Pygame display and font subsystems."""
        pygame.quit()
