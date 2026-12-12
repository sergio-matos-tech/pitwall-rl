"""F1 Broadcast Pit Wall Pygame UI for RaceStrategy-v1 (1920x1080, 60 FPS).

Keeps the academic `v0` UI (`pitwall_app.py`) completely untouched while providing
a full-HD F1 broadcast visualization for stochastic Interlagos races:
  - Left ~52%: Animated Interlagos circuit (`InterlagosRendererV1`) with real
    pit-lane detour, dynamic asphalt wetness shader, diagonal rain streaks,
    Safety Car / VSC banner & pace car, and interactive playback controls.
  - Right ~48%:
      1. Live Timing Tower (POS, AGENT, TIRE + WEAR, FIA badge, PITS, LAST LAP, GAP)
      2. Weather Radar & Track Conditions Strip (Wetness %, 5-Lap Forecast Radar, Traffic)
      3. Live Gap-to-Heuristic Sparkline (with Rain blue bands & SC/VSC amber bands)
      4. 3-Column Policy X-Ray (PPO pi(a|s), Double-DQN Q(s,a), Heuristic rule trigger)
      5. F1 Team Radio / Decision Feed (live state-triggered engineer callouts)
"""

from __future__ import annotations

import math
import numpy as np
import pygame

from src.envs.race_v1_config import RainRegime, TrackStatus
from src.ui.interlagos_renderer_v1 import InterlagosRendererV1
from src.ui.race_playback_v1 import RaceFrameStateV1, RacePlaybackV1
from src.ui.theme_v1 import (
    ACTION_ROWS_V1,
    AGENT_COLORS_V1,
    AGENT_DIM_COLORS_V1,
    COL_BG,
    COL_BORDER,
    COL_BORDER_BRIGHT,
    COL_CARD_ALT,
    COL_CARD_INNER,
    COL_DANGER,
    COL_GREEN_OK,
    COL_MUTED,
    COL_RAIN_BLUE,
    COL_SC_AMBER,
    COL_SC_BRIGHT,
    COL_TEXT,
    COL_TEXT_SOFT,
    COL_WET_DEEP,
    COMPOUND_COLORS_V1,
    SPEAKER_COLORS_V1,
    BroadcastFonts,
    draw_card,
    draw_pirelli_pill,
    draw_vector_check,
)


class PitWallV1App:
    """1920x1080 60-FPS F1 Broadcast Pit Wall Application for `RaceStrategy-v1`."""

    SPEED_OPTIONS: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0)

    def __init__(
        self,
        playback: RacePlaybackV1,
        width: int = 1920,
        height: int = 1080,
        initial_speed: float = 2.0,
        headless: bool = False,
        broadcast_mode: bool = False,
    ) -> None:
        self.playback = playback
        self.width = max(1280, int(width))
        self.height = max(720, int(height))
        self.speed_mult = float(initial_speed)
        self.paused = False
        self.headless = bool(headless)
        self.broadcast_mode = bool(broadcast_mode)
        self.show_forecast_overlay = True
        self.dismissed_finish_banner = False
        self.anim_clock_s: float = 0.0

        pygame.init()
        pygame.font.init()

        if self.headless:
            self.screen = pygame.Surface((self.width, self.height))
        else:
            self.screen = pygame.display.set_mode(
                (self.width, self.height), pygame.RESIZABLE
            )
            pygame.display.set_caption(
                f"PitWall RL v2 — Interlagos Broadcast Telemetry (Seed #{self.playback.seed})"
            )

        self.clock = pygame.time.Clock()
        font_scale = min(self.width / 1920.0, self.height / 1080.0)
        self.fonts = BroadcastFonts(scale=max(0.78, font_scale))
        self.circuit = InterlagosRendererV1(self.fonts)

    def _rebuild_layout_fonts(self) -> None:
        font_scale = min(self.width / 1920.0, self.height / 1080.0)
        self.fonts = BroadcastFonts(scale=max(0.78, font_scale))
        self.circuit = InterlagosRendererV1(self.fonts)

    def capture_rgb_array(self) -> np.ndarray:
        """Return current rendered frame as `(height, width, 3)` `uint8` RGB array."""
        raw = pygame.image.tobytes(self.screen, "RGB")
        arr = np.frombuffer(raw, dtype=np.uint8).reshape((self.height, self.width, 3))
        return arr.copy()

    def render_frame(
        self, frame: RaceFrameStateV1, dt_anim: float = 1.0 / 60.0
    ) -> None:
        """Render one full 1920x1080 F1 broadcast frame onto `self.screen`."""
        self.anim_clock_s += max(0.0, float(dt_anim))
        self.screen.fill(COL_BG)

        margin = 14
        col_gap = 14
        row_gap = 10

        usable_w = self.width - 2 * margin - col_gap
        left_w = int(round(usable_w * 0.518))
        right_w = usable_w - left_w
        full_h = self.height - 2 * margin

        left_rect = pygame.Rect(margin, margin, left_w, full_h)
        right_x = margin + left_w + col_gap

        # 1. Left ~52%: Animated Interlagos Circuit + Pit Detour + Weather + SC
        self.circuit.draw(
            surface=self.screen,
            rect=left_rect,
            frame=frame,
            paused=self.paused,
            speed_mult=self.speed_mult,
            show_forecast_overlay=self.show_forecast_overlay,
            anim_clock_s=self.anim_clock_s,
            show_controls=not self.broadcast_mode,
        )

        # 2. Right ~48%: 5 Stacked F1 Telemetry & AI Brain Cards
        avail_h = full_h - 4 * row_gap
        h_timing = int(round(avail_h * 0.194))
        h_weather = int(round(avail_h * 0.148))
        h_spark = int(round(avail_h * 0.214))
        h_xray = int(round(avail_h * 0.284))
        h_radio = avail_h - (h_timing + h_weather + h_spark + h_xray)

        y = margin
        r_timing = pygame.Rect(right_x, y, right_w, h_timing)
        y += h_timing + row_gap
        r_weather = pygame.Rect(right_x, y, right_w, h_weather)
        y += h_weather + row_gap
        r_spark = pygame.Rect(right_x, y, right_w, h_spark)
        y += h_spark + row_gap
        r_xray = pygame.Rect(right_x, y, right_w, h_xray)
        y += h_xray + row_gap
        r_radio = pygame.Rect(right_x, y, right_w, h_radio)

        self._draw_timing_tower(r_timing, frame)
        self._draw_weather_strip(r_weather, frame)
        self._draw_gap_sparkline(r_spark, frame)
        self._draw_policy_xray(r_xray, frame)
        self._draw_team_radio(r_radio, frame)

        # 3. Checkered-Flag Lap 50 Summary Card (anchored inside Left Panel)
        if frame.race_finished and not self.dismissed_finish_banner:
            self._draw_finish_summary(left_rect, frame)

        if not self.headless:
            pygame.display.flip()

    # =========================================================================
    # Right Card 1: Live Timing Tower
    # =========================================================================
    def _draw_timing_tower(self, rect: pygame.Rect, frame: RaceFrameStateV1) -> None:
        f = self.fonts
        sub = f"50 LAPS  •  INTERLAGOS GP  •  SEED #{frame.seed}"
        cy_top = draw_card(self.screen, rect, f, "LIVE TIMING TOWER", sub, accent=(225, 6, 0))

        # Column X offsets relative to rect.x
        c_pos = rect.x + 14
        c_ag = rect.x + 62
        c_tire = rect.x + int(rect.width * 0.285)
        c_fia = rect.x + int(rect.width * 0.535)
        c_pit = rect.x + int(rect.width * 0.655)
        c_last = rect.x + int(rect.width * 0.725)
        c_gap = rect.x + int(rect.width * 0.850)

        for lbl, cx in (
            ("POS", c_pos),
            ("COMPETITOR", c_ag),
            ("TIRE & WEAR", c_tire),
            ("FIA 2-COMP", c_fia),
            ("PITS", c_pit),
            ("LAST LAP", c_last),
            ("GAP", c_gap),
        ):
            s = f.micro.render(lbl, True, COL_MUTED)
            self.screen.blit(s, (cx, cy_top))

        rows_y = cy_top + 18
        avail_rows_h = rect.bottom - rows_y - 8
        row_h = max(32, avail_rows_h // 3)

        for idx, car in enumerate(frame.standings):
            ry = rows_y + idx * row_h
            row_rect = pygame.Rect(rect.x + 10, ry, rect.width - 20, row_h - 4)
            pygame.draw.rect(self.screen, COL_CARD_INNER, row_rect, border_radius=6)
            ag_col = AGENT_COLORS_V1[car.key]
            if idx == 0:
                pygame.draw.rect(self.screen, (32, 56, 52), row_rect, width=1, border_radius=6)

            mid_y = row_rect.centery

            # POS pill
            pos_rect = pygame.Rect(c_pos, mid_y - 11, 36, 22)
            pos_bg = ag_col if idx == 0 else COL_CARD_ALT
            pos_fg = COL_BG if idx == 0 else COL_TEXT
            pygame.draw.rect(self.screen, pos_bg, pos_rect, border_radius=4)
            ps = f.mono_sm.render(f"P{car.position}", True, pos_fg)
            self.screen.blit(ps, ps.get_rect(center=pos_rect.center))

            # Agent bar + name + stint breadcrumb
            pygame.draw.rect(
                self.screen,
                ag_col,
                pygame.Rect(c_ag, row_rect.y + 5, 3, row_rect.height - 10),
                border_radius=2,
            )
            ns = f.body_bold.render(car.display_name, True, COL_TEXT)
            self.screen.blit(ns, (c_ag + 9, row_rect.y + 3))
            st_str = car.stint_sequence if len(car.stint_sequence) <= 20 else car.stint_sequence[-20:]
            ss = f.micro.render(f"Stints: {st_str}", True, COL_MUTED)
            self.screen.blit(ss, (c_ag + 9, row_rect.bottom - ss.get_height() - 3))

            # Pirelli Tire Pill + Live Wear % Bar
            pill_w = draw_pirelli_pill(
                self.screen, f, c_tire, mid_y, car.active_compound, compact=False
            )
            wear_pct = int(round(car.live_wear * 100))
            bar_x = c_tire + pill_w + 8
            bar_w = max(46, c_fia - bar_x - 46)
            bar_rect = pygame.Rect(bar_x, mid_y - 5, bar_w, 10)
            pygame.draw.rect(self.screen, (28, 35, 48), bar_rect, border_radius=4)
            w_col = (
                COL_DANGER
                if car.live_wear >= car.cliff_threshold
                else (COL_SC_AMBER if car.live_wear >= car.cliff_threshold - 0.12 else COL_GREEN_OK)
            )
            fill_w = int(round(bar_w * car.live_wear))
            if fill_w > 0:
                pygame.draw.rect(
                    self.screen,
                    w_col,
                    pygame.Rect(bar_x, mid_y - 5, fill_w, 10),
                    border_radius=4,
                )
            ws = f.mono_xs.render(f"{wear_pct:2d}%", True, w_col)
            self.screen.blit(ws, (bar_rect.right + 5, mid_y - ws.get_height() // 2))

            # FIA Rule Badge
            fia_rect = pygame.Rect(c_fia, mid_y - 10, 82, 20)
            if car.fia_compliant:
                pygame.draw.rect(self.screen, (15, 54, 34), fia_rect, border_radius=4)
                pygame.draw.rect(self.screen, COL_GREEN_OK, fia_rect, width=1, border_radius=4)
                draw_vector_check(self.screen, fia_rect.x + 11, mid_y, COL_GREEN_OK, size=4)
                lbl_fia = "WET OK" if car.fia_waived else "2-DRY"
                fs = f.micro.render(lbl_fia, True, COL_GREEN_OK)
                self.screen.blit(fs, (fia_rect.x + 21, mid_y - fs.get_height() // 2))
            else:
                pygame.draw.rect(self.screen, COL_CARD_ALT, fia_rect, border_radius=4)
                pygame.draw.rect(self.screen, COL_BORDER_BRIGHT, fia_rect, width=1, border_radius=4)
                fs = f.micro.render("1/2 DRY", True, COL_MUTED)
                self.screen.blit(fs, fs.get_rect(center=fia_rect.center))

            # Pits count
            pit_s = f.mono_md.render(str(car.pit_stops), True, COL_TEXT)
            self.screen.blit(pit_s, (c_pit + 8, mid_y - pit_s.get_height() // 2))

            # Last Lap time
            lt_s = f.mono_sm.render(f"{car.last_lap_time:6.2f}s", True, COL_TEXT_SOFT)
            self.screen.blit(lt_s, (c_last, mid_y - lt_s.get_height() // 2))

            # Gap / Pit Badge
            if car.is_dnf:
                g_rect = pygame.Rect(c_gap, mid_y - 10, 74, 20)
                pygame.draw.rect(self.screen, (90, 20, 20), g_rect, border_radius=4)
                gs = f.micro.render("DNF", True, COL_DANGER)
                self.screen.blit(gs, gs.get_rect(center=g_rect.center))
            elif car.in_pit_lane:
                g_rect = pygame.Rect(c_gap, mid_y - 10, 88, 20)
                pygame.draw.rect(self.screen, (185, 32, 24), g_rect, border_radius=4)
                p_txt = (
                    f"BOX {car.pit_box_elapsed_s:.1f}s"
                    if car.pit_phase == "box"
                    else "IN PIT"
                )
                gs = f.micro.render(p_txt, True, COL_TEXT)
                self.screen.blit(gs, gs.get_rect(center=g_rect.center))
            elif idx == 0:
                g_rect = pygame.Rect(c_gap, mid_y - 10, 76, 20)
                pygame.draw.rect(self.screen, (16, 62, 48), g_rect, border_radius=4)
                pygame.draw.rect(self.screen, ag_col, g_rect, width=1, border_radius=4)
                gs = f.micro.render("LEADER", True, ag_col)
                self.screen.blit(gs, gs.get_rect(center=g_rect.center))
            else:
                gs = f.mono_md.render(f"+{car.gap_to_leader_s:0.1f}s", True, COL_TEXT)
                self.screen.blit(gs, (c_gap, mid_y - gs.get_height() // 2))

    # =========================================================================
    # Right Card 2: Weather Radar & Track Conditions Strip
    # =========================================================================
    def _draw_weather_strip(self, rect: pygame.Rect, frame: RaceFrameStateV1) -> None:
        f = self.fonts
        tr = frame.track
        sub = f"REGIME: {tr.rain_regime.name}  •  PIT LOSS: {tr.current_pit_loss_s:.1f}s"
        cy_top = draw_card(
            self.screen,
            rect,
            f,
            "WEATHER RADAR & TRACK CONDITIONS",
            sub,
            accent=COL_RAIN_BLUE,
        )

        pad = 12
        inner_h = rect.bottom - cy_top - 8
        gap = 10
        avail_w = rect.width - 2 * pad - 2 * gap
        w1 = int(avail_w * 0.33)
        w2 = int(avail_w * 0.37)
        w3 = avail_w - w1 - w2

        b1 = pygame.Rect(rect.x + pad, cy_top, w1, inner_h)
        b2 = pygame.Rect(b1.right + gap, cy_top, w2, inner_h)
        b3 = pygame.Rect(b2.right + gap, cy_top, w3, inner_h)

        for b in (b1, b2, b3):
            pygame.draw.rect(self.screen, COL_CARD_INNER, b, border_radius=7)
            pygame.draw.rect(self.screen, COL_BORDER, b, width=1, border_radius=7)

        # --- Sub-panel 1: Track Wetness % & Optimal Tire Window ---
        wet = tr.track_wetness
        wet_pct = int(round(wet * 100))
        l1 = f.micro.render("TRACK WETNESS", True, COL_MUTED)
        self.screen.blit(l1, (b1.x + 10, b1.y + 7))

        val_col = (
            COL_WET_DEEP
            if wet >= 0.65
            else (COL_GREEN_OK if wet >= 0.20 else COL_TEXT)
        )
        v1 = f.mono_lg.render(f"{wet_pct:2d}%", True, val_col)
        self.screen.blit(v1, (b1.right - v1.get_width() - 10, b1.y + 5))

        meter = pygame.Rect(b1.x + 10, b1.y + 34, b1.width - 20, 14)
        pygame.draw.rect(self.screen, (26, 33, 46), meter, border_radius=5)
        if wet > 0.005:
            fw = max(4, int(round(meter.width * wet)))
            pygame.draw.rect(
                self.screen,
                val_col,
                pygame.Rect(meter.x, meter.y, fw, meter.height),
                border_radius=5,
            )
        # Crossover ticks at 20% (INTER) and 65% (WET)
        for th_val in (0.20, 0.65):
            tx = meter.x + int(round(meter.width * th_val))
            pygame.draw.line(
                self.screen, COL_TEXT, (tx, meter.y - 2), (tx, meter.bottom + 2), 1
            )

        zone_lbl = (
            "FULL WET ZONE (>=65%)"
            if wet >= 0.65
            else ("INTER ZONE (20-65%)" if wet >= 0.20 else "SLICK ZONE (<20%)")
        )
        zs = f.micro.render(zone_lbl, True, val_col)
        self.screen.blit(zs, (b1.x + 10, meter.bottom + 9))

        # --- Sub-panel 2: 5-Lap Forecast Radar ---
        fc_pct = int(round(tr.forecast_5lap * 100))
        delta_fc = tr.forecast_5lap - wet
        trend = (
            "RAIN INCOMING"
            if delta_fc > 0.10
            else ("DRYING TREND" if delta_fc < -0.10 else "STEADY")
        )
        trend_col = (
            COL_RAIN_BLUE
            if delta_fc > 0.10
            else (COL_GREEN_OK if delta_fc < -0.10 else COL_TEXT_SOFT)
        )
        l2 = f.micro.render(f"5-LAP FORECAST: {fc_pct}%", True, COL_MUTED)
        self.screen.blit(l2, (b2.x + 10, b2.y + 7))
        ts = f.micro.render(trend, True, trend_col)
        self.screen.blit(ts, (b2.right - ts.get_width() - 10, b2.y + 7))

        bars = [wet, *tr.upcoming_wetness_5]
        tags = ("NOW", "+1L", "+2L", "+3L", "+4L", "+5L")
        chart_top = b2.y + 26
        chart_bot = b2.bottom - 18
        max_bh = max(18, chart_bot - chart_top)
        slot_w = (b2.width - 20) // 6
        bar_w = max(14, slot_w - 8)

        # Dashed 20% INTER threshold line across forecast bars
        y_20 = chart_bot - int(round(0.20 * max_bh))
        for dx in range(b2.x + 10, b2.right - 10, 8):
            pygame.draw.line(self.screen, (72, 92, 118), (dx, y_20), (dx + 4, y_20), 1)

        for idx, (bv, btag) in enumerate(zip(bars, tags)):
            bx = b2.x + 12 + idx * slot_w
            bh = max(2, int(round(bv * max_bh)))
            bc = (
                COL_WET_DEEP
                if bv >= 0.65
                else (COL_GREEN_OK if bv >= 0.20 else (98, 112, 136))
            )
            pygame.draw.rect(
                self.screen,
                (26, 33, 46),
                pygame.Rect(bx, chart_top, bar_w, max_bh),
                border_radius=3,
            )
            pygame.draw.rect(
                self.screen,
                bc,
                pygame.Rect(bx, chart_bot - bh, bar_w, bh),
                border_radius=3,
            )
            bs = f.micro.render(btag, True, COL_TEXT if idx == 0 else COL_MUTED)
            self.screen.blit(bs, (bx + bar_w // 2 - bs.get_width() // 2, chart_bot + 2))

        # --- Sub-panel 3: Live Traffic / Dirty Air ---
        l3 = f.micro.render("TRAFFIC / DIRTY AIR (>50%)", True, COL_MUTED)
        self.screen.blit(l3, (b3.x + 10, b3.y + 7))

        row_y0 = b3.y + 26
        row_step = max(18, (b3.height - 30) // 3)
        for idx, key in enumerate(("ppo", "double_dqn", "heuristic")):
            car = frame.by_key[key]
            ry = row_y0 + idx * row_step
            ag_col = AGENT_COLORS_V1[key]
            ks = f.micro.render(car.short_tag, True, ag_col)
            self.screen.blit(ks, (b3.x + 10, ry))

            tb_x = b3.x + 54
            tb_w = max(50, b3.width - 104)
            tb_rect = pygame.Rect(tb_x, ry + 2, tb_w, 10)
            pygame.draw.rect(self.screen, (26, 33, 46), tb_rect, border_radius=4)
            t_col = COL_DANGER if car.live_traffic > 0.50 else (110, 130, 158)
            fw = int(round(tb_w * car.live_traffic))
            if fw > 0:
                pygame.draw.rect(
                    self.screen,
                    t_col,
                    pygame.Rect(tb_x, ry + 2, fw, 10),
                    border_radius=4,
                )
            mid_tick = tb_x + tb_w // 2
            pygame.draw.line(
                self.screen, COL_TEXT_SOFT, (mid_tick, ry), (mid_tick, ry + 13), 1
            )
            tv_s = f.mono_xs.render(f"{int(round(car.live_traffic * 100)):2d}%", True, t_col)
            self.screen.blit(tv_s, (tb_rect.right + 5, ry - 1))

    # =========================================================================
    # Right Card 3: Live Gap-to-Heuristic Sparkline
    # =========================================================================
    def _draw_gap_sparkline(self, rect: pygame.Rect, frame: RaceFrameStateV1) -> None:
        f = self.fonts
        ppo_gap_now = frame.gap_vs_heur_ppo[-1][1] if frame.gap_vs_heur_ppo else 0.0
        ddqn_gap_now = frame.gap_vs_heur_ddqn[-1][1] if frame.gap_vs_heur_ddqn else 0.0
        sub = (
            f"+ = AHEAD OF HEURISTIC   •   "
            f"PPO {ppo_gap_now:+.1f}s   |   D-DQN {ddqn_gap_now:+.1f}s"
        )
        cy_top = draw_card(
            self.screen,
            rect,
            f,
            "TIME SAVED VS. REACTIVE HEURISTIC (LAPS 1-50)",
            sub,
            accent=AGENT_COLORS_V1["ppo"],
        )

        plot = pygame.Rect(
            rect.x + 48, cy_top + 4, rect.width - 134, rect.bottom - cy_top - 26
        )
        pygame.draw.rect(self.screen, COL_CARD_INNER, plot, border_radius=6)

        total_laps = float(frame.total_laps)

        def lx(lap_f: float) -> int:
            return plot.x + int(round((lap_f / total_laps) * plot.width))

        # 1. Shaded vertical regime bands for Rain (blue) & SC/VSC (amber)
        band_surf = pygame.Surface((plot.width, plot.height), pygame.SRCALPHA)
        for i in range(frame.total_laps):
            x0 = int(round((i / total_laps) * plot.width))
            x1 = int(round(((i + 1) / total_laps) * plot.width))
            w_lap = frame.lap_wetness_all[i]
            st_lap = frame.lap_status_all[i]
            past = (i + 1) <= math.ceil(frame.leader_continuous_lap)
            if w_lap >= 0.20:
                a_rain = int((34 if past else 14) + (46 if past else 18) * w_lap)
                pygame.draw.rect(
                    band_surf,
                    (38, 150, 235, a_rain),
                    pygame.Rect(x0, 0, max(1, x1 - x0), plot.height),
                )
            if st_lap != int(TrackStatus.GREEN):
                a_sc = 62 if past else 26
                pygame.draw.rect(
                    band_surf,
                    (245, 168, 18, a_sc),
                    pygame.Rect(x0, 0, max(1, x1 - x0), plot.height),
                )
        self.screen.blit(band_surf, plot.topleft)
        pygame.draw.rect(self.screen, COL_BORDER, plot, width=1, border_radius=6)

        # Dynamic Y scale keeping 0.0s baseline clearly visible
        all_vals = [0.0, 25.0, -20.0]
        all_vals.extend(v for _, v in frame.gap_vs_heur_ppo)
        all_vals.extend(v for _, v in frame.gap_vs_heur_ddqn)
        y_min = min(-22.0, min(all_vals) - 8.0)
        y_max = max(35.0, max(all_vals) + 10.0)
        y_span = max(1e-3, y_max - y_min)

        def vy(val: float) -> int:
            norm = (val - y_min) / y_span
            return plot.bottom - 4 - int(round(norm * (plot.height - 8)))

        # Horizontal grid + Y labels
        for tick_v in (y_min, 0.0, y_max):
            ty = vy(tick_v)
            col = AGENT_COLORS_V1["heuristic"] if abs(tick_v) < 1e-4 else (34, 43, 58)
            if abs(tick_v) < 1e-4:
                for dx in range(plot.x + 2, plot.right - 2, 10):
                    pygame.draw.line(self.screen, col, (dx, ty), (dx + 5, ty), 1)
            else:
                pygame.draw.line(self.screen, col, (plot.x + 1, ty), (plot.right - 1, ty), 1)
            ys = f.mono_xs.render(f"{tick_v:+.0f}s", True, col if abs(tick_v) < 1e-4 else COL_MUTED)
            self.screen.blit(ys, (plot.x - ys.get_width() - 5, ty - ys.get_height() // 2))

        # X lap ticks
        for lap_tick in (1, 10, 20, 30, 40, 50):
            tx = lx(float(lap_tick))
            pygame.draw.line(
                self.screen, (42, 52, 70), (tx, plot.bottom - 4), (tx, plot.bottom), 1
            )
            xs = f.micro.render(f"L{lap_tick}", True, COL_MUTED)
            self.screen.blit(xs, (tx - xs.get_width() // 2, plot.bottom + 3))

        # Current-lap vertical playhead
        cur_x = lx(min(total_laps, frame.leader_continuous_lap))
        pygame.draw.line(
            self.screen, (95, 112, 138), (cur_x, plot.y + 2), (cur_x, plot.bottom - 2), 1
        )

        # Plot Double-DQN & PPO series
        for key, series, width_px in (
            ("double_dqn", frame.gap_vs_heur_ddqn, 2),
            ("ppo", frame.gap_vs_heur_ppo, 3),
        ):
            if len(series) < 2:
                continue
            col = AGENT_COLORS_V1[key]
            pts = [(lx(lp), vy(val)) for lp, val in series]
            pygame.draw.lines(self.screen, col, False, pts, width_px)
            end_x, end_y = pts[-1]
            pygame.draw.circle(self.screen, COL_BG, (end_x, end_y), 5)
            pygame.draw.circle(self.screen, col, (end_x, end_y), 3)

        # Right-side legend & live value badges
        leg_x = plot.right + 8
        items = [
            ("PPO", ppo_gap_now, AGENT_COLORS_V1["ppo"]),
            ("D-DQN", ddqn_gap_now, AGENT_COLORS_V1["double_dqn"]),
        ]
        for idx, (lbl, val, col) in enumerate(items):
            by = plot.y + 4 + idx * 42
            pill = pygame.Rect(leg_x, by, rect.right - leg_x - 10, 36)
            pygame.draw.rect(self.screen, COL_CARD_INNER, pill, border_radius=6)
            pygame.draw.rect(self.screen, col, pill, width=1, border_radius=6)
            ls = f.micro.render(lbl, True, col)
            vs = f.mono_sm.render(f"{val:+.1f}s", True, COL_TEXT)
            self.screen.blit(ls, (pill.x + 7, pill.y + 3))
            self.screen.blit(vs, (pill.x + 7, pill.y + 17))

        # Mini band legend at bottom-right
        rain_dot = pygame.Rect(leg_x, plot.bottom - 32, 10, 10)
        pygame.draw.rect(self.screen, (38, 150, 235), rain_dot, border_radius=2)
        rs = f.micro.render("RAIN", True, COL_MUTED)
        self.screen.blit(rs, (rain_dot.right + 5, rain_dot.y - 2))

        sc_dot = pygame.Rect(leg_x, plot.bottom - 16, 10, 10)
        pygame.draw.rect(self.screen, COL_SC_AMBER, sc_dot, border_radius=2)
        scs = f.micro.render("SC/VSC", True, COL_MUTED)
        self.screen.blit(scs, (sc_dot.right + 5, sc_dot.y - 2))

    # =========================================================================
    # Right Card 4: Compact 3-Column Policy X-Ray
    # =========================================================================
    def _draw_policy_xray(self, rect: pygame.Rect, frame: RaceFrameStateV1) -> None:
        f = self.fonts
        sub = "8 ACTIONS  •  LIVE STOCHASTIC POLICY & VALUE INSPECTION"
        cy_top = draw_card(
            self.screen,
            rect,
            f,
            "AI BRAIN X-RAY  (PPO pi(a|s)  •  DOUBLE-DQN Q(s,a)  •  HEURISTIC RULE)",
            sub,
            accent=AGENT_COLORS_V1["double_dqn"],
        )

        pad = 12
        gap = 10
        sub_h = rect.bottom - cy_top - 8
        avail_w = rect.width - 2 * pad - 2 * gap
        col_w = avail_w // 3

        specs = (
            ("ppo", "PPO-Clip + GAE", "pi(a|s)"),
            ("double_dqn", "Double-DQN", "Q(s,a)"),
            ("heuristic", "Heuristic Bot", "RULE"),
        )

        for c_idx, (key, title, mode_tag) in enumerate(specs):
            sx = rect.x + pad + c_idx * (col_w + gap)
            w = col_w if c_idx < 2 else (rect.right - pad - sx)
            sub_rect = pygame.Rect(sx, cy_top, w, sub_h)
            pygame.draw.rect(self.screen, COL_CARD_INNER, sub_rect, border_radius=7)
            ag_col = AGENT_COLORS_V1[key]
            dim_col = AGENT_DIM_COLORS_V1[key]
            pygame.draw.rect(self.screen, COL_BORDER, sub_rect, width=1, border_radius=7)

            car = frame.by_key[key]

            # Sub-card header
            ts = f.small_bold.render(title, True, ag_col)
            self.screen.blit(ts, (sub_rect.x + 9, sub_rect.y + 5))

            if key == "ppo" and car.state_value is not None:
                meta_txt = f"V(s)={car.state_value:+.0f}"
            elif key == "double_dqn" and car.max_q is not None:
                meta_txt = f"Q*={car.max_q:+.2f}"
            else:
                meta_txt = car.rule_reason or mode_tag
            ms = f.micro.render(meta_txt, True, COL_TEXT_SOFT)
            self.screen.blit(ms, (sub_rect.right - ms.get_width() - 8, sub_rect.y + 7))

            pygame.draw.line(
                self.screen,
                COL_BORDER,
                (sub_rect.x + 8, sub_rect.y + 25),
                (sub_rect.right - 8, sub_rect.y + 25),
                1,
            )

            # Prepare 8-action normalized bar lengths & text values
            bars_norm = [0.0] * 8
            val_labels = [""] * 8
            if key == "ppo" and car.action_probs is not None:
                for i in range(8):
                    p = float(car.action_probs[i])
                    bars_norm[i] = float(np.clip(p, 0.0, 1.0))
                    val_labels[i] = f"{p * 100:3.0f}%"
            elif key == "double_dqn" and car.q_values is not None:
                qv = np.asarray(car.q_values, dtype=np.float64)
                q_min, q_max = float(np.min(qv)), float(np.max(qv))
                span = max(1e-4, q_max - q_min)
                for i in range(8):
                    bars_norm[i] = float(np.clip((qv[i] - q_min) / span, 0.04, 1.0))
                    val_labels[i] = f"{qv[i]:+.1f}"
            else:
                rv = car.rule_vector or tuple(
                    1.0 if i == car.chosen_action else 0.0 for i in range(8)
                )
                for i in range(8):
                    bars_norm[i] = float(rv[i])
                    val_labels[i] = "ACTIVE" if rv[i] > 0.5 else "—"

            rows_top = sub_rect.y + 29
            rows_h = sub_rect.bottom - rows_top - 5
            step_y = max(16, rows_h // 8)

            for r_idx, (act_lbl, act_id, comp_opt) in enumerate(ACTION_ROWS_V1):
                ry = rows_top + r_idx * step_y
                chosen = car.chosen_action == act_id

                if chosen:
                    hi = pygame.Rect(sub_rect.x + 5, ry - 1, sub_rect.width - 10, step_y - 1)
                    pygame.draw.rect(self.screen, (24, 33, 48), hi, border_radius=4)

                # Compound dot for PIT_* actions
                lbl_x = sub_rect.x + 9
                if comp_opt is not None:
                    pygame.draw.circle(
                        self.screen,
                        COMPOUND_COLORS_V1[comp_opt],
                        (lbl_x + 4, ry + step_y // 2 - 1),
                        3,
                    )
                    lbl_x += 11

                ls = f.micro.render(
                    act_lbl, True, ag_col if chosen else COL_TEXT_SOFT
                )
                self.screen.blit(ls, (lbl_x, ry + (step_y - ls.get_height()) // 2 - 1))

                bx = sub_rect.x + 64
                bw = max(48, sub_rect.width - 122)
                bh = max(7, step_y - 8)
                by = ry + (step_y - bh) // 2 - 1
                track_r = pygame.Rect(bx, by, bw, bh)
                pygame.draw.rect(self.screen, (22, 28, 40), track_r, border_radius=3)

                fw = int(round(bw * bars_norm[act_id]))
                if fw > 0:
                    fill_c = (
                        COMPOUND_COLORS_V1[comp_opt]
                        if (chosen and comp_opt is not None)
                        else (ag_col if chosen else dim_col)
                    )
                    pygame.draw.rect(
                        self.screen,
                        fill_c,
                        pygame.Rect(bx, by, fw, bh),
                        border_radius=3,
                    )

                vs = f.mono_xs.render(
                    val_labels[act_id], True, COL_TEXT if chosen else COL_MUTED
                )
                self.screen.blit(
                    vs,
                    (sub_rect.right - vs.get_width() - 8, ry + (step_y - vs.get_height()) // 2 - 1),
                )

    # =========================================================================
    # Right Card 5: F1 Team Radio / Decision Feed
    # =========================================================================
    def _draw_team_radio(self, rect: pygame.Rect, frame: RaceFrameStateV1) -> None:
        f = self.fonts
        sub = f"{len(frame.radio_feed)} TRANSMISSIONS  •  REAL-TIME STATE TRIGGERS"
        cy_top = draw_card(
            self.screen,
            rect,
            f,
            "F1 TEAM RADIO & RACE ENGINEER FEED",
            sub,
            accent=COL_SC_AMBER,
        )

        recent = list(frame.radio_feed[-3:])
        avail_h = rect.bottom - cy_top - 6
        row_h = max(26, avail_h // 3)

        if not recent:
            s = f.small.render(
                "Lights out at Interlagos — monitoring weather radar & pit windows...",
                True,
                COL_MUTED,
            )
            self.screen.blit(s, (rect.x + 16, cy_top + 10))
            return

        # Display newest at top or chronological? Chronological with newest highlighted at bottom
        for idx, msg in enumerate(recent):
            is_newest = idx == len(recent) - 1
            ry = cy_top + idx * row_h
            r_box = pygame.Rect(rect.x + 12, ry, rect.width - 24, row_h - 3)
            sp_col = SPEAKER_COLORS_V1.get(msg.speaker_key, COL_RAIN_BLUE)
            pygame.draw.rect(
                self.screen,
                COL_CARD_ALT if is_newest else COL_CARD_INNER,
                r_box,
                border_radius=5,
            )
            if is_newest:
                pygame.draw.rect(self.screen, sp_col, r_box, width=1, border_radius=5)

            mid_y = r_box.centery

            # Lap tag
            lap_s = f.mono_xs.render(f"L{msg.lap:02d}", True, COL_MUTED)
            self.screen.blit(lap_s, (r_box.x + 8, mid_y - lap_s.get_height() // 2))

            # Speaker badge
            sp_pill = pygame.Rect(r_box.x + 40, mid_y - 9, 78, 18)
            pygame.draw.rect(self.screen, COL_BG, sp_pill, border_radius=4)
            pygame.draw.rect(self.screen, sp_col, sp_pill, width=1, border_radius=4)
            sp_s = f.micro.render(msg.speaker, True, sp_col)
            self.screen.blit(sp_s, sp_s.get_rect(center=sp_pill.center))

            # Message text (clipped cleanly to available width)
            max_txt_w = r_box.right - sp_pill.right - 18
            txt = msg.text
            m_surf = (f.small_bold if is_newest else f.small).render(
                txt, True, COL_TEXT if is_newest else COL_TEXT_SOFT
            )
            if m_surf.get_width() > max_txt_w:
                while len(txt) > 12 and m_surf.get_width() > max_txt_w:
                    txt = txt[:-4] + "..."
                    m_surf = (f.small_bold if is_newest else f.small).render(
                        txt, True, COL_TEXT if is_newest else COL_TEXT_SOFT
                    )
            self.screen.blit(
                m_surf, (sp_pill.right + 10, mid_y - m_surf.get_height() // 2)
            )

    # =========================================================================
    # Lap 50 Checkered-Flag Summary Card
    # =========================================================================
    def _draw_finish_summary(
        self, left_rect: pygame.Rect, frame: RaceFrameStateV1
    ) -> None:
        f = self.fonts
        card_w = min(left_rect.width - 44, 620)
        card_h = 188
        bot_offset = 22 if self.broadcast_mode else 62
        card = pygame.Rect(
            left_rect.centerx - card_w // 2,
            left_rect.bottom - card_h - bot_offset,
            card_w,
            card_h,
        )

        glass = pygame.Surface((card.width, card.height), pygame.SRCALPHA)
        pygame.draw.rect(glass, (11, 15, 23, 238), glass.get_rect(), border_radius=10)
        win_col = AGENT_COLORS_V1[frame.winner.key]
        pygame.draw.rect(glass, (*win_col, 235), glass.get_rect(), width=2, border_radius=10)
        self.screen.blit(glass, card.topleft)

        ppo = frame.by_key["ppo"]
        heur = frame.by_key["heuristic"]
        saved_ppo = heur.total_race_time - ppo.total_race_time

        hdr = f.title_md.render(
            f"CHECKERED FLAG  •  {frame.winner.display_name.upper()} WINS!",
            True,
            win_col,
        )
        self.screen.blit(hdr, (card.x + 16, card.y + 10))

        sub = f.small_bold.render(
            f"PPO Time Saved vs. Heuristic: {saved_ppo:+.1f}s   •   Seed #{frame.seed}",
            True,
            COL_TEXT,
        )
        self.screen.blit(sub, (card.x + 16, card.y + 33))

        pygame.draw.line(
            self.screen,
            COL_BORDER_BRIGHT,
            (card.x + 14, card.y + 56),
            (card.right - 14, card.y + 56),
            1,
        )

        for idx, car in enumerate(frame.standings):
            ry = card.y + 66 + idx * 38
            row = pygame.Rect(card.x + 14, ry, card.width - 28, 32)
            pygame.draw.rect(self.screen, COL_CARD_INNER, row, border_radius=5)
            ag_col = AGENT_COLORS_V1[car.key]

            p_lbl = f.mono_sm.render(f"P{car.position}", True, ag_col)
            self.screen.blit(p_lbl, (row.x + 10, row.centery - p_lbl.get_height() // 2))

            n_lbl = f.small_bold.render(car.display_name, True, COL_TEXT)
            self.screen.blit(n_lbl, (row.x + 42, row.centery - n_lbl.get_height() // 2))

            st_lbl = f.mono_xs.render(
                f"{car.stint_sequence} ({car.pit_stops} stops)", True, COL_TEXT_SOFT
            )
            self.screen.blit(st_lbl, (row.x + 188, row.centery - st_lbl.get_height() // 2))

            delta_vs_h = heur.total_race_time - car.total_race_time
            t_txt = (
                f"{car.total_race_time:.1f}s (REF)"
                if car.key == "heuristic"
                else f"{car.total_race_time:.1f}s ({delta_vs_h:+.1f}s)"
            )
            t_col = COL_GREEN_OK if delta_vs_h > 0.5 else COL_TEXT_SOFT
            t_lbl = f.mono_xs.render(t_txt, True, t_col)
            self.screen.blit(
                t_lbl, (row.right - t_lbl.get_width() - 10, row.centery - t_lbl.get_height() // 2)
            )

    # =========================================================================
    # Interactive Event Handling & Main 60-FPS Loop
    # =========================================================================
    def trigger_control(self, action_id: str) -> None:
        if action_id == "toggle_pause":
            self.paused = not self.paused
        elif action_id == "step_lap":
            self.paused = True
            self.dismissed_finish_banner = False
            self.playback.step_one_lap()
        elif action_id.startswith("speed_"):
            self.speed_mult = float(action_id.split("_")[1])
        elif action_id == "restart":
            self.dismissed_finish_banner = False
            self.paused = False
            self.playback.reset(seed=self.playback.seed)
        elif action_id == "cycle_seed":
            self.dismissed_finish_banner = False
            self.paused = False
            self.playback.cycle_seed()
            if not self.headless:
                pygame.display.set_caption(
                    f"PitWall RL v2 — Interlagos Broadcast Telemetry (Seed #{self.playback.seed})"
                )
        elif action_id == "toggle_forecast":
            self.show_forecast_overlay = not self.show_forecast_overlay

    def handle_event(self, event: pygame.event.Event) -> bool:
        """Process one Pygame event; return False when the user requests exit."""
        if event.type == pygame.QUIT:
            return False
        if event.type == pygame.VIDEORESIZE and not self.headless:
            self.width = max(1280, event.w)
            self.height = max(720, event.h)
            self.screen = pygame.display.set_mode(
                (self.width, self.height), pygame.RESIZABLE
            )
            self._rebuild_layout_fonts()
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                if self.playback.is_finished and not self.dismissed_finish_banner:
                    self.dismissed_finish_banner = True
                else:
                    return False
            elif event.key == pygame.K_SPACE:
                self.trigger_control("toggle_pause")
            elif event.key == pygame.K_RIGHT:
                self.trigger_control("step_lap")
            elif event.key in (pygame.K_1, pygame.K_KP1):
                self.trigger_control("speed_1")
            elif event.key in (pygame.K_2, pygame.K_KP2):
                self.trigger_control("speed_2")
            elif event.key in (pygame.K_3, pygame.K_KP3):
                self.trigger_control("speed_4")
            elif event.key in (pygame.K_4, pygame.K_KP4):
                self.trigger_control("speed_8")
            elif event.key == pygame.K_r:
                self.trigger_control("restart")
            elif event.key == pygame.K_s:
                self.trigger_control("cycle_seed")
            elif event.key == pygame.K_f:
                self.trigger_control("toggle_forecast")
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for rect, act_id in self.circuit.control_rects:
                if rect.collidepoint(event.pos):
                    self.trigger_control(act_id)
                    break
        return True

    def run(self) -> None:
        """Run interactive 60 FPS live broadcast loop."""
        running = True
        while running:
            dt = self.clock.tick(60) / 1000.0
            for event in pygame.event.get():
                if not self.handle_event(event):
                    running = False
                    break
            if not running:
                break

            if not self.paused and not self.playback.is_finished:
                frame = self.playback.advance(dt, speed_mult=self.speed_mult)
            else:
                frame = self.playback.get_frame_state()

            self.render_frame(frame, dt_anim=dt)

        self.close()

    def close(self) -> None:
        pygame.quit()
