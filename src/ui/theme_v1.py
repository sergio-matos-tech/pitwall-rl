"""F1 Broadcast Color Palette, Pirelli 5-Compound Styling, and Drawing Helpers (v1)."""

from __future__ import annotations

import pygame

from src.envs.race_v1_config import CompoundV1, RaceActionV1

# =============================================================================
# Carbon Dark F1 Broadcast Palette (#0B0E14 aesthetic)
# =============================================================================
COL_BG = (11, 14, 20)            # #0B0E14 Deep carbon backdrop
COL_CARD = (18, 23, 33)          # #121721 Primary broadcast card
COL_CARD_INNER = (13, 17, 25)    # #0D1119 Recessed telemetry sub-panel
COL_CARD_ALT = (24, 31, 44)      # #181F2C Elevated pill / header bar
COL_BORDER = (38, 48, 66)        # #263042 Crisp 1px card border
COL_BORDER_BRIGHT = (62, 78, 106)
COL_TEXT = (243, 246, 252)       # Primary high-contrast white
COL_TEXT_SOFT = (214, 223, 237)  # Secondary value text (mobile-legible)
COL_MUTED = (164, 178, 200)      # Telemetry labels / subtitles (+25% luminance for mobile)

# Status & Accent Colors
COL_GREEN_OK = (34, 197, 94)     # #22C55E FIA / Green flag
COL_SC_AMBER = (245, 158, 11)    # #F59E0B Safety Car gold/amber
COL_SC_BRIGHT = (253, 224, 71)   # #FDE047 Safety Car highlight
COL_RAIN_BLUE = (56, 189, 248)   # #38BDF8 Rain / Wetness cyan-blue
COL_WET_DEEP = (14, 165, 233)    # #0EA5E9 Heavy rain / Full Wet
COL_DANGER = (239, 68, 68)       # #EF4444 Cliff / Spin / Dirty air high

# Competitor Signature Colors
AGENT_COLORS_V1: dict[str, tuple[int, int, int]] = {
    "ppo": (0, 229, 168),         # #00E5A8 Electric Emerald
    "double_dqn": (56, 189, 248), # #38BDF8 Broadcast Cyan-Blue
    "heuristic": (245, 158, 11),  # #F59E0B Amber / Orange
}

AGENT_DIM_COLORS_V1: dict[str, tuple[int, int, int]] = {
    "ppo": (18, 72, 60),
    "double_dqn": (22, 64, 92),
    "heuristic": (84, 58, 20),
}

SPEAKER_COLORS_V1: dict[str, tuple[int, int, int]] = {
    "ppo": (0, 229, 168),
    "double_dqn": (56, 189, 248),
    "heuristic": (245, 158, 11),
    "sc": (253, 224, 71),
    "weather": (96, 165, 250),
}

# Official F1 Pirelli 5-Compound Palette
COMPOUND_COLORS_V1: dict[CompoundV1, tuple[int, int, int]] = {
    CompoundV1.SOFT: (235, 24, 18),    # Red
    CompoundV1.MEDIUM: (250, 204, 21), # Yellow
    CompoundV1.HARD: (241, 245, 249),  # White
    CompoundV1.INTER: (34, 197, 94),   # Green
    CompoundV1.WET: (14, 165, 233),    # Blue
}

COMPOUND_SHORT_V1: dict[CompoundV1, str] = {
    CompoundV1.SOFT: "S",
    CompoundV1.MEDIUM: "M",
    CompoundV1.HARD: "H",
    CompoundV1.INTER: "I",
    CompoundV1.WET: "W",
}

COMPOUND_LABEL_V1: dict[CompoundV1, str] = {
    CompoundV1.SOFT: "SOFT",
    CompoundV1.MEDIUM: "MED",
    CompoundV1.HARD: "HARD",
    CompoundV1.INTER: "INTER",
    CompoundV1.WET: "WET",
}

# 8-Action Compact Display Order for 3-Column Policy X-Ray
ACTION_ROWS_V1: tuple[tuple[str, int, CompoundV1 | None], ...] = (
    ("PUSH", int(RaceActionV1.PUSH), None),
    ("BAL", int(RaceActionV1.BALANCED), None),
    ("CONS", int(RaceActionV1.CONSERVE), None),
    ("PIT_S", int(RaceActionV1.PIT_SOFT), CompoundV1.SOFT),
    ("PIT_M", int(RaceActionV1.PIT_MEDIUM), CompoundV1.MEDIUM),
    ("PIT_H", int(RaceActionV1.PIT_HARD), CompoundV1.HARD),
    ("PIT_I", int(RaceActionV1.PIT_INTER), CompoundV1.INTER),
    ("PIT_W", int(RaceActionV1.PIT_WET), CompoundV1.WET),
)


class BroadcastFonts:
    """Crisp typographic hierarchy tuned for 1920x1080 F1 telemetry broadcast."""

    def __init__(self, scale: float = 1.0) -> None:
        sans = "Segoe UI, Bahnschrift, Arial, Helvetica"
        mono = "Consolas, Cascadia Mono, Courier New, monospace"

        def sz(px: int) -> int:
            return max(9, int(round(px * scale)))

        self.title_lg = pygame.font.SysFont(sans, sz(21), bold=True)
        self.title_md = pygame.font.SysFont(sans, sz(16), bold=True)
        self.card_hdr = pygame.font.SysFont(sans, sz(14), bold=True)
        self.body_bold = pygame.font.SysFont(sans, sz(14), bold=True)
        self.body = pygame.font.SysFont(sans, sz(13), bold=False)
        self.small_bold = pygame.font.SysFont(sans, sz(12), bold=True)
        self.small = pygame.font.SysFont(sans, sz(12), bold=False)
        self.tiny = pygame.font.SysFont(sans, sz(11), bold=True)
        self.micro = pygame.font.SysFont(sans, sz(10), bold=True)

        self.mono_lg = pygame.font.SysFont(mono, sz(16), bold=True)
        self.mono_md = pygame.font.SysFont(mono, sz(14), bold=True)
        self.mono_sm = pygame.font.SysFont(mono, sz(12), bold=True)
        self.mono_xs = pygame.font.SysFont(mono, sz(11), bold=True)


def lerp_color(
    c1: tuple[int, int, int], c2: tuple[int, int, int], t: float
) -> tuple[int, int, int]:
    """Linearly blend two RGB colors with `t in [0, 1]`."""
    a = max(0.0, min(1.0, float(t)))
    return (
        int(round(c1[0] + a * (c2[0] - c1[0]))),
        int(round(c1[1] + a * (c2[1] - c1[1]))),
        int(round(c1[2] + a * (c2[2] - c1[2]))),
    )


def draw_card(
    surface: pygame.Surface,
    rect: pygame.Rect,
    fonts: BroadcastFonts,
    title: str,
    subtitle: str = "",
    accent: tuple[int, int, int] | None = None,
) -> int:
    """Draw a dark F1 telemetry card container + header, returning content top `y`."""
    pygame.draw.rect(surface, COL_CARD, rect, border_radius=10)
    border_col = accent if accent is not None else COL_BORDER
    pygame.draw.rect(surface, border_col, rect, width=1, border_radius=10)

    # Subtle left accent bar on title
    bar_col = accent if accent is not None else COL_RAIN_BLUE
    pygame.draw.rect(
        surface,
        bar_col,
        pygame.Rect(rect.x + 12, rect.y + 9, 3, 15),
        border_radius=2,
    )

    t_surf = fonts.card_hdr.render(title, True, COL_TEXT)
    surface.blit(t_surf, (rect.x + 21, rect.y + 7))

    if subtitle:
        sub_surf = fonts.small.render(subtitle, True, COL_MUTED)
        surface.blit(sub_surf, (rect.right - sub_surf.get_width() - 14, rect.y + 8))

    div_y = rect.y + 30
    pygame.draw.line(surface, COL_BORDER, (rect.x + 12, div_y), (rect.right - 12, div_y), 1)
    return div_y + 7


def draw_pirelli_pill(
    surface: pygame.Surface,
    fonts: BroadcastFonts,
    x: int,
    cy: int,
    compound: CompoundV1,
    compact: bool = False,
) -> int:
    """Draw an official F1 Pirelli tire ring + compound label, returning pill width."""
    col = COMPOUND_COLORS_V1[compound]
    letter = COMPOUND_SHORT_V1[compound]
    r = 10 if not compact else 8
    cx = x + r + 2
    pygame.draw.circle(surface, COL_BG, (cx, cy), r)
    pygame.draw.circle(surface, col, (cx, cy), r, width=2)
    l_surf = (fonts.tiny if not compact else fonts.micro).render(letter, True, COL_TEXT)
    surface.blit(l_surf, l_surf.get_rect(center=(cx, cy)))

    if compact:
        return 2 * r + 4

    name_txt = COMPOUND_LABEL_V1[compound]
    n_surf = fonts.small_bold.render(name_txt, True, col)
    surface.blit(n_surf, (cx + r + 6, cy - n_surf.get_height() // 2))
    return 2 * r + 10 + n_surf.get_width()


def draw_vector_check(
    surface: pygame.Surface, cx: int, cy: int, color: tuple[int, int, int], size: int = 5
) -> None:
    """Draw a crisp anti-aliased vector checkmark independent of OS glyph fonts."""
    pts = [
        (cx - size, cy),
        (cx - 1, cy + size - 1),
        (cx + size + 1, cy - size + 1),
    ]
    pygame.draw.lines(surface, color, False, pts, 2)
