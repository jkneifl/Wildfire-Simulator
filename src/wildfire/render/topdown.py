"""Pure NumPy top-down renderer (SPEC 5). Does not import pygame.

Colours are computed from the observable channels only (``observe.grid``), so the image
never carries more information than the grid observation. A cell's colour depends only on
its observable channels and the global light level: no per-cell texture, no flicker.
"""

from __future__ import annotations

import numpy as np

from ..config import Config
from ..dynamics import light
from ..observe import grid
from ..state import GROUND, ROCK, WATER, WorldState
from . import palette as P


def _table(colors) -> np.ndarray:
    return np.array(colors, np.float64)


VEG = _table(P.VEG)
ASH = _table(P.ASH)
FIRE = _table(P.FIRE_BY_BUCKET)


def _round(c: np.ndarray) -> np.ndarray:
    return np.floor(c + 0.5)


def colors(g: np.ndarray, light_level: float) -> np.ndarray:
    """RGB ``(h, w, 3)`` uint8 from an observable grid ``(h, w, C)``."""
    terrain, veg, burning, fb, wb, ab = (g[..., i] for i in range(6))
    c = ASH[ab]  # ground: bare (bucket 0) or ash
    c = np.where((veg > 0)[..., None], VEG[veg], c)
    c = np.where((terrain == WATER)[..., None], _table(P.WATER), c)
    c = np.where((terrain == ROCK)[..., None], _table(P.ROCK), c)
    # wetness tint from the observable bucket (representative wet = 85 * bucket)
    f = (P.WET_MIX * 85 * wb / 255 * (terrain == GROUND))[..., None]
    c = _round(c + f * (_table(P.WET_TINT) - c))
    c = _round(c * (P.NIGHT_MIN + (1 - P.NIGHT_MIN) * light_level))
    # burning cells stay bright: one colour per fire bucket
    return np.where((burning > 0)[..., None], FIRE[fb], c).astype(np.uint8)


def gap_px(ppc: int, force: bool = False) -> int:
    """Grid gap in pixels for ``ppc`` pixels per cell."""
    if ppc < P.GAP_MIN_PX:
        return 1 if force and ppc > 1 else 0
    return max(1, int(np.floor(P.GAP_FRAC * ppc + 0.5)))


def upscale(c: np.ndarray, ppc: int, grid_lines: bool = False) -> np.ndarray:
    """Repeat each cell to ``ppc x ppc`` pixels, inset by the grid gap (GROUND shows through)."""
    img = np.repeat(np.repeat(c, ppc, axis=0), ppc, axis=1)
    g = gap_px(ppc, grid_lines)
    if g:
        lo, hi = g // 2, ppc - (g - g // 2)  # inset g/2 per side (the odd pixel goes right/bottom)
        ly = np.arange(img.shape[0]) % ppc
        lx = np.arange(img.shape[1]) % ppc
        gap = ((ly < lo) | (ly >= hi))[:, None] | ((lx < lo) | (lx >= hi))[None, :]
        img[gap] = P.GROUND
    return img


def render(
    s: WorldState,
    window: tuple[int, int, int, int],
    cfg: Config,
    ppc: int | None = None,
    grid_lines: bool | None = None,
) -> np.ndarray:
    """uint8 image ``(h * ppc, w * ppc, 3)`` of ``window = (y0, x0, h, w)``."""
    y0, x0, h, w = window
    g = grid(s, y0, x0, h, w, cfg)
    c = colors(g, float(light(s.t, cfg.day_length)))
    ppc = cfg.pixels_per_cell if ppc is None else ppc
    return upscale(c, ppc, cfg.render_grid if grid_lines is None else grid_lines)
