"""Discrete agent actions (SPEC 3.5), applied as step 1 of the update."""

from __future__ import annotations

import numpy as np

from .config import Config
from .state import GROUND, WorldState

NOOP, MOVE_N, MOVE_E, MOVE_S, MOVE_W, IGNITE, SPRAY = range(7)
N_ACTIONS = 7
NAMES = ("noop", "north", "east", "south", "west", "ignite", "water")

# Facing 0 N, 1 E, 2 S, 3 W.
DY = np.array([-1, 0, 1, 0])
DX = np.array([0, 1, 0, -1])


# Spray footprints as (ahead, right) cell offsets from the agent; ahead 0 is the agent's row.
def _block(r: int, d: int) -> tuple:  # (2r+1)^2 square centred d cells ahead
    return tuple((d + a, b) for a in range(-r, r + 1) for b in range(-r, r + 1))


def _disk(r: int, d: int) -> tuple:  # integer disk a^2 + b^2 <= r^2 + r, centred d ahead
    return tuple(
        (d + a, b) for a in range(-r, r + 1) for b in range(-r, r + 1) if a * a + b * b <= r * r + r
    )


def _line(k: int, half: int) -> tuple:  # 1..k ahead, 2 * half + 1 wide
    return tuple((a, b) for a in range(1, k + 1) for b in range(-half, half + 1))


def _cone(k: int, every: int) -> tuple:  # 1..k ahead, half-width grows by 1 every `every` rows
    return tuple(
        (a, b) for a in range(1, k + 1) for b in range(-((a - 1) // every), (a - 1) // every + 1)
    )


SPRAY_SHAPES = {
    "disk": _disk(2, 2),  # 21 cells, reach 4 (default)
    "block3": _block(1, 1),  # 9 cells: 3 x 3 around the cell in front
    "block5": _block(2, 1),  # 25 cells: 5 x 5 around the cell in front
    "reach3": _block(1, 3),  # 9 cells: 3 x 3 centred 3 ahead
    "line": _line(7, 0),  # 7 cells: a hose line
    "jet": _line(6, 1),  # 18 cells: 6 ahead, 3 wide
    "cone": _cone(5, 1),  # 25 cells: 90 degree cone, 5 ahead
    "narrow_cone": _cone(7, 2),  # 25 cells: narrow cone, 7 ahead
}


def spray_offsets(shape: str, facing: int) -> list[tuple[int, int]]:
    """``(dy, dx)`` of the cells sprayed by ``shape``, relative to the agent facing ``facing``."""
    fy, fx = int(DY[facing]), int(DX[facing])
    return [(a * fy + b * fx, a * fx - b * fy) for a, b in SPRAY_SHAPES[shape]]


def apply_action(s: WorldState, action: np.ndarray, cfg: Config) -> WorldState:
    """Apply one action per world. ``s`` must be batched; returns a new state.

    ``fire`` and ``wet`` are copied; other layers are shared with ``s`` (never mutated).
    """
    n, h, w = s.veg.shape
    a = np.broadcast_to(np.asarray(action, np.int64), (n,))
    idx = np.arange(n)

    move = (a >= MOVE_N) & (a <= MOVE_W)
    facing = np.where(move, a - MOVE_N, s.facing)
    ty, tx = s.ay + DY[facing], s.ax + DX[facing]
    inside = (ty >= 0) & (ty < h) & (tx >= 0) & (tx < w)
    cy, cx = np.clip(ty, 0, h - 1), np.clip(tx, 0, w - 1)

    can_move = move & inside & (s.terrain[idx, cy, cx] == GROUND)
    ax = np.where(can_move, tx, s.ax)
    ay = np.where(can_move, ty, s.ay)

    fire = s.fire.copy()
    wet = s.wet.copy()

    veg_t = s.veg[idx, cy, cx]
    ign = (a == IGNITE) & inside & (veg_t > 0) & (fire[idx, cy, cx] == 0)
    ign &= wet[idx, cy, cx] < cfg.wet_block
    fire[idx[ign], cy[ign], cx[ign]] = cfg.burn_base + cfg.burn_per_veg * veg_t[ign]

    # spray: the footprint cfg.spray_shape in front of the agent (passes over water and rock)
    spray = a == SPRAY
    for ahead, right in SPRAY_SHAPES[cfg.spray_shape]:
        by = ay + ahead * DY[facing] + right * DX[facing]
        bx = ax + ahead * DX[facing] - right * DY[facing]
        m = spray & (by >= 0) & (by < h) & (bx >= 0) & (bx < w)
        fire[idx[m], by[m], bx[m]] = 0
        wet[idx[m], by[m], bx[m]] = 255

    return WorldState(
        terrain=s.terrain,
        veg=s.veg,
        fire=fire,
        ash_age=s.ash_age,
        wet=wet,
        t=s.t,
        seed=s.seed,
        stream=s.stream,
        ax=ax,
        ay=ay,
        facing=facing,
    )
