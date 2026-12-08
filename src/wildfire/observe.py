"""Agent window, observable and privileged views (SPEC 4, R5).

Everything an agent may receive comes from :func:`observe`. Exact timers, the seed
and the stream are available only through :func:`privileged`.
"""

from __future__ import annotations

import numpy as np

from .config import Config
from .dynamics import light
from .state import ROCK, WorldState

CHANNELS = ("terrain", "veg", "fire_bucket", "wet_bucket", "ash_bucket")
OBS_FORMAT = 2  # 1: six channels, with a burning flag (= fire_bucket > 0) as channel 2


def crop(arr: np.ndarray, y0: int, x0: int, h: int, w: int, fill=0) -> np.ndarray:
    """``arr[y0:y0+h, x0:x0+w]``, with cells outside the array set to ``fill``."""
    out = np.full((h, w), fill, arr.dtype)
    H, W = arr.shape
    ya, yb = max(y0, 0), min(y0 + h, H)
    xa, xb = max(x0, 0), min(x0 + w, W)
    if ya < yb and xa < xb:
        out[ya - y0 : yb - y0, xa - x0 : xb - x0] = arr[ya:yb, xa:xb]
    return out


def fire_bucket(fire: np.ndarray, cfg: Config) -> np.ndarray:
    """0 not burning, 1..3 by remaining burn steps relative to the maximum."""
    b = np.ceil(3 * fire.astype(np.float32) / cfg.fire_max)
    return np.where(fire > 0, np.clip(b, 1, 3), 0).astype(np.uint8)


def wet_bucket(wet: np.ndarray) -> np.ndarray:
    """0 dry, 1 for 1..85, 2 for 86..170, 3 for 171..255."""
    return ((wet.astype(np.uint16) + 84) // 85).astype(np.uint8)


def ash_bucket(ash_age: np.ndarray, cfg: Config) -> np.ndarray:
    """0 no ash, then 1..3 by thirds of REGROW_DELAY (3 = old enough to regrow, or nearly)."""
    a = ash_age.astype(np.int64)
    b = 1 + np.minimum(2, (a - 1) * 3 // max(cfg.regrow_delay, 1))
    return np.where(a > 0, b, 0).astype(np.uint8)


def grid(s: WorldState, y0: int, x0: int, h: int, w: int, cfg: Config) -> np.ndarray:
    """Observable channels ``(h, w, C)`` of a window; outside the world is rock."""
    fire = crop(s.fire, y0, x0, h, w)
    return np.stack(
        [
            crop(s.terrain, y0, x0, h, w, fill=ROCK),
            crop(s.veg, y0, x0, h, w),
            fire_bucket(fire, cfg),
            wet_bucket(crop(s.wet, y0, x0, h, w)),
            ash_bucket(crop(s.ash_age, y0, x0, h, w), cfg),
        ],
        axis=-1,
    )


def from_format1(g: np.ndarray) -> np.ndarray:
    """A six-channel grid of observation format 1 ``(..., 6)`` -> the current ``(..., 5)``.

    Raises ``ValueError`` if its burning flag is not ``fire_bucket > 0``."""
    g = np.asarray(g)
    if g.shape[-1] != 6:
        raise ValueError(f"expected 6 channels (observation format 1), got {g.shape[-1]}")
    if not np.array_equal(g[..., 2], (g[..., 3] > 0).astype(g.dtype)):
        raise ValueError("burning flag differs from fire_bucket > 0")
    return g[..., [0, 1, 3, 4, 5]]


def transition_log_prob(tp: dict, next_grid: np.ndarray, cfg: Config) -> np.ndarray:
    """Per-cell ``log p`` of an observed next grid ``(..., H, W, 5)`` (``grid`` channels)
    under ``tp = dynamics.transition_probs(...)``: the oracle's one-step likelihood."""
    match = (
        (tp["veg"] == next_grid[..., 1, None])
        & (fire_bucket(tp["fire"], cfg) == next_grid[..., 2, None])
        & (wet_bucket(tp["wet"]) == next_grid[..., 3, None])
        & (ash_bucket(tp["ash_age"], cfg) == next_grid[..., 4, None])
    )
    with np.errstate(divide="ignore"):
        return np.log((tp["prob"] * match).sum(-1))


def _outcome_obs(tp: dict, cfg: Config) -> np.ndarray:
    """Observable next ``(veg, fire, wet, ash)`` buckets of each outcome, ``(..., 8, 4)``."""
    return np.stack(
        [tp["veg"], fire_bucket(tp["fire"], cfg), wet_bucket(tp["wet"]),
         ash_bucket(tp["ash_age"], cfg)],
        -1,
    )  # fmt: skip


def class_probs(tp: dict, cfg: Config) -> np.ndarray:
    """``p[..., j]``: probability of the observed next class of outcome ``j`` under
    ``tp = dynamics.transition_probs(...)``, ``(..., H, W, 8)``: outcomes that look the same
    (equal grid channels; terrain does not change) are summed. The class-level oracle."""
    o = _outcome_obs(tp, cfg)
    same = (o[..., :, None, :] == o[..., None, :, :]).all(-1)  # (..., 8, 8)
    return (same * tp["prob"][..., None, :]).sum(-1)


def class_entropy(tp: dict, cfg: Config) -> np.ndarray:
    """Per-cell entropy (nats) of the observed next class, ``(..., H, W)``."""
    p = tp["prob"]
    with np.errstate(divide="ignore", invalid="ignore"):
        return -np.where(p > 0, p * np.log(class_probs(tp, cfg)), 0.0).sum(-1)


def agent_window(s: WorldState, cfg: Config) -> tuple[int, int, int, int]:
    """``(y0, x0, h, w)`` of the agent's V x V window."""
    r = cfg.window // 2
    return int(s.ay) - r, int(s.ax) - r, cfg.window, cfg.window


def observe(s: WorldState, cfg: Config, rgb: bool = True) -> dict:
    """Observation of one (unbatched) world."""
    win = agent_window(s, cfg)
    obs = {
        "grid": grid(s, *win, cfg),
        "light": float(light(s.t, cfg.day_length)),
        "agent": {"facing": int(s.facing)},
    }
    if rgb:
        from .render.topdown import render

        obs["rgb"] = render(s, win, cfg)
    return obs


def privileged(s: WorldState) -> dict:
    """Full state for ground truth and evaluation only (copies)."""
    return {k: np.array(v) for k, v in s.as_dict().items()}
