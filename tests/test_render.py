import os

import numpy as np

from wildfire import actions as A
from wildfire.render import palette as P
from wildfire.render.topdown import draw_agent, gap_px, render
from wildfire.state import WATER

from .conftest import flat_state


def test_shape_and_reproducible(small):
    s = flat_state(small)
    s.fire[30:34, 30:34] = 5
    a = render(s, (20, 20, 33, 33), small)
    assert a.shape == (33 * small.pixels_per_cell, 33 * small.pixels_per_cell, 3)
    assert a.dtype == np.uint8
    assert np.array_equal(a, render(s, (20, 20, 33, 33), small))


def test_night_dims_but_fire_stays_bright(small):
    cfg = small.replace(day_length=240)
    day = flat_state(cfg, t=120)
    night = flat_state(cfg, t=0)
    for s in (day, night):
        s.fire[10, 10] = 9
    d = render(day, (0, 0, 20, 20), cfg, ppc=1).astype(int)
    n = render(night, (0, 0, 20, 20), cfg, ppc=1).astype(int)
    assert n[0, 0].sum() < 0.55 * d[0, 0].sum()
    assert n[10, 10].sum() > 0.6 * d[10, 10].sum()  # flicker is within 0.8..1.2
    assert n[10, 10, 0] > 150


def test_outside_world_is_rock_and_grid(small):
    cfg = small.replace(day_length=240)
    s = flat_state(cfg, veg=0, t=120)  # noon: no night dimming
    img = render(s, (-5, -5, 10, 10), cfg, ppc=4, grid_lines=True)
    assert tuple(img[1, 1]) == P.ROCK and tuple(img[21, 21]) == P.BARE
    assert tuple(img[3, 1]) == P.GROUND and tuple(img[1, 3]) == P.GROUND  # forced 1 px gap
    assert not (render(s, (0, 0, 4, 4), cfg, ppc=4) == P.GROUND).all(-1).any()  # no gap < 6 px
    for ppc, gap in ((5, 0), (6, 1), (12, 1), (17, 2), (40, 4)):
        assert gap_px(ppc) == gap
    big = render(s, (0, 0, 2, 2), cfg, ppc=17)  # gap 2: one pixel on each side
    gap_rows = (big == P.GROUND).all(-1).all(1)
    assert gap_rows.tolist() == [True] + [False] * 15 + [True, True] + [False] * 15 + [True]


def _ink(img):
    return (img == P.INK).all(-1)


def test_agent_marker_default_off(small):
    s = flat_state(small, agent=(30, 30), facing=1)
    s.fire[29:31, 29:31] = 5
    a = render(s, (20, 20, 20, 20), small)
    assert np.array_equal(a, render(s, (20, 20, 20, 20), small, agent=False))
    b = render(s, (20, 20, 20, 20), small, agent=True)
    ppc = small.pixels_per_cell
    diff = (a != b).any(-1)
    ys, xs = np.nonzero(diff)
    assert diff.any() and ys.min() >= 9 * ppc and ys.max() < 12 * ppc
    assert xs.min() >= 9 * ppc and xs.max() < 12 * ppc


def test_agent_marker_facings():
    for ppc in (4, 12):
        base = np.full((5 * ppc, 5 * ppc, 3), 77, np.uint8)
        imgs = [draw_agent(base, 12, 22, f, (10, 20, 5, 5), ppc) for f in range(4)]
        for i in range(4):
            for j in range(i):
                assert not np.array_equal(imgs[i], imgs[j])
        c = 2.5 * ppc  # centre of cell (2, 2) of the window, in pixels
        for f, img in enumerate(imgs):
            assert (img != base).any(-1)[: 4 * ppc, : 4 * ppc].sum() == (img != base).any(-1).sum()
            assert _ink(img)[int(c), int(c)]  # filled at the centre
            ys, xs = np.nonzero(_ink(img))
            v = (ys + 0.5 - c) * A.DY[f] + (xs + 0.5 - c) * A.DX[f]
            assert v.max() > 0.5 * ppc  # the line leaves the cell towards the facing
            assert v.max() > 2 * -v.min()  # and only on that side
            ring = (img == P.GROUND).all(-1)
            ys, xs = np.nonzero(ring)
            assert ring.any() and ((ys + 0.5 - c) * A.DY[f] + (xs + 0.5 - c) * A.DX[f]).min() < 0


def test_agent_marker_clipping():
    ppc = 4
    base = np.full((8 * ppc, 8 * ppc, 3), 77, np.uint8)
    win = (0, 0, 8, 8)
    for ay, ax in ((-3, 4), (4, 11), (20, 20), (-2, -2)):  # outside: nothing drawn
        for f in range(4):
            assert np.array_equal(draw_agent(base, ay, ax, f, win, ppc), base)
    # agent just outside, tip reaches in: only the tip's pixels appear, at the border
    img = draw_agent(base, -1, 3, 2, win, ppc)
    ys, xs = np.nonzero((img != base).any(-1))
    assert len(ys) and ys.max() == 0
    # agent on the corner cell: the visible part matches a render of a larger window
    big = np.full((10 * ppc, 10 * ppc, 3), 77, np.uint8)
    for f in range(4):
        full = draw_agent(big, 0, 0, f, (-1, -1, 10, 10), ppc)[ppc:, ppc:][: 8 * ppc, : 8 * ppc]
        assert np.array_equal(draw_agent(base, 0, 0, f, win, ppc), full)
    # no wraparound: marker at the bottom-right corner leaves the top-left untouched
    img = draw_agent(base, 7, 7, 1, win, ppc)
    assert np.array_equal(img[: 6 * ppc, : 6 * ppc], base[: 6 * ppc, : 6 * ppc])


def test_palette_matches_style_table():
    # style sheet structure with brightened mix fractions (README, Visual style)
    hexes = {
        "BARE": "#293430", "ROCK": "#6B736F", "WATER": "#2A6688",
        "EMBER": "#965B2D", "ASH_FRESH": "#434D49",
    }  # fmt: skip
    for name, h in hexes.items():
        assert getattr(P, name) == P.hex_rgb(h), name
    assert P.ASH[1:] == (P.hex_rgb("#434D49"), P.hex_rgb("#36413D"), P.hex_rgb("#293430"))
    veg = ["#254E47", "#2E635A", "#377A6F", "#419184"]
    assert list(P.VEG[1:]) == [P.hex_rgb(h) for h in veg]
    assert P.FIRE_BY_BUCKET[2:] == (P.hex_rgb("#E8833A"), P.hex_rgb("#E8995D"))


def test_flame_ember_and_uniform_cells(small):
    cfg = small.replace(day_length=240)
    s = flat_state(cfg, veg=4, t=0)  # midnight
    s.fire[:, :32] = cfg.fire_max  # bucket 3: flame
    s.fire[:, 32:] = 1  # bucket 1: ember
    img = render(s, (0, 0, 64, 64), cfg, ppc=1).reshape(-1, 3).astype(int)
    flame, ember = img.reshape(64, 64, 3)[:, :32], img.reshape(64, 64, 3)[:, 32:]
    assert (flame == P.FLAME_HOT).all()
    assert (ember == P.EMBER).all()  # burning cells are not dimmed at night
    s.fire[:] = 0
    day = flat_state(cfg, veg=2, t=120)
    cells = render(day, (0, 0, 64, 64), cfg, ppc=1).reshape(-1, 3)
    assert (cells == P.VEG[2]).all(-1).all()  # no per-cell texture
    water = flat_state(cfg, veg=0, t=120)
    water.terrain[:] = WATER
    other_seed = flat_state(cfg, veg=2, t=120, seed=99)
    assert (render(water, (0, 0, 64, 64), cfg, ppc=1) == P.WATER).all()
    assert np.array_equal(render(other_seed, (0, 0, 64, 64), cfg, ppc=1), cells.reshape(64, 64, 3))


def test_fire_colour_depends_only_on_bucket(small):
    s = flat_state(small, veg=4)
    s.fire[:, :20] = small.fire_max  # bucket 3
    s.fire[:, 20:40] = 2 * small.fire_max // 3  # bucket 2
    s.fire[:, 40:] = 1  # bucket 1
    a = render(s, (0, 0, 64, 64), small, ppc=1)
    s.t = s.t + 7  # no flicker: the same fire looks the same at another step
    assert np.array_equal(a, render(s, (0, 0, 64, 64), small, ppc=1))
    for sl, bucket in ((slice(0, 20), 3), (slice(20, 40), 2), (slice(40, 64), 1)):
        assert (a[:, sl] == P.FIRE_BY_BUCKET[bucket]).all()


def test_game_smoke(small, tmp_path, monkeypatch):
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import pygame

    from wildfire.app import play

    monkeypatch.setattr(play, "SAVE_PATH", tmp_path / "save.npz")
    g = play.Game(small, seed=1)
    key = lambda k, mod=0: pygame.event.Event(pygame.KEYDOWN, key=k, mod=mod)  # noqa: E731
    x0 = int(g.state.ax)
    g.handle(key(pygame.K_d))
    g.handle(pygame.event.Event(pygame.KEYUP, key=pygame.K_d))
    g.sim_step()
    assert int(g.state.ax) in (x0, x0 + 1) and int(g.state.facing) == 1
    g.handle(key(pygame.K_F5))
    saved = g.state.copy()
    for k in (pygame.K_TAB, pygame.K_g, pygame.K_i, pygame.K_m, pygame.K_EQUALS, pygame.K_p):
        g.handle(key(k))
    g.handle(key(pygame.K_n))  # single step while paused
    assert int(g.state.t) == int(saved.t) + 1
    g.handle(key(pygame.K_SPACE))
    assert g.next_action() == A.SPRAY and g.next_action() == A.NOOP
    g.handle(key(pygame.K_F9))
    assert int(g.state.t) == int(saved.t)
    g.handle(key(pygame.K_r, pygame.KMOD_SHIFT))
    assert g.seed == 1
    monkeypatch.chdir(tmp_path)
    g.handle(key(pygame.K_F2))  # start recording mid-game
    for _ in range(3):
        g.sim_step()
    g.handle(key(pygame.K_F2))
    from wildfire.record import replay

    (ep,) = (tmp_path / "recordings").iterdir()
    assert replay(ep)["steps"] == 3
    g.handle(key(pygame.K_k))  # fork preview
    assert g.god and g.heat.shape == g.state.shape and 0 <= g.heat.min() <= g.heat.max() <= 1
    g.draw()
    g.god = False
    g.overlay = True
    g.draw()
    pygame.quit()
