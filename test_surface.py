"""Self-test for the curved-deck sweep (methods/surface.py and walkaround.sweep's `surf` argument), synthetic only.

    python test_surface.py

A textured deck that bends (sag 0 to 30 mm across 300 mm, slopes up to about 19 degrees) carries eight bolt tops, each a flat
disc parallel to the deck at a known height along the deck's normal. Twelve views from a ring of camera positions, true poses
(no COLMAP). Three readings of the same footage:
  A  flat sweep, default range (-3 to 12 mm)     -> must FAIL (otherwise the test proves nothing)
  B  flat sweep, range widened to cover the sag   -> printed, not asserted (shows what widening alone buys)
  C  surface sweep, surface fitted to synthetic sparse points with clutter -> must be within 0.8 mm on every bolt
Also: a flat surface (z0 = 0) through the new code path gives the same heights as the old code path.
"""
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "methods"))
import test_walkaround as tw  # noqa: E402
import walkaround as wa  # noqa: E402
from surface import fit_surface  # noqa: E402

RX, RY, TILT = 450.0, 2500.0, 0.004
BOLTS = [("C1", 70.0, 175.0, 3.0), ("C2", 110.0, 120.0, 5.0), ("C3", 170.0, 175.0, 4.0), ("C4", 170.0, 235.0, 3.2),
         ("C5", 230.0, 130.0, 6.0), ("C6", 270.0, 175.0, 3.0), ("C7", 270.0, 230.0, 8.0), ("C8", 120.0, 230.0, 2.0)]


def deck(xy):
    """The true deck: xy (N, 2) -> (z0 (N,), unit normal (N, 3))."""
    xy = np.atleast_2d(xy)
    dx, dy = xy[:, 0] - 170.0, xy[:, 1] - 175.0
    z0 = 0.5 * dx ** 2 / RX + 0.5 * dy ** 2 / RY + TILT * dx
    n = np.stack([-(dx / RX + TILT), -(dy / RY), np.ones(len(xy))], 1)
    return z0, n / np.linalg.norm(n, axis=1, keepdims=True)


def render(R, t, tex, bolt_tex, seed):
    C = -R.T @ t
    u, v = np.meshgrid(np.arange(tw.IMG_W), np.arange(tw.IMG_H))
    cx, cy = (tw.IMG_W - 1) / 2.0, (tw.IMG_H - 1) / 2.0
    d = (np.stack([(u - cx) / tw.FOCAL, (v - cy) / tw.FOCAL, np.ones_like(u, float)], -1).reshape(-1, 3)) @ R
    ts = (0.0 - C[2]) / d[:, 2]
    for _ in range(14):                                   # where each ray meets the deck (fixed point; slopes are gentle)
        ts = (deck((C + ts[:, None] * d)[:, :2])[0] - C[2]) / d[:, 2]
    p = C + ts[:, None] * d
    img = cv2.remap(tex, (p[:, 0] * tw.PPM).astype(np.float32).reshape(tw.IMG_H, tw.IMG_W),
                    ((tw.BOARD_H - p[:, 1]) * tw.PPM).astype(np.float32).reshape(tw.IMG_H, tw.IMG_W),
                    cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    for (bid, bx, by, bh), bt in zip(BOLTS, bolt_tex):
        z0, n = deck(np.array([[bx, by]]))
        n = n[0]
        centre = np.array([bx, by, z0[0]]) + bh * n
        th = ((centre - C) @ n) / (d @ n)
        ph = C + th[:, None] * d
        inside = (np.linalg.norm(ph - centre, axis=1) < tw.BOLT_R) & (th > 0) & (th < ts)
        ub = np.array([1 - n[0] ** 2, -n[0] * n[1], -n[0] * n[2]])
        ub /= np.linalg.norm(ub)
        vb = np.cross(n, ub)
        lu = ((ph - centre) @ ub + tw.BOLT_R) / (2 * tw.BOLT_R) * 63
        lv = ((ph - centre) @ vb + tw.BOLT_R) / (2 * tw.BOLT_R) * 63
        samp = cv2.remap(bt, lu.astype(np.float32).reshape(tw.IMG_H, tw.IMG_W), lv.astype(np.float32).reshape(tw.IMG_H, tw.IMG_W),
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        img = np.where(inside.reshape(tw.IMG_H, tw.IMG_W), samp, img)
    rng = np.random.default_rng(seed)
    return np.clip(cv2.GaussianBlur(img, (0, 0), 0.7) + rng.normal(0, 2.0, img.shape), 0, 255).astype(np.uint8)


def views_from_truth(poses, tex, bolt_tex):
    K = np.array([[tw.FOCAL, 0, (tw.IMG_W - 1) / 2.0], [0, tw.FOCAL, (tw.IMG_H - 1) / 2.0], [0, 0, 1]])
    return [wa.View(f"f{i:03d}", wa.prep_image(render(R, t, tex, bolt_tex, i), 6.0), K, np.zeros(4), R, t)
            for i, (R, t) in enumerate(poses)]


def sparse_points():
    """What COLMAP would hand over: points on the deck (noisy, some on bolt tops) and clutter around it."""
    rng = np.random.default_rng(11)
    xy = np.column_stack([rng.uniform(30, 310, 3000), rng.uniform(40, 310, 3000)])
    z = deck(xy)[0] + rng.normal(0, 0.3, 3000)
    z[rng.random(3000) < 0.04] += rng.uniform(2, 8, 1)[0]
    clutter = np.column_stack([rng.uniform(-100, 450, (500, 2)), rng.uniform(-40, 90, 500)])
    return np.vstack([np.column_stack([xy, z]), clutter])


def read_bolts(views, label, surf, heights, bolts=BOLTS):
    offs = wa.patch_offsets(3.0, 5)
    out = {}
    for bid, bx, by, bh in bolts:
        xs, ys = np.arange(bx - 14, bx + 14 + 1e-9, 1.0), np.arange(by - 14, by + 14 + 1e-9, 1.0)
        h, s, n, seen = wa.height_map(views, xs, ys, heights, offs, frac=0.7, min_views=4, surf=surf)
        e = wa.estimate_target(xs, ys, h, s, bx, by, 0.4, 7.0, 9.0)
        out[bid] = None if e["est_height_mm"] is None else e["est_height_mm"] - bh
    shown = "  ".join(f"{k}:{'none' if v is None else f'{v:+.2f}'}" for k, v in out.items())
    print(f"  {label:<26} error mm  {shown}")
    return out


def main():
    tex, _ = tw.build_scene()
    bolt_tex = [tw.noise_texture(64, 64, 100 + i) for i in range(len(BOLTS))]
    views = views_from_truth(tw.camera_ring()[::2], tex, bolt_tex)
    surf, m, info = fit_surface(sparse_points(), 2)
    print(f"fitted deck: z0 {info['z0_range_mm'][0]:.1f} to {info['z0_range_mm'][1]:.1f} mm, steepest {info['max_slope_deg']:.0f} deg, "
          f"{info['points']} points, rms {info['rms_mm']:.2f} mm")
    g = np.column_stack([np.linspace(40, 300, 40), np.linspace(50, 300, 40)])
    assert np.abs(surf.z(g) - deck(g)[0]).max() < 0.6, "fitted deck is off"
    a = read_bolts(views, "A flat, -3..12", None, np.arange(-3.0, 12.0 + 1e-9, 0.25))
    b = read_bolts(views, "B flat, -3..40", None, np.arange(-3.0, 40.0 + 1e-9, 0.25))
    c = read_bolts(views, "C surface, -3..12", surf, np.arange(-3.0, 12.0 + 1e-9, 0.25))
    worst = lambda r: max([abs(v) for v in r.values() if v is not None] + [0.0])
    missing = lambda r: [k for k, v in r.items() if v is None]
    a_bad = len(missing(a)) + sum(1 for v in a.values() if v is not None and abs(v) > 0.8)
    assert a_bad >= 3, f"the flat sweep only failed on {a_bad} bolts, so this deck is too gentle to test the surface sweep"
    assert not missing(c) and worst(c) < 0.8, f"surface sweep: missing {missing(c)}, worst error {worst(c):.2f} mm"
    print(f"ok curved deck: flat sweep failed on {a_bad} of {len(BOLTS)} bolts (default range); widened flat sweep worst {worst(b):.2f} mm"
          f"{' and missed ' + str(missing(b)) if missing(b) else ''}; surface sweep worst {worst(c):.2f} mm on all {len(BOLTS)}")
    # flat special case: z0 = 0 and a vertical normal through the new code path equals the old path
    flat_surf = lambda xy: (np.zeros(len(xy)), np.tile([0.0, 0.0, 1.0], (len(xy), 1)))
    offs = wa.patch_offsets(3.0, 5)
    xs, ys, hh = np.arange(150, 190, 4.0), np.arange(160, 200, 4.0), np.arange(-3.0, 8.0, 0.5)
    old = wa.height_map(views, xs, ys, hh, offs)
    new = wa.height_map(views, xs, ys, hh, offs, surf=flat_surf)
    assert all(np.allclose(o, n, equal_nan=True, atol=1e-6) for o, n in zip(old, new)), "flat surface differs from the old sweep"
    print("ok flat special case: surface with z0 = 0 reproduces the flat sweep")


if __name__ == "__main__":
    main()
