"""Curved-deck surface for the walk-around height sweep (tier A: a gently curved deck, one height z0(x, y)).

    python methods/surface.py --selftest

The flat method reads heights above the plane z = 0 of the board frame. For a deck that bends, this module fits a smooth
base surface z0(x, y) to COLMAP's sparse points (already in board mm), and gives its normal, so the sweep can read a bolt's
height along the normal above the deck instead of above a flat plane.

ponytail: one global polynomial (degree 2 or 3), grown outward from the flat plane's inliers. Fine for a deck that bends
gently in one or two directions. It cannot follow a steep wall, a tube or an edge (tier B), or two faces (tier C).
"""
import sys

import numpy as np
from scipy import ndimage as ndi


def _terms(deg):
    return [(i, k - i) for k in range(deg + 1) for i in range(k + 1)]


class Surface:
    """z0 = sum c_k xs^i ys^j with xs = (x - cx) / sc. Call with (N, 2) board mm -> (z0 (N,), unit normal (N, 3))."""

    def __init__(self, coef, deg, centre, sc):
        self.coef, self.deg, self.centre, self.sc = np.asarray(coef, float), int(deg), np.asarray(centre, float), float(sc)
        self.terms = _terms(self.deg)

    def _basis(self, xy):
        q = (np.atleast_2d(np.asarray(xy, float)) - self.centre) / self.sc
        z = np.zeros(len(q))
        dx, dy, v = z.copy(), z.copy(), z.copy()
        for c, (i, j) in zip(self.coef, self.terms):
            v += c * q[:, 0] ** i * q[:, 1] ** j
            if i:
                dx += c * i * q[:, 0] ** (i - 1) * q[:, 1] ** j
            if j:
                dy += c * j * q[:, 0] ** i * q[:, 1] ** (j - 1)
        return v, dx / self.sc, dy / self.sc

    def z(self, xy):
        return self._basis(xy)[0]

    def __call__(self, xy):
        v, dx, dy = self._basis(xy)
        n = np.stack([-dx, -dy, np.ones_like(v)], 1)
        return v, n / np.linalg.norm(n, axis=1, keepdims=True)

    def to_json(self):
        return {"deg": self.deg, "coef": self.coef.tolist(), "centre_mm": self.centre.tolist(), "scale_mm": self.sc}


def _design(q, terms):
    return np.stack([q[:, 0] ** i * q[:, 1] ** j for i, j in terms], 1)


def fit_surface(Pb, deg, tol_mm=2.5, iters=25, reach_mm=400.0, min_pts=60, grow_mm=20.0):
    """Pb: (N, 3) COLMAP points in board mm. Starts from the points within tol_mm of the flat plane (z = 0), fits the
    polynomial, then keeps the points within tol_mm of it and refits, so the fit grows over the curved part of the deck.
    Bumps and clutter stay outside the tolerance. Points further than reach_mm (in x, y) from the starting patch are never taken.
    Returns (Surface, inlier mask over Pb, info dict)."""
    Pb = np.asarray(Pb, float)
    m = np.abs(Pb[:, 2]) < tol_mm
    if m.sum() < min_pts:
        raise SystemExit(f"only {int(m.sum())} COLMAP points lie on the flat plane: too few to start the surface fit")
    centre = Pb[m, :2].mean(0)
    near = np.linalg.norm(Pb[:, :2] - centre, axis=1) < reach_mm
    sc = max(float(np.ptp(Pb[m, :2], axis=0).max()) / 2.0, 50.0)
    terms = _terms(deg)
    q = (Pb[:, :2] - centre) / sc
    A = _design(q, terms)
    lo = Pb[near, :2].min(0)
    cell = np.floor((Pb[:, :2] - lo) / grow_mm).astype(int).clip(0)
    for _ in range(iters):
        coef = np.linalg.lstsq(A[m], Pb[m, 2], rcond=None)[0]
        res = Pb[:, 2] - A @ coef
        sd = float(np.std(res[m]))
        occ = np.zeros(cell.max(0) + 3, int)                       # growth: only into cells next to well-filled inlier cells,
        np.add.at(occ, (cell[m, 0] + 1, cell[m, 1] + 1), 1)         # so scattered points off the deck cannot pull the fit away
        ok = ndi.binary_dilation(occ >= 3, structure=np.ones((3, 3)))
        new = near & (np.abs(res) < max(tol_mm, 2.5 * sd)) & ok[cell[:, 0] + 1, cell[:, 1] + 1]
        if new.sum() < min_pts:
            break
        if (new == m).all():
            break
        m = new
    surf = Surface(coef, deg, centre, sc)
    z0, n = surf(Pb[m, :2])
    info = {"deg": deg, "points": int(m.sum()), "candidates": int(near.sum()), "rms_mm": float(np.sqrt(np.mean((Pb[m, 2] - z0) ** 2))),
            "z0_range_mm": [float(z0.min()), float(z0.max())],
            "max_slope_deg": float(np.degrees(np.arccos(np.clip(n[:, 2].min(), -1, 1))))}
    return surf, m, info


# ------------------------------------------------------------------------------ self-test
def selftest():
    rng = np.random.default_rng(5)
    R = 450.0
    truth = lambda x, y: 0.5 * (x - 170.0) ** 2 / R + 0.5 * (y - 175.0) ** 2 / 2500.0 + 0.004 * (x - 170.0)
    xy = np.column_stack([rng.uniform(20, 320, 4000), rng.uniform(25, 325, 4000)])
    z = truth(xy[:, 0], xy[:, 1]) + rng.normal(0, 0.3, 4000)
    bump = rng.random(4000) < 0.05                       # sparse points on bolt tops
    z[bump] += rng.uniform(3, 10, bump.sum())
    clutter = np.column_stack([rng.uniform(-100, 500, (600, 2)), rng.uniform(-60, 80, 600)])
    Pb = np.vstack([np.column_stack([xy, z]), clutter])
    surf, m, info = fit_surface(Pb, 2)
    g = np.column_stack([rng.uniform(40, 300, 500), rng.uniform(45, 305, 500)])
    err = surf.z(g) - truth(g[:, 0], g[:, 1])
    assert np.abs(err).max() < 0.6, f"surface off by {np.abs(err).max():.2f} mm"
    assert info["z0_range_mm"][1] - info["z0_range_mm"][0] > 15, info          # it really grew over the curve
    assert m[:4000].mean() > 0.85 and m[4000:].mean() < 0.1, (m[:4000].mean(), m[4000:].mean())
    # a flat surface gives a vertical normal and z0 of zero, so the flat sweep is the special case
    flat, _, _ = fit_surface(np.column_stack([xy, rng.normal(0, 0.2, 4000)]), 2)
    z0, n = flat(g)
    assert np.abs(z0).max() < 0.3 and n[:, 2].min() > 0.9999, (np.abs(z0).max(), n[:, 2].min())
    print(f"ok surface fit: worst error {np.abs(err).max():.2f} mm over the deck, z0 range "
          f"{info['z0_range_mm'][0]:.1f}..{info['z0_range_mm'][1]:.1f} mm, {100 * m[:4000].mean():.0f}% of deck points kept, "
          f"{100 * m[4000:].mean():.1f}% of clutter; flat deck gives z0 within 0.3 mm and a vertical normal")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        print(__doc__)
