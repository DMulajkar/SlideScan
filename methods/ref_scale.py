"""Scale from a reference object lying on the surface: a bank card, a coin, or screw heads of a known size (2026-11-30).

COLMAP's poses are in an arbitrary unit. A reference object of known size, seen in several frames, fixes the unit in mm.
Per detection, with no matching between frames: the surface around the object is a plane fitted to COLMAP's own sparse
points near it (in SfM units); the object's outline (card corners, or the rim ellipse of a coin or screw head) is
back-projected through the camera onto that plane; its size in units against its known size in mm is one scale reading.
Readings from all frames are pooled and the most common value (within +-3%) is taken, so other round things in the
footage are outvoted. Coins and cards have thickness, so the plane is lifted by it and the scale re-read once.

  python methods/ref_scale.py runs/<run> --ref card
  python methods/ref_scale.py runs/<run> --ref coin                 (US quarter, 24.26 mm)
  python methods/ref_scale.py runs/<run> --ref screw --mm 13.9      (rim diameter of the screw heads, measured or from a table)
  python methods/ref_scale.py --selftest                            (synthetic only)

Reads runs/<run>/methods/walkaround/sfm.json, colmap/sparse and the frames; writes ref_scale.json beside them. The file
has the same scale / A / B fields as length_scale.json, so  walkaround.py --scale-from .../ref_scale.json  uses it as is.
Prints a plain message and exits with an error if the object was not found often enough or the readings disagree.
Nothing existing is changed. Detection is tuned on synthetic images only, so expect to adjust it on real footage.
"""
import argparse
import json
import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from card_scale import CARD_MM, _look_at, _rounded_rect, detect_card  # noqa: E402
from length_scale import load_sfm  # noqa: E402
from walkaround import cv_camera, read_points3d  # noqa: E402

QUARTER_MM = 24.26                     # US Mint specification
THICK_MM = {"card": 0.76, "coin": 1.75, "screw": 0.0}   # card: ISO 7810 (own knowledge); quarter: US Mint; screw rim sits on the surface
NAME = {"card": "card", "coin": "coin", "screw": "screw heads"}


# ------------------------------------------------------------------ finding circles
def ellipse_points(el, n=72):
    """cv2.fitEllipse result -> (n, 2) points on the ellipse."""
    (cx, cy), (w, h), ang = el
    a, t = math.radians(ang), np.linspace(0, 2 * np.pi, n, endpoint=False)
    x, y = w / 2 * np.cos(t), h / 2 * np.sin(t)
    return np.c_[cx + x * math.cos(a) - y * math.sin(a), cy + x * math.sin(a) + y * math.cos(a)]


def _ellipse_residual(P, el):
    """Normalised radius of points around an ellipse (1.0 = on it) and their angles."""
    (cx, cy), (w, h), ang = el
    a = math.radians(ang)
    d = P - [cx, cy]
    x, y = d[:, 0] * math.cos(a) + d[:, 1] * math.sin(a), -d[:, 0] * math.sin(a) + d[:, 1] * math.cos(a)
    return np.hypot(x / (w / 2), y / (h / 2)), np.arctan2(y / (h / 2), x / (w / 2))


def _refine_ellipse(gray, el, hw):
    """Move an ellipse onto the strongest edge along 90 radial lines (searching +-hw px), refit with outliers trimmed.
    None if fewer than 60% of the lines have a clear edge or the points do not lie on one ellipse."""
    g = cv2.GaussianBlur(gray, (0, 0), 1.0).astype(np.float32)
    c = np.array(el[0], float)
    offs = np.arange(-hw, hw + 1, 0.5)
    pts = []
    for b in ellipse_points(el, 90):
        d = (b - c) / np.linalg.norm(b - c)
        P = b[None] + offs[:, None] * d[None]
        prof = cv2.remap(g, P[:, 0].astype(np.float32).reshape(1, -1), P[:, 1].astype(np.float32).reshape(1, -1),
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel()
        grad = np.abs(np.gradient(prof))
        j = int(np.clip(grad.argmax(), 1, len(grad) - 2))
        if grad[j] < max(3.0, 1.5 * np.median(grad)):
            continue                                            # no clear edge on this line
        den = grad[j - 1] - 2 * grad[j] + grad[j + 1]
        sub = 0.5 * (grad[j - 1] - grad[j + 1]) / den if abs(den) > 1e-9 else 0.0
        pts.append(P[j] + sub * 0.5 * d)
    if len(pts) < 0.6 * 90:
        return None
    pts = np.array(pts, np.float32)
    out = cv2.fitEllipse(pts)
    for _ in range(2):
        r, _ = _ellipse_residual(pts.astype(float), out)
        bad = np.abs(r - 1) * (max(out[1]) / 2)
        keep = bad <= max(1.0, 2.5 * np.median(bad))
        if keep.all() or keep.sum() < 0.6 * 90:
            break
        pts = pts[keep]
        out = cv2.fitEllipse(pts)
    r, _ = _ellipse_residual(pts.astype(float), out)
    if len(pts) < 0.6 * 90 or np.median(np.abs(r - 1)) > 0.02 or min(out[1]) / max(out[1]) < 0.45:
        return None
    return out


def detect_circles(img, work_width=1600, max_n=30, lo=0.004, hi=0.12):
    """BGR or grey image -> list of cv2 ellipse tuples (full-size pixels) of round outlines, biggest first.
    Candidates come from OpenCV's Hough circle search (it votes with edge directions, so broken or weak edges still count);
    each is then fitted as a proper ellipse on the strongest edge, which also handles a tilted view."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    sc = min(1.0, work_width / gray.shape[1])
    small = cv2.resize(gray, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA) if sc < 1 else gray
    W = small.shape[1]
    cand = cv2.HoughCircles(cv2.GaussianBlur(small, (5, 5), 1.2), cv2.HOUGH_GRADIENT_ALT, 1.5, 10, param1=100, param2=0.7,
                            minRadius=max(3, int(lo * W / 2)), maxRadius=int(hi * W / 2))
    found = []
    for x, y, r in ([] if cand is None else cand[0][:max_n]):
        r0 = r / sc
        try:
            el = _refine_ellipse(gray, ((x / sc, y / sc), (2 * r0, 2 * r0), 0.0), max(4, int(0.3 * r0)))
            el = el and _refine_ellipse(gray, el, max(3, int(0.06 * r0)))
        except cv2.error:
            continue
        if el and 0.6 < max(el[1]) / (2 * r0) < 1.6:
            found.append(el)
    found.sort(key=lambda e: -max(e[1]))
    keep = []
    for el in found:                                            # a smaller loop inside a bigger one is its inner rim; same place twice is a duplicate
        if all(math.hypot(el[0][0] - k[0][0], el[0][1] - k[0][1]) > 0.3 * max(k[1]) / 2 for k in keep):
            keep.append(el)
    return keep


# ------------------------------------------------------------------ one reading from one detection
def _plane(pts, R, t, K, centre, rad_px, size_px, seed=0):
    """Plane (point, normal toward the camera) through COLMAP points that project near `centre` in this frame; None if too few."""
    Xc = pts @ R.T + t
    z = Xc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = K[0, 0] * Xc[:, 0] / z + K[0, 2]
        v = K[1, 1] * Xc[:, 1] / z + K[1, 2]
    sel = (z > 1e-9) & (np.hypot(u - centre[0], v - centre[1]) < rad_px)
    P = pts[sel]
    if len(P) < 30:
        return None
    tol = 0.05 * float(np.median(z[sel])) * size_px / K[0, 0]    # 5% of the object's size in units (rough: depth x px / focal)
    rng, best = np.random.default_rng(seed), None
    for _ in range(200):
        q = P[rng.choice(len(P), 3, replace=False)]
        nrm = np.cross(q[1] - q[0], q[2] - q[0])
        L = np.linalg.norm(nrm)
        if L < 1e-12:
            continue
        inl = np.abs((P - q[0]) @ (nrm / L)) < tol
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < 20 or best.sum() < 0.4 * len(P):
        return None
    Q = P[best]
    c = Q.mean(0)
    n = np.linalg.svd(Q - c)[2][-1]
    if (-R.T @ t - c) @ n < 0:
        n = -n
    return c, n


def _backproject(px, R, t, K, dist, c, n, lift):
    """Pixel points -> 3D points (camera frame, SfM units) on the plane through c + lift*n with normal n; None if any ray misses."""
    xn = cv2.undistortPoints(np.asarray(px, np.float64).reshape(-1, 1, 2), K, dist).reshape(-1, 2)
    d = np.c_[xn, np.ones(len(xn))]
    nc = R @ n
    h = nc @ (R @ (c + lift * n) + t)
    den = d @ nc
    with np.errstate(divide="ignore", invalid="ignore"):
        s = h / den
    return d * s[:, None] if np.all(np.isfinite(s)) and (s > 0).all() else None


def _circle3d(X, nc):
    """Circle fitted to coplanar points: diameter, centre, relative rms residual."""
    u = np.cross(nc, [1.0, 0, 0])
    if np.linalg.norm(u) < 0.3:
        u = np.cross(nc, [0, 1.0, 0])
    u /= np.linalg.norm(u)
    v = np.cross(nc, u)
    m = X.mean(0)
    x, y = (X - m) @ u, (X - m) @ v
    (a, b, c), *_ = np.linalg.lstsq(np.c_[2 * x, 2 * y, np.ones(len(x))], x * x + y * y, rcond=None)
    r = math.sqrt(max(c + a * a + b * b, 1e-18))
    return 2 * r, m + a * u + b * v, float(np.sqrt(np.mean((np.hypot(x - a, y - b) - r) ** 2)) / r)


def measure(kind, px, pose, cam, pts, size_mm, lift_units):
    """One detection (pixel outline: 4 ordered corners for a card, ellipse points otherwise) -> {scale, centre_w, normal_w} or None."""
    (R, t), (K, dist) = pose, cam
    px = np.asarray(px, float)
    pl = _plane(pts, R, t, K, px.mean(0), 3 * float(np.ptp(px, 0).max()), float(np.ptp(px, 0).max()))
    if pl is None:
        return None
    c, n = pl
    X = _backproject(px, R, t, K, dist, c, n, lift_units)
    if X is None:
        return None
    if kind == "card":
        L, S = max(size_mm), min(size_mm)
        sd = np.array([np.linalg.norm(X[i] - X[(i + 1) % 4]) for i in range(4)])
        scale, cen = (2 * L + 2 * S) / sd.sum(), X.mean(0)
        return {"scale": float(scale), "centre_w": R.T @ (cen - t), "normal_w": n, "corners_w": (X - t) @ R}
    else:
        d, cen, res = _circle3d(X, R @ n)
        if res > 0.02:
            return None                                       # the outline is not a circle on that plane
        scale = size_mm / d
    return {"scale": float(scale), "centre_w": R.T @ (cen - t), "normal_w": n}


# ------------------------------------------------------------------ all detections -> one scale (pure; tested by --selftest)
def _mode_window(v, rel):
    """Boolean mask of the values in the densest window [x, x*(1+rel)]."""
    s = np.sort(v)
    cnt = np.searchsorted(s, s * (1 + rel), side="right") - np.arange(len(s))
    x = s[int(cnt.argmax())]
    return (v >= x) & (v <= x * (1 + rel))


def estimate(dets, poses, cams, pts, kind, size_mm, thickness_mm=None, rel=0.06, min_det=None, min_frames=4, max_spread_pct=3.0, reach_mm=150.0):
    """dets {frame: [outline pixels]}; poses {frame: (R, t)} cam_from_world in SfM units; cams {frame: (K, dist)}; pts (N,3) COLMAP points.
    Returns the scale and checks, or raises ValueError with a plain reason."""
    thick = THICK_MM[kind] if thickness_mm is None else thickness_mm
    min_det = min_det or (5 if kind == "card" else 8)     # a card is one reading per frame, coins and screw heads can be several
    what = NAME[kind]
    s0 = None
    for _ in range(2):                                         # second pass lifts the plane by the object's thickness
        rd = [(n, measure(kind, px, poses[n], cams[n], pts, size_mm, thick / s0 if s0 else 0.0))
              for n, lst in dets.items() if n in poses for px in lst]
        rd = [(n, r) for n, r in rd if r]
        if not rd:
            raise ValueError(f"no usable reading of the {what}: the surface around it had too few COLMAP points, or it was not found")
        v = np.array([r["scale"] for _, r in rd])
        keep = _mode_window(v, rel)
        s0 = float(np.median(v[keep]))
    sel = [rd[i] for i in np.flatnonzero(keep)]
    frames = sorted({n for n, _ in sel})
    spread = 100 * float(v[keep].std() / v[keep].mean())
    if len(sel) < min_det or len(frames) < min_frames:
        raise ValueError(f"the {what} agreed in only {len(sel)} readings from {len(frames)} frames (need {min_det} from {min_frames}). "
                         "Keep it flat, sharp and in view while you move around it, and make sure it is the size you chose.")
    if spread > max_spread_pct:
        raise ValueError(f"the readings of the {what} disagree by {spread:.1f}% (limit {max_spread_pct:g}%): it may be bent, blurred or glared, or not the size chosen")
    rest = v[~keep]
    second = None
    if len(rest) >= 3:
        k2 = _mode_window(rest, rel)
        second = {"n": int(k2.sum()), "scale_ratio": float(np.median(rest[k2]) / s0)}
    cen = np.median([r["centre_w"] for _, r in sel], axis=0)
    nrm = np.mean([r["normal_w"] for _, r in sel], axis=0)
    nrm /= np.linalg.norm(nrm)
    u = np.cross(nrm, [1.0, 0, 0])
    if np.linalg.norm(u) < 0.3:
        u = np.cross(nrm, [0, 1.0, 0])
    u /= np.linalg.norm(u)
    outline = None
    if kind == "card":      # where the card lies, so the height pass can keep it out of the bump list: min-area box round every corner seen
        v = np.cross(nrm, u)
        C = np.vstack([r["corners_w"] for _, r in sel]) - cen
        (bx, by), (bw, bh), ang = cv2.minAreaRect((C @ np.c_[u, v]).astype(np.float32))
        box = cv2.boxPoints(((bx, by), (bw, bh), ang))
        outline = [(cen + p[0] * u + p[1] * v).tolist() for p in box]
    warn = None
    if second and second["n"] >= 0.6 * len(sel):
        warn = (f"a second group of {second['n']} round or card-shaped things reads {100 * (second['scale_ratio'] - 1):+.0f}% from the chosen one: "
                "check that the size you entered is the one on the surface")
    return {"scale_mm_per_unit": s0, "A": {"X_units": cen.tolist()}, "B": {"X_units": (cen + reach_mm / s0 * u).tolist()},
            "ref": kind, "size_mm": list(size_mm) if kind == "card" else size_mm, "thickness_mm": thick,
            "n_readings": len(sel), "n_frames": len(frames), "readings_total": len(rd), "spread_pct": spread,
            "second_group": second, "warning": warn, "frames_used": frames, "outline_units": outline}


# ------------------------------------------------------------------ run folder driver
def run(run_dir, kind, size_mm, n_frames=40, thickness_mm=None):
    w = os.path.join(run_dir, "methods", "walkaround")
    sfm = json.load(open(os.path.join(w, "sfm.json")))
    img_dir = sfm["image_dir"] if os.path.isdir(sfm["image_dir"]) else os.path.join(run_dir, "frames")
    poses, cams = load_sfm(run_dir)
    pts = read_points3d(os.path.join(w, "colmap", "sparse"))
    names = sorted(poses)
    dets = {}
    for n in np.unique(np.linspace(0, len(names) - 1, min(n_frames, len(names))).round().astype(int)):
        img = cv2.imread(os.path.join(img_dir, names[n]))
        if img is None:
            continue
        if kind == "card":
            c = detect_card(img)
            found = [] if c is None else [c]
        else:
            found = [ellipse_points(el) for el in detect_circles(img)]
        if found:
            dets[names[n]] = found
    res = estimate(dets, poses, cams, pts, kind, size_mm, thickness_mm)
    res["frames_tried"] = int(min(n_frames, len(names)))
    sp = os.path.join(w, "scale.json")
    if os.path.exists(sp):
        marker = json.load(open(sp))["scale_mm_per_unit"]
        res["marker_scale_mm_per_unit"] = marker
        res["error_vs_marker_pct"] = 100 * (res["scale_mm_per_unit"] / marker - 1)
    json.dump(res, open(os.path.join(w, "ref_scale.json"), "w"), indent=1)
    return res


# ------------------------------------------------------------------ self-test (rendered scenes with a noisy sparse point cloud)
def _scene(kind, rng, k_true=47.0, n_views=10, decoys=False):
    ppm, size, W, H, f = 8, 260, 1920, 1080, 1500.0
    S = size * ppm
    noise = cv2.resize(rng.normal(0, 1, (S // 10, S // 10)).astype(np.float32), (S, S), interpolation=cv2.INTER_CUBIC)
    board = np.clip(np.dstack([95 + 16 * noise, 135 + 16 * noise, 175 + 16 * noise]), 0, 255).astype(np.uint8)
    layers = []                                                  # (colour image, mask, height of the top face in mm)

    def layer(draw, z):
        col, m = np.zeros_like(board), np.zeros((S, S), np.uint8)
        draw(col, m)
        layers.append((col, m, z))

    def disc(cx, cy, d, colour, inner=None):
        """A disc of diameter d mm with exact (area-weighted) edges; OpenCV's own circle draws about 0.6 px too wide."""
        def draw(col, m):
            r = d / 2 * ppm
            x0, x1, y0, y1 = (int(cx * ppm - r) - 3, int(cx * ppm + r) + 4, int(cy * ppm - r) - 3, int(cy * ppm + r) + 4)
            yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            dist = np.hypot(xx - cx * ppm, yy - cy * ppm)
            a = np.clip(r - dist + 0.5, 0, 1)[..., None]
            c = a * np.array(colour, np.float32)
            if inner:
                ai = np.clip(inner[0] / 2 * ppm - dist + 0.5, 0, 1)[..., None]
                c = c * (1 - ai) + ai * np.array(inner[1], np.float32)
            col[y0:y1, x0:x1], m[y0:y1, x0:x1] = c.astype(np.uint8), (a[..., 0] * 255).astype(np.uint8)
        return draw
    if kind == "card":
        layer(lambda col, m: (cv2.fillPoly(col, [(_rounded_rect(130, 130, *CARD_MM, 3.18) * ppm).astype(np.int32)], (160, 70, 40)),
                              cv2.fillPoly(m, [(_rounded_rect(130, 130, *CARD_MM, 3.18) * ppm).astype(np.int32)], 255)), THICK_MM["card"])
    elif kind == "coin":
        layer(disc(140, 120, QUARTER_MM, (200, 200, 205), inner=(QUARTER_MM - 5, (175, 175, 180))), THICK_MM["coin"])
        if decoys:
            layer(disc(100, 110, 15.0, (60, 160, 60)), 0.0)
            layer(disc(178, 128, 19.05, (30, 100, 200)), 0.0)
            layer(disc(125, 160, 30.0, (60, 60, 200)), 0.0)
    else:
        for x, y in ((100, 100), (150, 95), (180, 130), (115, 150), (160, 160), (95, 125)):
            layer(disc(x, y, 13.9, (90, 90, 95), inner=(6.0, (30, 30, 35))), 0.0)
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
    frames, poses = {}, {}
    for i in range(n_views):
        ang = 2 * np.pi * i / n_views
        pos = np.array([130 + 110 * np.cos(ang), 130 + 80 * np.sin(ang), 240 + 20 * np.sin(2 * ang)])
        R, t = _look_at(pos, np.array([130 + 8 * np.cos(3 * ang), 130 + 5 * np.sin(3 * ang), 0.0]), [0, 90, 0, 180, 0, 0, -90, 0][i % 8])

        def homog(z):
            return K @ np.c_[R[:, 0], R[:, 1], R[:, 2] * z + t] @ np.diag([1 / ppm, 1 / ppm, 1])
        img = cv2.warpPerspective(board, homog(0), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        for col, m, z in layers:
            a = cv2.warpPerspective(m, homog(z), (W, H), flags=cv2.INTER_LINEAR)[..., None] / 255.0
            img = (1 - a) * img + cv2.warpPerspective(col, homog(z), (W, H), flags=cv2.INTER_LINEAR)   # col is black outside the object, so already premultiplied
        img = cv2.GaussianBlur(img, (0, 0), 0.8)
        img = np.clip(img + rng.normal(0, 2.0, img.shape), 0, 255).astype(np.uint8)
        frames[f"v{i}"], poses[f"v{i}"] = img, (R, t / k_true)
    cam = (np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]]), np.zeros(4))
    xy = rng.uniform(0, size, (1500, 2))
    z = rng.normal(0, 0.3, 1500)
    out = rng.random(1500) < 0.15
    z[out] = rng.uniform(2, 12, out.sum())                       # clutter off the plane
    pts = np.c_[xy, z] / k_true                                  # SfM units: 1 unit = k_true mm
    return frames, poses, {n: cam for n in frames}, pts


def selftest():
    k = 47.0
    lines = []
    for kind, size in (("card", CARD_MM), ("coin", QUARTER_MM), ("screw", 13.9)):
        rng = np.random.default_rng(11)
        frames, poses, cams, pts = _scene(kind, rng, k, decoys=(kind == "coin"))
        dets = {}
        for n, img in frames.items():
            if kind == "card":
                c = detect_card(img)
                found = [] if c is None else [c]
            else:
                found = [ellipse_points(el) for el in detect_circles(img)]
            if found:
                dets[n] = found
        assert len(dets) >= 8, f"{kind}: found in only {len(dets)} of {len(frames)} frames"
        r = estimate(dets, poses, cams, pts, kind, size)
        err = 100 * (r["scale_mm_per_unit"] / k - 1)
        assert abs(err) < 1.5, (kind, err, r)
        if kind == "card":     # the outline the height pass masks: a rectangle of the card's size
            o = r["scale_mm_per_unit"] * np.array(r["outline_units"])
            sides = sorted(float(np.linalg.norm(o[i] - o[(i + 1) % 4])) for i in range(4))
            assert abs(sides[0] / 53.98 - 1) < 0.06 and abs(sides[3] / 85.6 - 1) < 0.06, sides
            assert abs(sides[1] / sides[0] - 1) < 0.02 and abs(sides[3] / sides[2] - 1) < 0.02, sides       # a rectangle, not a skewed hull
        else:
            assert r["outline_units"] is None
        # the plane lift matters for a coin (1.75 mm of thickness reads about 0.7% off without it)
        r0 = estimate(dets, poses, cams, pts, kind, size, thickness_mm=0.0)
        # a wrong size in mm moves the scale in proportion
        sz2 = tuple(1.03 * s for s in size) if kind == "card" else 1.03 * size
        r2 = estimate(dets, poses, cams, pts, kind, sz2)
        assert abs(r2["scale_mm_per_unit"] / (1.03 * k) - 1) < 0.015, (kind, r2)
        lines.append(f"{kind}: scale {r['scale_mm_per_unit']:.2f} vs {k} ({err:+.2f}%), {r['n_readings']} readings from {r['n_frames']} frames, "
                     f"spread {r['spread_pct']:.2f}%; without the thickness lift {100 * (r0['scale_mm_per_unit'] / k - 1):+.2f}%")
        if kind == "coin":
            assert r["warning"], r        # a 30 mm decoy disc is seen nearly as often as the coin: the result must say so
            lines[-1] += f"; {r['readings_total'] - r['n_readings']} readings of the decoy discs (15 and 30 mm) were outvoted, and it warned: {r['warning']}"
    # nothing round in view -> a plain refusal, not a number
    blank = cv2.GaussianBlur(np.random.default_rng(2).integers(60, 190, (1080, 1920, 3)).astype(np.uint8), (0, 0), 6)
    assert detect_circles(blank) == []
    try:
        estimate({}, poses, cams, pts, "coin", QUARTER_MM)
        raise AssertionError("an empty detection set was accepted")
    except ValueError:
        pass
    # too few frames is refused
    one = {n: dets[n] for n in list(dets)[:2]}
    try:
        estimate(one, poses, cams, pts, "screw", 13.9)
        raise AssertionError("two frames were accepted")
    except ValueError:
        pass
    print("selftest ok:\n  " + "\n  ".join(lines))
    print("Checked once by hand, not in the self-test: a coin only 28 grey levels brighter than the board was also found in 10 of 10 frames.")
    print("NOT tested: a real card, coin or screw head (glare, wear, dark or similar colours, motion blur), real COLMAP points and poses, "
          "a curved surface, a head that is not flush with the surface, other phones")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?")
    ap.add_argument("--ref", choices=list(NAME), default="card")
    ap.add_argument("--mm", type=float, nargs="+", help="coin or screw-head diameter in mm (a card takes LONG SHORT; default 85.60 53.98)")
    ap.add_argument("--frames", type=int, default=40)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest or not a.run:
        selftest()
        sys.exit(0)
    if a.ref == "card":
        size = tuple(a.mm) if a.mm and len(a.mm) == 2 else CARD_MM
    elif a.ref == "coin":
        size = a.mm[0] if a.mm else QUARTER_MM
    else:
        if not a.mm:
            ap.error("--mm (the screw-head rim diameter) is needed with --ref screw")
        size = a.mm[0]
    try:
        r = run(a.run, a.ref, size, a.frames)
    except ValueError as e:
        sys.exit(f"Could not set the scale from the {NAME[a.ref]}: {e}")
    print(f"scale {r['scale_mm_per_unit']:.3f} mm/unit from {r['n_readings']} readings in {r['n_frames']} frames "
          f"(spread {r['spread_pct']:.2f}%)" + (f"; marker {r['marker_scale_mm_per_unit']:.3f} -> error {r['error_vs_marker_pct']:+.2f}%" if "error_vs_marker_pct" in r else "")
          + (f"\nWARNING: {r['warning']}" if r["warning"] else ""))
