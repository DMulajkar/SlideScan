"""Quick check of the bank-card scale idea on one video, with no COLMAP: does the card read the printed marker's size right?

Everything lies on one plane (board), so a card seen whole gives a pixel -> mm homography from its four corners (ISO ID-1,
85.60 x 53.98 mm; pass --card-mm for the caliper value). The ArUco marker in the same frame is measured through it and compared
with its known black-square size (--marker-mm, 38.3 for the printed sheets of 2026-10-14). No camera model is needed, which is
also the limit: lens distortion is not corrected and only one plane is seen.

  python methods/card_check.py VIDEO_OR_FOLDER [--marker-mm 38.3] [--every 6] [--card-mm 85.60 53.98] [--gate 0.10] [--window 0.10]
  python methods/card_check.py --selftest

A frame counts only if the marker comes out square through the card's homography (squareness error < --gate). That also picks
the card's long-side orientation, but it favours good frames, so the number of frames kept out of those tried is printed.
A wrong outline can still make the marker look square at a wrong size (seen: 257 mm), so readings further than --window from the
median of the rest are dropped too; the median needs no knowledge of the marker size, which only scores the result.
Writes card_check.json next to the input. New file, nothing existing changed. Written 2026-12-02; first real test: IMG_3036.MOV.
"""
import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import card_scale as cs  # detect_card (edge based, synthetic-tuned) and _refine_quad (line-fit corners)

CARD_MM = cs.CARD_MM


def detect_card_colour(img, markers, work_width=1600):
    """Card = low-saturation blob on a tan board (white body plus the black stripe), markers' white paper blanked out first.
    Whole card only: outlines that touch the frame edge are refused. Returns (4,2) ordered corners or None."""
    h, w = img.shape[:2]
    s = min(1.0, work_width / w)
    sm = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    sat = cv2.GaussianBlur(cv2.cvtColor(sm, cv2.COLOR_BGR2HSV)[:, :, 1], (5, 5), 0)
    mask = (sat < 70).astype(np.uint8) * 255                       # ponytail: fixed threshold, tuned on one tan board
    for m in markers:
        m = m.reshape(4, 2)
        c = m.mean(0)
        cv2.fillConvexPoly(mask, ((c + (m - c) * 1.9) * s).astype(np.int32), 0)   # black square x1.9 covers the paper margin
    k = np.ones((9, 9), np.uint8)
    mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k), cv2.MORPH_OPEN, k)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best, best_a = None, 0.0
    for c in cnts:
        a = cv2.contourArea(c)
        if not 0.01 * mask.size < a < 0.25 * mask.size:
            continue
        hull = cv2.convexHull(c)
        ap = cv2.approxPolyDP(hull, 0.02 * cv2.arcLength(hull, True), True)
        if len(ap) != 4 or cv2.contourArea(hull) > 1.12 * cv2.contourArea(ap):
            continue
        q = ap.reshape(4, 2) / s
        if q.min() < 8 or q[:, 0].max() > w - 8 or q[:, 1].max() > h - 8:
            continue
        if a > best_a:
            best, best_a = q, a
    if best is None:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    r = cs._refine_quad(gray, cs.order_corners(best))
    return cs.order_corners(best if r is None else r)


def marker_mm_via_card(card_q, marker_q, card_mm=CARD_MM):
    """Marker corners (4,2) measured through the card homography. Tries both long-side assignments and all four corner
    rotations; returns (squareness_err, mean_side_mm) of the one that makes the marker most square. 0 = perfect square."""
    best = (9e9, 0.0)
    for k in (0, 1):
        a, b = card_mm if k == 0 else card_mm[::-1]
        dst = np.array([[0, 0], [a, 0], [a, b], [0, b]], float)
        for r in range(4):
            H, _ = cv2.findHomography(np.roll(card_q, r, 0), dst)
            if H is None:
                continue
            M = cv2.perspectiveTransform(marker_q.reshape(-1, 1, 2).astype(np.float64), H).reshape(4, 2)
            sd = np.linalg.norm(M - np.roll(M, -1, 0), axis=1)
            err = abs(sd[0] / sd[1] - 1) + abs(sd[2] / sd[3] - 1) + abs(sd[0] / sd[2] - 1) + abs(sd[1] / sd[3] - 1)
            if err < best[0]:
                best = (float(err), float(sd.mean()))
    return best


def frame_reading(img, det, card_mm=CARD_MM):
    """One frame -> list of {id, sq_err, side_mm, detector} (best card candidate per marker), [] if no marker or no card."""
    corners, ids, _ = det.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    if ids is None:
        return []
    cands = [("colour", detect_card_colour(img, corners))]
    q = cs.detect_card(img)
    cands.append(("edge", None if q is None else cs.order_corners(q)))
    out = []
    for m, i in zip(corners, ids.ravel()):
        best = None
        for name, q in cands:
            if q is None:
                continue
            e, s = marker_mm_via_card(q, m.reshape(4, 2), card_mm)
            if best is None or e < best["sq_err"]:
                best = dict(id=int(i), sq_err=e, side_mm=s, detector=name)
        if best:
            out.append(best)
    return out


def summarise(rows, marker_mm, gate, window=0.10):
    keep = [r for r in rows if r["sq_err"] < gate]
    if keep:                                   # consensus: a wrong outline can still look square, so drop readings far from the median
        med = np.median([r["side_mm"] for r in keep])   # (uses no knowledge of marker_mm, which only scores the result)
        keep = [r for r in keep if abs(r["side_mm"] / med - 1) < window]
    out = dict(readings_tried=len(rows), readings_kept=len(keep), gate=gate, window=window, marker_mm=marker_mm)
    if keep:
        v = np.array([r["side_mm"] for r in keep])
        out.update(mean_mm=float(v.mean()), median_mm=float(np.median(v)), spread_pct=float(100 * v.std() / v.mean()),
                   min_mm=float(v.min()), max_mm=float(v.max()), frames=len({r["frame"] for r in keep}),
                   error_pct_mean=float(100 * (v.mean() / marker_mm - 1)), error_pct_median=float(100 * (np.median(v) / marker_mm - 1)),
                   by_detector={d: sum(1 for r in keep if r["detector"] == d) for d in {r["detector"] for r in keep}},
                   marker_ids=sorted({r["id"] for r in keep}))
    return out


def frames_of(path, every):
    if os.path.isdir(path):
        for i, f in enumerate(sorted(glob.glob(os.path.join(path, "*.jpg")) + glob.glob(os.path.join(path, "*.png")))):
            if i % every == 0:
                yield i, cv2.imread(f)
        return
    cap = cv2.VideoCapture(path)
    i = 0
    while True:
        if i % every:
            ok = cap.grab()
            img = None
        else:
            ok, img = cap.read()
        if not ok:
            break
        if img is not None:
            yield i, img
        i += 1


def run(path, marker_mm=38.3, every=6, card_mm=CARD_MM, gate=0.10, window=0.10):
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), cv2.aruco.DetectorParameters())
    rows, n_marker_frames = [], 0
    for i, img in frames_of(path, every):
        rs = frame_reading(img, det, card_mm)
        n_marker_frames += bool(rs)
        rows += [dict(frame=i, **r) for r in rs]
    res = summarise(rows, marker_mm, gate, window)
    res["frames_with_a_marker"] = n_marker_frames
    res["rows"] = rows
    return res


# ------------------------------------------------------------------ self-test on a rendered scene
def _scene(with_card=True, k_true=1.0, seed=0, marker_mm=38.3, card_mm=CARD_MM):
    """Tan noisy board 300 x 200 mm at 8 px/mm, a marker (with white paper margin) and optionally a card with a black stripe,
    warped by a known perspective. Returns the image. k_true scales the card (a card of the wrong size, to see the error show)."""
    rng = np.random.default_rng(seed)
    ppm = 8
    W, Hh = 300 * ppm, 200 * ppm
    base = np.full((Hh, W, 3), (95, 140, 175), np.uint8)                              # tan, BGR
    base = np.clip(base + rng.normal(0, 6, base.shape), 0, 255).astype(np.uint8)
    base = cv2.GaussianBlur(base, (0, 0), 2)
    side = int(round(marker_mm * ppm))
    mk = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), 3, side, borderBits=1)
    pad = side // 4
    paper = np.full((side + 2 * pad, side + 2 * pad), 245, np.uint8)
    paper[pad:pad + side, pad:pad + side] = mk
    x0, y0 = 40 * ppm, 70 * ppm
    base[y0 - pad:y0 + side + pad, x0 - pad:x0 + side + pad] = paper[..., None]
    if with_card:
        cw, ch = int(card_mm[0] * k_true * ppm), int(card_mm[1] * k_true * ppm)
        cx, cy = 140 * ppm, 60 * ppm
        card = np.full((ch, cw, 3), 240, np.uint8)
        card[int(0.12 * ch):int(0.30 * ch)] = 25                                          # magstripe
        card[int(0.6 * ch):int(0.8 * ch), int(0.1 * cw):int(0.35 * cw)] = (60, 150, 200)  # chip-ish patch
        base[cy:cy + ch, cx:cx + cw] = card                                               # square corners (real cards are rounded)
    src = np.float32([[0, 0], [W, 0], [W, Hh], [0, Hh]])
    dst = np.float32([[300, 500], [2200, 380], [2350, 1500], [150, 1650]])               # strong-ish perspective in 2400x1800
    return cv2.warpPerspective(base, cv2.getPerspectiveTransform(src, dst), (2400, 1800), borderValue=(170, 170, 170))


def selftest():
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), cv2.aruco.DetectorParameters())
    # 1. true-size card -> marker reads 38.3 mm within 2%
    rs = frame_reading(_scene(True), det)
    assert rs, "no reading on a clean scene"
    r = rs[0]
    print(f"clean: marker {r['side_mm']:.2f} mm (true 38.30), squareness {r['sq_err']:.3f}, via {r['detector']}")
    assert r["sq_err"] < 0.10 and abs(r["side_mm"] / 38.3 - 1) < 0.02
    # 2. detection must be shown to see a real error: a card 5% too big (nominal size assumed) must make the marker read ~5% small
    r2 = frame_reading(_scene(True, k_true=1.05), det)[0]
    print(f"card made 5% bigger: marker reads {r2['side_mm']:.2f} mm ({100 * (r2['side_mm'] / 38.3 - 1):+.1f}%)")
    assert -7.0 < 100 * (r2["side_mm"] / 38.3 - 1) < -3.0
    # 3. no card in the picture -> it must not call the marker's white paper a card (no kept reading)
    rs3 = frame_reading(_scene(False), det)
    kept = [x for x in rs3 if x["sq_err"] < 0.10]
    print(f"no card: {len(rs3)} candidate readings, {len(kept)} pass the gate")
    assert not kept, "marker paper was taken for a card"
    print("selftest OK (rendered scene only; real footage is the test)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("path", nargs="?")
    ap.add_argument("--marker-mm", type=float, default=38.3)
    ap.add_argument("--card-mm", type=float, nargs=2, default=list(CARD_MM))
    ap.add_argument("--every", type=int, default=6)
    ap.add_argument("--gate", type=float, default=0.10)
    ap.add_argument("--window", type=float, default=0.10, help="keep readings within this fraction of the median")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        sys.exit(0)
    if not a.path:
        ap.error("path required")
    res = run(a.path, a.marker_mm, a.every, tuple(a.card_mm), a.gate, a.window)
    print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in res.items() if k != "rows"})
    out = os.path.join(a.path if os.path.isdir(a.path) else os.path.dirname(os.path.abspath(a.path)), "card_check.json")
    json.dump(res, open(out, "w"), indent=1)
    print("wrote", out)
