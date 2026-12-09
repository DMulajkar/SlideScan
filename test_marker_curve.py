"""Does the tag detector still find a 40 mm ArUco marker that is bent round a cylinder and seen at a tilt?

  python test_marker_curve.py            # prints the table (standard detector, then with the bent-tag rescue) and checks
  python test_marker_curve.py --glare    # adds a saturated glare spot (glossy slide) to every case
  python test_marker_curve.py --real runs/2026-11-11_walkaround-tex1 [more runs]
        # false-positive check on real frames: asks the rescue for the 45 ids that are NOT on the board (board.json: 0-3)

Synthetic only: the marker is ray-cast onto a cylinder (axis along the image-vertical world y, top line at z = 0),
photographed from 250 mm with f = 1500 px, 1920x1080, blur 0.8 px and noise 3 grey levels. The camera tilts in the
plane that crosses the curve (the worst direction: the bend is seen edge-on). Detector = methods/walkaround.py's own
make_detector and detect_tags (with and without `expect`, which turns on rescue_bent_tags). Reported per case: found or not, and how far the four
found corners sit from where the true surface corners project (px, and mm at the marker's own scale).
What it does NOT test: a real lens, motion blur, a real slide's radius (unknown), the downstream scale fit
(`fit_similarity` needs several views of the tag, not one), or real glare (a Gaussian spot here)."""
import glob
import os
import sys
import numpy as np
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "methods"))
from walkaround import make_detector, detect_tags  # noqa: E402

SIDE, PAPER = 40.0, 60.0          # marker side and printed square incl. white margin, mm
W, H, F, DIST = 1920, 1080, 1500.0, 250.0
TEX = 600                         # texture pixels across PAPER


def detector():
    return make_detector()


def texture():
    m = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), 7, int(TEX * SIDE / PAPER))
    t = np.full((TEX, TEX), 255, np.uint8)
    o = (TEX - m.shape[0]) // 2
    t[o:o + m.shape[0], o:o + m.shape[1]] = m
    return t


def camera(tilt_deg):
    th = np.radians(tilt_deg)
    C = DIST * np.array([np.sin(th), 0, np.cos(th)])
    fwd = -C / np.linalg.norm(C)
    right = np.array([np.cos(th), 0, -np.sin(th)])
    down = np.cross(fwd, right)
    return C, right, down, fwd


def surf_point(u, y, R):
    """3D point at arc length u from the top line, height y (the surface drops away from the camera side)."""
    if R is None:
        return np.array([u, y, 0.0])
    return np.array([R * np.sin(u / R), y, -R * (1 - np.cos(u / R))])


def render(R, tilt_deg, glare=0.0, seed=0):
    """-> image, true 4 corners in pixels (TL, TR, BR, BL of the marker)."""
    C, right, down, fwd = camera(tilt_deg)
    px, py = np.meshgrid(np.arange(W), np.arange(H))
    dx, dy = (px - W / 2) / F, (py - H / 2) / F
    D = dx[..., None] * right + dy[..., None] * down + fwd           # world ray directions (H, W, 3)
    if R is None:
        t = -C[2] / D[..., 2]
        P = C + t[..., None] * D
        u = P[..., 0]
    else:
        ox, oz = C[0], C[2] + R                                      # cylinder axis through (x=0, z=-R), along world y
        a = D[..., 0] ** 2 + D[..., 2] ** 2
        b = 2 * (ox * D[..., 0] + oz * D[..., 2])
        c = ox * ox + oz * oz - R * R
        disc = b * b - 4 * a * c
        t = (-b - np.sqrt(np.where(disc > 0, disc, np.nan))) / (2 * a)
        P = C + t[..., None] * D
        u = R * np.arctan2(P[..., 0], P[..., 2] + R)                 # arc length from the top line
    y = P[..., 1]
    col = ((u + PAPER / 2) / PAPER * TEX - 0.5).astype(np.float32)   # -0.5: pixel centres sit on integers
    row = ((PAPER / 2 - y) / PAPER * TEX - 0.5).astype(np.float32)   # image down = world -y
    col[~np.isfinite(col)] = -1
    row[~np.isfinite(row)] = -1
    img = cv2.remap(texture(), col, row, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=128)
    img = cv2.GaussianBlur(img, (0, 0), 0.8).astype(np.float32)
    if glare:
        gx, gy = W / 2 + 40, H / 2 - 30
        img += 400 * np.exp(-((px - gx) ** 2 + (py - gy) ** 2) / (2 * glare ** 2))
    img += np.random.default_rng(seed).normal(0, 3, img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    h = SIDE / 2
    truth = []
    for cu, cy in [(-h, h), (h, h), (h, -h), (-h, -h)]:
        v = surf_point(cu, cy, R) - C
        xc, yc, zc = v @ right, v @ down, v @ fwd
        truth.append([F * xc / zc + W / 2, F * yc / zc + H / 2])
    return img, np.array(truth)


def run_case(det, R, tilt, glare=0.0, rescue=False):
    img, truth = render(R, tilt, glare)
    found = detect_tags(det, img, {7} if rescue else None)
    if 7 not in found:
        return None
    c = found[7]
    err = np.linalg.norm(c - truth, axis=1).mean()
    mm_per_px = SIDE / np.linalg.norm(truth[1] - truth[0])
    return err, err * mm_per_px


def table(det, radii, tilts, glare, rescue):
    print("radius mm  sag mm | " + " ".join(f"tilt{t:>3}" for t in tilts) + "   (cell: corner error px, - = not found)")
    found = {}
    for R in radii:
        sag = 0.0 if R is None else R - np.sqrt(R * R - (SIDE / 2) ** 2)
        cells = []
        for t in tilts:
            r = run_case(det, R, t, glare, rescue)
            found[(R, t)] = r
            cells.append("     -" if r is None else f"{r[0]:6.2f}")
        print(f"{'flat' if R is None else R:>9}  {sag:6.1f} | " + " ".join(cells))
    n = sum(v is not None for v in found.values())
    print(f"found {n} of {len(found)}")
    return found


def real_check(runs):
    """Rescue on real frames, asked only for ids that are not on the board: anything it returns is a false marker."""
    det = make_detector()
    absent = set(range(50)) - {0, 1, 2, 3}
    frames = false = 0
    for run in runs:
        for f in sorted(glob.glob(os.path.join(run, "frames", "*.jpg")))[::4]:
            g = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
            bad = set(detect_tags(det, g, absent)) & absent
            frames += 1
            if bad:
                false += 1
                print("FALSE marker", sorted(bad), f)
    print(f"real frames checked: {frames}, frames with a false marker: {false}")
    assert frames, "no frames found (give run folders that hold frames/*.jpg)"
    assert false == 0, "the rescue invented markers"


def main():
    if "--real" in sys.argv:
        return real_check(sys.argv[sys.argv.index("--real") + 1:])
    glare = 60.0 if "--glare" in sys.argv else 0.0
    det = detector()
    radii = [None, 300, 150, 100, 60, 40, 25]
    tilts = [0, 30, 45, 60, 70, 78]
    print(f"marker {SIDE:.0f} mm, camera {DIST:.0f} mm away" + (f", glare sigma {glare:.0f} px" if glare else ""))
    print("standard detector:")
    found = table(det, radii, tilts, glare, False)
    print("with the bent-tag rescue (detect_tags with expect):")
    found_r = table(det, radii, tilts, glare, True)
    # the test must be able to fail, and the control must pass, or the table means nothing
    if not glare:
        ctrl = found[(None, 0)]
        assert ctrl is not None and ctrl[0] < 0.5, f"flat, straight-on control not found accurately: {ctrl}"
        assert any(v is None for v in found.values()), "no case failed: the test cannot show a failure (extreme cases should)"
        assert all(found_r[k] is not None for k in found if found[k] is not None), "the rescue lost a case the standard detector found"
        extra = [k for k in found if found[k] is None and found_r[k] is not None]
        assert len(extra) >= 8, f"the rescue recovered only {len(extra)} cases (11 when written)"
        assert max(found_r[k][0] for k in extra) < 1.5, "rescued corners more than 1.5 px off"
        print(f"self-check: control within 0.5 px, extreme cases can fail, rescue kept every standard find and added {len(extra)}.")


if __name__ == "__main__":
    main()
