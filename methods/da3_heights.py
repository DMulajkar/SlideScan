"""da3_heights.py - can Depth Anything 3 (many frames in, depth maps + camera poses out) read bolt heights as well as the walkaround?

Takes the same 30 frames the walkaround's plane sweep used (its diagnostics.json), runs DA3 on them, puts DA3's points in
board millimetres with the printed tag, and reads each target's height with walkaround's own estimator (local-board
reference, same search radii). Also runs walkaround's blind candidate search on a 3 mm grid, so score.py can grade it.

  python methods/da3_heights.py runs/<run> [--res 504] [--poses own|colmap] [--model depth-anything/DA3-BASE]   (WSL, GPU;
                                          PYTHONPATH=~/da3_pkgs for the depth_anything_3 package, installed --no-deps)
  python methods/da3_heights.py --selftest      (synthetic scene, no network: tests the fusion, tag fit and height reading)

--poses own    : DA3's own poses; the tag fit on them gives scale and the board plane (no COLMAP used for the heights).
--poses colmap : COLMAP's poses and intrinsics are given to DA3, which then only predicts depth (tests DA3's depth alone).
Writes runs/<run>/methods/da3_<poses>_r<res>/ {heights.json, candidates.json, scale.json, heightmap.npz, diagnostics.json}
and prints DA3 next to the walkaround (walkaround-hmax16 if the run has it, else walkaround) and the calipers.
Nothing existing is changed. DA3 assumes a pinhole camera; the frames' small radial distortion is left in.
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import walkaround as wk  # noqa: E402  reuse: tag detection, similarity fit, estimator, blind search, loaders

# walkaround's defaults, so both methods read heights the same way
ROI_MM, ROI_STEP, SEARCH_R, BG_R = 14.0, 1.0, 7.0, 9.0
GRID_MM, MIN_HEIGHT, REF_WIN_MM, MARGIN_MM, MARKER_MARGIN = 3.0, 2.0, 40.0, 25.0, 3.0
MIN_VIEWS, COV_VIEWS = 4, 6
CONF_PCT = 40.0   # ponytail: DA3's own GLB-export default (drop each frame's lowest 40 % confidence); not tuned here


# ------------------------------------------------------------------ pure parts (covered by --selftest)
def k_to_opencv(K, src_wh, dst_wh):
    """DA3 / COLMAP intrinsics (pixel-corner origin; DA3's resize scales K directly) on an src_wh image ->
    OpenCV K (pixel-centre origin) on a dst_wh image of the same frame."""
    K2 = np.diag([dst_wh[0] / src_wh[0], dst_wh[1] / src_wh[1], 1.0]) @ np.asarray(K, float)
    K2[0, 2] -= 0.5
    K2[1, 2] -= 0.5
    return K2


def unproject(depth, K, E, keep):
    """Depth map (h, w) with K (pixel-corner origin) and E = cam_from_world (3, 4) -> world points (n, 3) of the kept pixels."""
    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    z = depth[keep]
    Xc = np.stack([(u[keep] - K[0, 2]) / K[0, 0] * z, (v[keep] - K[1, 2]) / K[1, 1] * z, z], 1)
    return (Xc - E[:, 3]) @ E[:, :3]                          # R^T (Xc - t), row-vector form


def grid_median(P, fid, xs, ys):
    """Points (n, 3) in board mm and their frame index -> (median z per cell, points per cell, distinct frames per cell)."""
    step = xs[1] - xs[0]
    ix = np.round((P[:, 0] - xs[0]) / step).astype(int)
    iy = np.round((P[:, 1] - ys[0]) / step).astype(int)
    ok = (ix >= 0) & (ix < len(xs)) & (iy >= 0) & (iy < len(ys))
    cell = iy[ok] * len(xs) + ix[ok]
    z, f = P[ok, 2], fid[ok]
    h = np.full(len(xs) * len(ys), np.nan)
    npts = np.zeros(len(xs) * len(ys), int)
    nfr = np.zeros(len(xs) * len(ys), int)
    if len(cell):
        o = np.lexsort((z, cell))
        uc, start, cnt = np.unique(cell[o], return_index=True, return_counts=True)
        h[uc] = z[o][start + cnt // 2]                       # ponytail: upper median, fine at hundreds of points per cell
        npts[uc] = cnt
        pairs = np.unique(cell * 10_000 + f)
        uf, cf = np.unique(pairs // 10_000, return_counts=True)
        nfr[uf] = cf
    shape = (len(ys), len(xs))
    return h.reshape(shape), npts.reshape(shape), nfr.reshape(shape)


def fuse(depth, conf, E, K, fit):
    """All frames' kept pixels -> board-mm points and their frame index, using the tag fit (s, R, T)."""
    pts, fids = [], []
    for i in range(len(depth)):
        keep = (depth[i] > 0) & np.isfinite(depth[i])
        if conf is not None:
            keep &= conf[i] >= np.percentile(conf[i][keep], CONF_PCT)
        X = unproject(depth[i], K[i], E[i], keep)
        pts.append((fit["scale_mm_per_unit"] * X @ fit["R"].T + fit["T"]).astype(np.float32))
        fids.append(np.full(len(X), i, np.int32))
    return np.concatenate(pts), np.concatenate(fids)


def measure(P, fid, targets, markers, msize):
    """Board-mm points -> targeted heights (walkaround.estimate_target) and blind candidates (walkaround.blind_candidates)."""
    out = []
    for t in targets:
        xs = np.arange(t["x"] - ROI_MM, t["x"] + ROI_MM + 1e-9, ROI_STEP)
        ys = np.arange(t["y"] - ROI_MM, t["y"] + ROI_MM + 1e-9, ROI_STEP)
        h, npts, nfr = grid_median(P, fid, xs, ys)
        sc = (nfr >= MIN_VIEWS).astype(float)
        e = wk.estimate_target(xs, ys, h, sc, t["x"], t["y"], 0.4, SEARCH_R, BG_R)
        ns = int(nfr[len(ys) // 2, len(xs) // 2])
        r = {"id": t["id"], "x_mm": t["x"], "y_mm": t["y"], "measured_mm": t["measured_mm"],
             "covered": ns >= COV_VIEWS, "n_views_seen": ns, **e}
        if r["est_height_mm"] is not None and t["measured_mm"] is not None:
            r["error_mm"] = r["est_height_mm"] - t["measured_mm"]
        out.append(r)
    allx = [p[0] for p in markers.values()] + [t["x"] for t in targets]
    ally = [p[1] for p in markers.values()] + [t["y"] for t in targets]
    xs = np.arange(min(allx) - MARGIN_MM, max(allx) + MARGIN_MM + 1e-9, GRID_MM)
    ys = np.arange(min(ally) - MARGIN_MM, max(ally) + MARGIN_MM + 1e-9, GRID_MM)
    Xg, Yg = np.meshgrid(xs, ys)
    skip = np.zeros(Xg.shape, bool)
    pad = msize / 2 + MARKER_MARGIN
    for cx, cy in markers.values():
        skip |= (np.abs(Xg - cx) <= pad) & (np.abs(Yg - cy) <= pad)
    h, npts, nfr = grid_median(P, fid, xs, ys)
    active = (nfr >= COV_VIEWS) & ~skip
    cands, rel, _ = wk.blind_candidates(xs, ys, h, active.astype(float), ~active, GRID_MM, MIN_HEIGHT, 0.4, REF_WIN_MM, 2)
    cov = [t["id"] for t in targets if (m := np.hypot(Xg - t["x"], Yg - t["y"]) <= 5.0).any() and np.median(nfr[m]) >= COV_VIEWS]
    blind = {"candidates": cands, "covered_targets": cov, "covered_area_cm2": float(active.sum() * GRID_MM ** 2 / 100.0)}
    return out, blind, {"xs": xs, "ys": ys, "h": h, "rel": rel, "active": active, "n_frames": nfr}


def bare_noise(xs, ys, rel, active, targets, away_mm=12.0):
    """Height scatter of bare board: robust sd of rel on active cells farther than away_mm from every target, and how many read >= 2 mm."""
    Xg, Yg = np.meshgrid(xs, ys)
    m = active.copy()
    for t in targets:
        m &= np.hypot(Xg - t["x"], Yg - t["y"]) > away_mm
    v = rel[m]
    if v.size == 0:
        return {"cells": 0}
    return {"cells": int(v.size), "robust_sd_mm": float(1.4826 * np.median(np.abs(v - np.median(v)))),
            "cells_ge_2mm": int((v >= 2.0).sum()), "cells_ge_5mm": int((v >= 5.0).sum())}


def stats(rows, key="est_height_mm"):
    """est vs calipers over targets with both: offset, slope, scatter about the line, error with the flush bolt T01 as zero."""
    r = [x for x in rows if x.get(key) is not None and x.get("measured_mm") is not None]
    if len(r) < 3:
        return None
    t = np.array([x["measured_mm"] for x in r])
    e = np.array([x[key] for x in r])
    b, a = np.polyfit(t, e, 1)
    out = {"n": len(r), "mean_error_mm": float(np.mean(e - t)), "error_spread_mm": float(np.ptp(e - t)),
           "intercept_mm": float(a), "slope": float(b), "scatter_about_line_mm": float(np.std(e - (a + b * t)))}
    z = [x for x in r if x["id"] == "T01"]
    if z:
        e0, t0 = z[0][key], z[0]["measured_mm"]
        d = [(x[key] - e0) - (x["measured_mm"] - t0) for x in r if x["id"] != "T01"]
        out["mean_abs_error_vs_T01_mm"] = float(np.mean(np.abs(d)))
    return out


# ------------------------------------------------------------------ DA3 + run side (not covered by --selftest)
def run_da3(model_id, rgb, res, ext=None, ixt=None):
    import torch
    from depth_anything_3.api import DepthAnything3
    model = DepthAnything3.from_pretrained(model_id).to("cuda").eval()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    with torch.no_grad():
        p = model.inference(rgb, extrinsics=ext, intrinsics=ixt, process_res=res)
    secs = time.time() - t0
    E = np.asarray(p.extrinsics, float)[:, :3, :4]
    return (np.asarray(p.depth, np.float32), None if p.conf is None else np.asarray(p.conf, np.float32), E,
            np.asarray(p.intrinsics, float), {"seconds": secs, "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9,
                                              "proc_hw": list(p.depth.shape[1:]), "is_metric": str(p.is_metric)})


def colmap_dir(run_dir):
    for sub in ("walkaround-hmax16", "walkaround"):
        d = os.path.join(run_dir, "methods", sub)
        if os.path.isfile(os.path.join(d, "heights.json")):
            return d
    return None


def run(run_dir, res=504, poses="own", model_id="depth-anything/DA3-BASE", max_width=2400):
    t0 = time.time()
    w = os.path.join(run_dir, "methods", "walkaround")
    sfm = wk.load_json(os.path.join(w, "sfm.json"))
    img_dir = sfm["image_dir"] if os.path.isdir(sfm["image_dir"]) else os.path.join(run_dir, "frames")
    names = wk.load_json(os.path.join(w, "diagnostics.json"))["views"]
    by_name = {i["name"]: i for i in sfm["images"]}
    markers, msize = wk.load_markers(wk.load_json(wk.find_board(run_dir)))
    targets = wk.load_targets(run_dir)
    det = wk.make_detector()
    rgb, obs, gray_wh, cams_c, poses_c = [], {}, {}, {}, {}
    for n in names:
        im = cv2.imread(os.path.join(img_dir, n), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)  # COLMAP ignores EXIF too
        rgb.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        g, sc = wk.read_gray(os.path.join(img_dir, n), max_width)
        gray_wh[n] = (g.shape[1], g.shape[0])
        d = {i: c for i, c in wk.detect_tags(det, g, markers).items() if i in markers}
        if d:
            obs[n] = d
        cam = sfm["cameras"][by_name[n]["camera_id"]]
        cams_c[n] = wk.cv_camera(cam, sc)
        M = np.array(by_name[n]["cam_from_world"], float)
        poses_c[n] = (M[:, :3], M[:, 3])
    H0, W0 = rgb[0].shape[:2]
    print(f"{len(names)} views, tag in {len(obs)}; running DA3 ({model_id}, res {res}, poses {poses})")
    fit_c = wk.fit_similarity(obs, poses_c, cams_c, markers, msize, names)       # COLMAP on the same views, for comparison
    ext = ixt = None
    if poses == "colmap":
        ext = np.stack([np.vstack([np.hstack([poses_c[n][0], poses_c[n][1][:, None]]), [0, 0, 0, 1]]) for n in names])
        ixt = []
        for n in names:
            cam = sfm["cameras"][by_name[n]["camera_id"]]
            f, cx, cy = cam["params"][:3]
            ixt.append([[f, 0, cx], [0, f, cy], [0, 0, 1]])
        ixt = np.array(ixt, float)
    depth, conf, E, K, info = run_da3(model_id, rgb, res, ext, ixt)
    hp, wp = depth.shape[1:]
    cams_d = {n: (k_to_opencv(K[i], (wp, hp), gray_wh[n]), np.zeros(4)) for i, n in enumerate(names)}
    poses_d = {n: (E[i][:, :3], E[i][:, 3]) for i, n in enumerate(names)}
    fit = wk.fit_similarity(obs, poses_d, cams_d, markers, msize, names)
    if not fit["ok"]:
        raise SystemExit(f"the tag fixed only {fit['n_points']} corners on DA3's poses (need 4)")
    print(f"DA3: {info['seconds']:.1f} s, peak GPU {info['peak_gpu_gb']:.2f} GB, depth {wp}x{hp} (frames {W0}x{H0}); "
          f"tag fit on DA3 poses rms {fit['rms_mm']:.2f} mm ({fit['n_points']} corners); COLMAP on the same views rms "
          + (f"{fit_c['rms_mm']:.2f} mm" if fit_c["ok"] else "n/a"))
    cen = lambda F, R, t: F["scale_mm_per_unit"] * (F["R"] @ (-R.T @ t)) + F["T"]                       # noqa: E731
    cd = np.array([cen(fit, *poses_d[n]) for n in names])
    cc = np.array([cen(fit_c, *poses_c[n]) for n in names]) if fit_c["ok"] else None
    P, fid = fuse(depth, conf, E, K, fit)
    rows, blind, maps = measure(P, fid, targets, markers, msize)
    out = os.path.join(run_dir, "methods", f"da3_{poses}_r{res}" + ("" if CONF_PCT == 40.0 else f"_c{CONF_PCT:g}"))
    os.makedirs(out, exist_ok=True)
    noise = bare_noise(maps["xs"], maps["ys"], maps["rel"], maps["active"], targets)
    cdir = colmap_dir(run_dir)
    ch = wk.load_json(os.path.join(cdir, "heights.json"))["targets"]
    cm = np.load(os.path.join(cdir, "heightmap.npz"))
    noise_c = bare_noise(cm["xs"], cm["ys"], cm["rel"], cm["active"], targets)
    cmp = {"colmap_dir": os.path.basename(cdir), "da3": stats(rows), "colmap": stats(ch), "da3_bare_board": noise,
           "colmap_bare_board": noise_c, "camera_centre_rms_mm": None if cc is None else float(np.sqrt(((cd - cc) ** 2).sum(1).mean())),
           "camera_distance_to_board_mm": float(np.median(cd[:, 2]))}
    json.dump({k: v for k, v in fit.items() if k not in ("R", "T")} | {"R": fit["R"].tolist(), "T": fit["T"].tolist()},
              open(os.path.join(out, "scale.json"), "w"), indent=1)
    json.dump({"targets": rows}, open(os.path.join(out, "heights.json"), "w"), indent=1)
    json.dump(blind, open(os.path.join(out, "candidates.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(out, "heightmap.npz"), **maps)
    json.dump({"views": names, "model": model_id, "res": res, "poses": poses, "conf_pct": CONF_PCT, **info,
               "seconds_total": time.time() - t0, "comparison": cmp}, open(os.path.join(out, "diagnostics.json"), "w"), indent=1)
    byid = {r["id"]: r for r in ch}
    print(f"\n{'target':8}{'caliper':>9}{'COLMAP':>9}{'DA3':>9}{'views':>7}")
    for r in rows:
        c = byid.get(r["id"], {}).get("est_height_mm")
        f = lambda v: "--" if v is None else f"{v:.2f}"                                                 # noqa: E731
        print(f"{r['id']:8}{f(r['measured_mm']):>9}{f(c):>9}{f(r['est_height_mm']):>9}{r['n_views_seen']:>7}")
    print(json.dumps(cmp, indent=1))
    return cmp


# ------------------------------------------------------------------ self-test (synthetic scene; no network)
def _render(Rb, tb, Kp, wh, bumps):
    """Exact depth map (pixel-corner K) of the board z=0 with flat-topped round bumps [(x, y, r, h)], seen from board pose (Rb, tb)."""
    w, h = wh
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    d_cam = np.stack([(u - Kp[0, 2]) / Kp[0, 0], (v - Kp[1, 2]) / Kp[1, 1], np.ones_like(u)], -1)   # z = 1 in camera frame
    d = d_cam @ Rb                                                       # world direction per unit camera depth
    C = -Rb.T @ tb
    depth = -C[2] / d[..., 2]                                            # board plane
    for (bx, by, br, bh) in bumps:
        s = (bh - C[2]) / d[..., 2]
        px, py = C[0] + s * d[..., 0], C[1] + s * d[..., 1]
        hit = (np.hypot(px - bx, py - by) <= br) & (s > 0) & (s < depth)
        depth = np.where(hit, s, depth)
    return depth


def _look_at(C, target=np.zeros(3)):
    z = (target - C) / np.linalg.norm(target - C)
    x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    return R, -R @ C


def selftest():
    rng = np.random.default_rng(3)
    wp, hp = (320, 240)
    Kp = np.array([[300.0, 0, wp / 2], [0, 300.0, hp / 2], [0, 0, 1]])
    gray = (wp * 2, hp * 2)                                              # tags detected on a bigger image: tests the K rescale
    markers, msize = {0: (-70.0, -50.0), 1: (70.0, -50.0), 2: (-70.0, 50.0), 3: (70.0, 50.0)}, 40.0
    targets = [{"id": "T01", "x": 30.0, "y": 0.0, "measured_mm": 0.0}, {"id": "T05", "x": 0.0, "y": 0.0, "measured_mm": 4.0}]
    s0 = 40.0                                                            # 1 "DA3 unit" = 40 mm, plus a random rotation and shift
    A = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    R0 = A * np.sign(np.linalg.det(A))
    T0 = np.array([12.0, -7.0, 3.0])
    names = [f"f{i}" for i in range(12)]
    cams = [_look_at(np.array([140 * np.cos(a), 140 * np.sin(a), 230.0])) for a in np.linspace(0, 2 * np.pi, 12, endpoint=False)]
    Kg = k_to_opencv(Kp, (wp, hp), gray)
    obs = {}
    for n, (Rb, tb) in zip(names, cams):
        o = {}
        for mid, (cx, cy) in markers.items():
            c = wk.marker_corners_board(cx, cy, msize)
            px, _ = cv2.projectPoints(c, cv2.Rodrigues(Rb)[0], tb, Kg, np.zeros(4))
            o[mid] = px.reshape(4, 2) + rng.normal(0, 0.2, (4, 2))
        obs[n] = o
    # DA3-frame poses: X_board = s0 R0 X_d + T0  ->  cam_from_da3 = [Rb R0 | (Rb T0 + tb) / s0], depth / s0
    E = np.array([np.hstack([Rb @ R0, ((Rb @ T0 + tb) / s0)[:, None]]) for Rb, tb in cams])
    poses_d = {n: (E[i][:, :3], E[i][:, 3]) for i, n in enumerate(names)}
    cams_d = {n: (Kg, np.zeros(4)) for n in names}
    fit = wk.fit_similarity(obs, poses_d, cams_d, markers, msize, names)
    assert fit["ok"] and abs(fit["scale_mm_per_unit"] / s0 - 1) < 0.002 and fit["rms_mm"] < 0.3, fit
    K = np.repeat(Kp[None], len(names), 0)
    res = {}
    for label, bumps in (("bump", [(0.0, 0.0, 5.0, 4.0)]), ("flat", [])):
        depth = np.array([_render(Rb, tb, Kp, (wp, hp), bumps) / s0 for Rb, tb in cams], np.float32)
        depth *= 1 + rng.normal(0, 0.001, depth.shape).astype(np.float32)   # 0.1 % depth noise (about 0.25 mm)
        P, fid = fuse(depth, None, E, K, fit)
        rows, blind, maps = measure(P, fid, targets, markers, msize)
        res[label] = ({r["id"]: r["est_height_mm"] for r in rows}, blind)
    hb, bb = res["bump"]
    hf, bf = res["flat"]
    assert abs(hb["T05"] - 4.0) < 0.3 and abs(hb["T01"]) < 0.3, hb                      # 4 mm bump read, flush spot reads 0
    assert abs(hf["T05"]) < 0.3, hf                                                     # control: no bump in the depth, none read
    near = [c for c in bb["candidates"] if np.hypot(c["x_mm"], c["y_mm"]) < 6]
    assert near and abs(near[0]["est_height_mm"] - 4.0) < 0.6 and not bf["candidates"], (bb, bf)
    st = stats([{"id": "T01", "measured_mm": 0, "est_height_mm": 3}, {"id": "T02", "measured_mm": 1, "est_height_mm": 4},
                {"id": "T05", "measured_mm": 4, "est_height_mm": 7}])
    assert abs(st["slope"] - 1) < 1e-9 and abs(st["intercept_mm"] - 3) < 1e-9 and st["mean_abs_error_vs_T01_mm"] < 1e-9
    print(f"selftest ok: tag fit on rotated, scaled poses recovers the scale ({fit['scale_mm_per_unit']:.3f} vs {s0}), "
          f"a 4 mm bump reads {hb['T05']:.2f} mm, the flush spot {hb['T01']:.2f}, the same spot with no bump {hf['T05']:.2f}; "
          f"blind search finds the bump ({near[0]['est_height_mm']:.2f} mm) and nothing on the flat scene")
    print("NOT tested here: DA3 itself, its pose/intrinsics convention on real output, lens distortion, real frames")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", nargs="?")
    ap.add_argument("--res", type=int, default=504)
    ap.add_argument("--poses", choices=["own", "colmap"], default="own")
    ap.add_argument("--model", default="depth-anything/DA3-BASE")
    ap.add_argument("--conf-pct", type=float, default=CONF_PCT, help="drop each frame's lowest N %% confidence pixels (0 keeps all)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest or not a.run:
        selftest()
        sys.exit(0)
    CONF_PCT = a.conf_pct
    run(a.run, a.res, a.poses, a.model)
