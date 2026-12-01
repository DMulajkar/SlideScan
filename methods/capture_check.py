"""Pre-flight check of a walk-around video: plain-language warnings and a redo tip, BEFORE COLMAP runs.

Alan's question (2026-11-23 email): does the system say "motion too fast, please slow down on the next pass"?
Until now no: walkaround_sfm.py only fails after minutes of work. This looks at the video itself in seconds
(sharpness, camera speed, overlap, total travel, texture, tag visibility) and names the seconds that went wrong.

    python methods/capture_check.py video.MOV [--no-markers] [--fps F] [--json out.json] [--report]
    python methods/capture_check.py --selftest

Exit code 1 if any "redo" finding, else 0. Importable: check_video(path) / check_frames(samples) -> dict.

ponytail: every threshold below is a GUESS, set from the README's guidance (slow 15-30 s orbit, 30 cm or more of
travel at 20-30 cm standoff), not calibrated on real videos. Run with --report on the four videos that worked (tex1,
tex2, A, B2) and the ones that failed, then move the constants. Not run on real 4K video yet.
"""
import argparse
import json
import sys

import cv2
import numpy as np

W = 960                 # analysis width, px (blur must stay visible; 4K frames are shrunk to this)
STEP_S = 0.1            # seconds between analysed frames (the pipeline's `--every 3` at 30 fps)
BLUR_REL = 0.5          # a frame below this fraction of the video's median sharpness is "blurry" (median, not a high
                        # percentile: the printed markers are very sharp and would inflate it while they are in view)
FAST_W_PER_S = 0.10     # camera speed, frame widths per second; above this = "too fast" (about 3.5 cm/s at 25 cm)
LOST_RESP = 0.05        # phase-correlation response below this = frames no longer overlap / no texture
MIN_EXTENT_W = 0.5      # total sideways travel in frame widths (README: 30 cm, a frame is about 35 cm wide)
MIN_SECONDS = 10.0
MIN_TAG_SAMPLES = 3     # tag seen in at least this many analysed frames
MIN_STRETCH_S = 0.5     # a bad stretch shorter than this is ignored
LOW_TEXTURE = 8.0       # median Laplacian variance under this = a plain board, COLMAP has nothing to match


def _gray(frame):
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    h, w = g.shape
    return cv2.resize(g, (W, max(1, round(h * W / w))), interpolation=cv2.INTER_AREA)


def read_samples(path, step_s=STEP_S, fps=None):
    """Yield (t_seconds, gray frame) about every step_s. Skipped frames are grab()bed, not converted.
    fps overrides the file's own rate: the web job's HDR path writes every 3rd frame, so its frames are 1/10 s apart."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {path}")
    fps = fps or cap.get(cv2.CAP_PROP_FPS) or 30.0
    every, i = max(1, round(fps * step_s)), 0
    while cap.grab():
        if i % every == 0:
            ok, f = cap.retrieve()
            if ok:
                yield i / fps, _gray(f)
        i += 1
    cap.release()


def _stretches(times, bad, min_len=MIN_STRETCH_S):
    """Merge consecutive bad samples into [(t0, t1)] and drop the short ones."""
    out, start, prev = [], None, None
    for t, b in zip(times, bad):
        if b and start is None:
            start = t
        if not b and start is not None:
            out.append((start, prev)); start = None
        prev = t
    if start is not None:
        out.append((start, prev))
    return [(a, b) for a, b in out if b - a + STEP_S >= min_len]


def _fmt(stretches):
    return ", ".join(f"{a:.0f}-{b:.0f} s" for a, b in stretches[:4]) + (" ..." if len(stretches) > 4 else "")


def check_frames(samples, markers=True):
    """samples: iterable of (t, gray frame). Returns {'findings': [...], 'numbers': {...}, 'verdict': 'ok'|'warn'|'redo'}."""
    det = None
    if markers:
        det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),
                                      cv2.aruco.DetectorParameters())
    ts, sharp, shift, resp, tag = [], [], [], [], 0
    prev, win = None, None
    for t, g in samples:
        ts.append(t)
        sharp.append(float(cv2.Laplacian(g, cv2.CV_64F).var()))
        if det is not None and len(det.detectMarkers(g)[0]):
            tag += 1
        if prev is None:
            shift.append((0.0, 0.0)); resp.append(1.0)
        else:
            if win is None:
                win = cv2.createHanningWindow(g.shape[::-1], cv2.CV_32F)
            (dx, dy), r = cv2.phaseCorrelate(prev.astype(np.float32), g.astype(np.float32), win)
            shift.append((dx / g.shape[1], dy / g.shape[1])); resp.append(float(r))   # frame widths per step
        prev = g
    n = len(ts)
    if n < 3:
        return {"findings": [dict(level="redo", code="no_video", message="The video has no usable frames.",
                                  tip="Film it again and check that it plays.")], "numbers": {}, "verdict": "redo"}
    ts, sharp, resp = np.array(ts), np.array(sharp), np.array(resp)
    sh = np.array(shift)
    speed = np.hypot(sh[:, 0], sh[:, 1]) / STEP_S                 # frame widths per second
    cum = np.cumsum(sh, axis=0)
    extent = float(max(np.ptp(cum[:, 0]), np.ptp(cum[:, 1])))
    dur = float(ts[-1] - ts[0])
    ref = float(np.median(sharp))
    nums = {"seconds": round(dur, 1), "median_sharpness": round(float(np.median(sharp)), 1),
            "blurry_frames_pct": round(100 * float(np.mean(sharp < BLUR_REL * ref)), 1),
            "median_speed_w_per_s": round(float(np.median(speed[1:])), 3),
            "max_speed_w_per_s": round(float(speed[1:].max()), 3), "travel_frame_widths": round(extent, 2),
            "lost_overlap_pct": round(100 * float(np.mean(resp[1:] < LOST_RESP)), 1), "frames_with_tag": tag}
    f = []

    def add(level, code, message, tip):
        f.append(dict(level=level, code=code, message=message, tip=tip))

    if dur < MIN_SECONDS:
        add("redo", "too_short", f"The video is only {dur:.0f} s long.",
            "Film one slow orbit of 15 to 30 seconds.")
    if float(np.median(sharp)) < LOW_TEXTURE:
        add("redo", "no_texture", "The board looks plain, so there is almost nothing to match between frames.",
            "Add matte tape scraps or a speckle of paint to the board, then film again.")
    fast = _stretches(ts, speed > FAST_W_PER_S)
    if fast:
        add("redo", "too_fast", f"Camera moved too fast at {_fmt(fast)}.",
            "Please slow down on the next pass: move the phone about 1 to 2 cm per second.")
    blur = _stretches(ts, sharp < BLUR_REL * ref)
    if blur and not fast:
        add("warn", "blurry", f"Frames look blurry at {_fmt(blur)}.",
            "Hold the phone steadier or add light, and tap the board to lock focus before filming.")
    lost = _stretches(ts[1:], resp[1:] < LOST_RESP)
    if lost:
        add("redo", "lost_overlap", f"Consecutive frames stopped overlapping at {_fmt(lost)}.",
            "Slow down, and keep the same patch of board in view from one moment to the next.")
    if dur >= MIN_SECONDS and extent < MIN_EXTENT_W:
        add("redo", "too_little_travel", "The camera barely moved sideways, so depth cannot be worked out.",
            "Move the phone about 30 cm sideways across the board in one slow orbit, changing angle a little.")
    if markers and tag < MIN_TAG_SAMPLES:
        add("redo", "no_tag", "The printed markers were seen in too few frames to set the scale.",
            "Keep at least one marker sharp and in view at the start and again at the end of the orbit.")
    verdict = "redo" if any(x["level"] == "redo" for x in f) else "warn" if f else "ok"
    return {"verdict": verdict, "findings": f, "numbers": nums}


def check_video(path, markers=True, fps=None):
    return check_frames(read_samples(path, fps=fps), markers)


def show(res):
    mark = {"ok": "OK", "warn": "WARNING", "redo": "REDO"}
    print(f"{mark[res['verdict']]}: capture check")
    for x in res["findings"]:
        print(f"  [{x['level']}] {x['message']} {x['tip']}")
    if res["verdict"] == "ok":
        print("  No problems found. (Thresholds are guesses; this does not promise COLMAP will succeed.)")


# ---------------------------------------------------------------- self-test (synthetic video, no real data)
def _board(seed=0, size=(1800, 2600)):
    rng = np.random.default_rng(seed)
    b = np.full(size, 128, np.uint8)
    for _ in range(2500):
        y, x = rng.integers(0, size[0]), rng.integers(0, size[1])
        cv2.circle(b, (int(x), int(y)), int(rng.integers(2, 10)), int(rng.integers(30, 230)), -1)
    return cv2.GaussianBlur(b, (0, 0), 0.7)


def _pan(board, speeds_w_per_s, fps_step=STEP_S, blur_fast=True, tag=True, seed=0):
    """Camera window sliding along x at the given per-sample speeds (frame widths per second). Returns [(t, gray)]."""
    H, Wb = board.shape
    fw, fh = W, 720
    x, out = 0.0, []
    if tag:
        m = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), 0, 200)
        board = board.copy(); board[400:600, 100:300] = cv2.copyMakeBorder(m[10:190, 10:190], 10, 10, 10, 10,
                                                                           cv2.BORDER_CONSTANT, value=255)
    for i, v in enumerate(speeds_w_per_s):
        win = board[300:300 + fh, int(x):int(x) + fw]
        if v * 1.0 > FAST_W_PER_S and blur_fast:
            k = np.zeros((1, 25), np.float32); k[0, :] = 1 / 25
            win = cv2.filter2D(win, -1, k)
        out.append((i * STEP_S, win))
        x = min(x + v * fw * STEP_S, Wb - fw - 1)
    return out


def selftest():
    b = _board()
    n = 200                                                  # 20 s of samples
    good = [0.035] * n                                       # about 1.2 cm/s at 35 cm frame width
    r = check_frames(_pan(b, good))
    codes = {x["code"] for x in r["findings"]}
    assert r["verdict"] == "ok", r
    # fast stretch in the middle: must be named with the right seconds, and say "slow down"
    fastv = [0.035] * 80 + [0.20] * 30 + [0.035] * 90
    r = check_frames(_pan(b, fastv))
    f = next(x for x in r["findings"] if x["code"] == "too_fast")
    assert r["verdict"] == "redo" and "8-11 s" in f["message"] and "slow down" in f["tip"], f
    # holding still: no travel
    r = check_frames(_pan(b, [0.0] * n))
    assert "too_little_travel" in {x["code"] for x in r["findings"]}, r
    # too short
    r = check_frames(_pan(b, [0.035] * 40))
    assert "too_short" in {x["code"] for x in r["findings"]}
    # plain board
    r = check_frames(_pan(np.full((1800, 2600), 120, np.uint8), good, tag=False), markers=False)
    assert "no_texture" in {x["code"] for x in r["findings"]}
    # tag never in view (window starts right of the marker patch)
    r = check_frames(_pan(b[:, 700:], good, tag=False))
    assert "no_tag" in {x["code"] for x in r["findings"]}
    # the same good run without the tag requirement passes
    assert check_frames(_pan(b[:, 700:], good, tag=False), markers=False)["verdict"] == "ok"
    # video reader round trip (MJPG avi) so read_samples/grab-skip logic is exercised once
    import os, tempfile
    p = os.path.join(tempfile.mkdtemp(), "t.avi")
    vw = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"MJPG"), 30, (960, 720))
    if vw.isOpened():
        for _, g in _pan(b, good):
            for _ in range(3):                               # 30 fps video, one new view per 0.1 s
                vw.write(cv2.cvtColor(cv2.resize(g, (960, 720)), cv2.COLOR_GRAY2BGR))
        vw.release()
        r = check_video(p)
        assert r["verdict"] == "ok" and abs(r["numbers"]["seconds"] - 19.9) < 0.6, r
        # --fps sets the clock: told the frames come at half the rate, the same file lasts twice as long
        assert abs(check_video(p, fps=15)["numbers"]["seconds"] - 2 * r["numbers"]["seconds"]) < 1.0
        print("video round trip ok")
    else:
        print("video round trip skipped (no MJPG writer here)")
    print("capture_check selftest ok")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", nargs="?")
    ap.add_argument("--no-markers", action="store_true", help="skip the tag check (length-scale runs)")
    ap.add_argument("--fps", type=float, help="frames per second of the file's frames, if it does not report the real clock")
    ap.add_argument("--json", help="also write the result here")
    ap.add_argument("--report", action="store_true", help="print the raw numbers, for calibrating the thresholds")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if not a.video:
        ap.error("give a video or --selftest")
    res = check_video(a.video, markers=not a.no_markers, fps=a.fps)
    show(res)
    if a.report:
        print(json.dumps(res["numbers"], indent=2))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=2)
    return 1 if res["verdict"] == "redo" else 0


if __name__ == "__main__":
    sys.exit(main())
