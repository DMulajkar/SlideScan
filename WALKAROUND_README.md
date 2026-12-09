# Walk-around method (methods 2 and 3, tag-once)

Film a slow walk-around of the board. COLMAP gets the camera poses from the video alone.
The printed tag, visible in a few frames, fixes the metric scale and the board plane once.
A plane sweep then reads each bolt's height against the local board.

Written 2026-10-28 on a synthetic board, then run on four real videos of one matte board (2026-10-29 to 2026-11-11).
**Start with the "Quick start" in `README.md`**, which has the install and the full command sequence that worked; this file
holds the details, the error table and the limits. The "What was and was not tested" section below is the original
synthetic-only note and is out of date: real runs have happened, but only on that one board.

## New files (nothing existing is changed)
```
SlideScan/
  methods/walkaround_sfm.py   step 1: frames -> camera poses (pycolmap)
  methods/walkaround.py       step 2: poses + tag -> heights, candidates, map
  test_walkaround.py          self-test on a synthetic board
  WALKAROUND_README.md        this file
```
Copy the folder contents over `C:\Users\mmtes\Desktop\SlideScan`. No existing file is overwritten.

## Install (once)
In the WSL venv (`~/vslam/.venv`, Python 3.12):
```
pip install pycolmap opencv-python numpy scipy
```
Run **both** steps in WSL; the run folder is at `/mnt/c/Users/mmtes/Desktop/SlideScan/runs/<run>`.
Copy the run's frames into WSL's own disk first: running on `/mnt/c` was slow and COLMAP crashed WSL until `.wslconfig` had
`memory=20GB`, `swap=16GB`, and the run used `--max-image-size 2400 --threads 4`. pycolmap's wheels are CPU-only; that is fine, only sparse SfM runs.
pycolmap has no Linux ARM wheel, so this does not install on an ARM server (such as Oracle's free A1 box) without building it from source.
Check first: `python test_walkaround.py --quick` (about 2 min) then `python test_walkaround.py` (about 10 min).

## Before you film
1. **Add texture to the board.** The method matches what the camera sees. A plain matte board gives nothing to match.
   Matte tape scraps or a speckle of paint on the board are enough. Keep the bolts, nuts and markers as they are.
2. **The tag.** The existing printed markers are the tag. At least one must be sharp, flat on the board and visible in
   a few frames **from clearly different positions** (move sideways about 10 cm while it is in view). The start and the
   end of the sweep are the easy places. It does not need to be in every frame.
3. **Camera.** iPhone main lens (1x), 4K 30 fps, no zoom change. Lock exposure and focus (long-press on the board).
   Standoff 20 to 30 cm. Soft, steady light with no glare on the bolts, and keep your own shadow off the board.
4. **Motion.** One slow orbit, 15 to 30 s, with real sideways travel (30 cm or more in total) and some change of angle.
   Slow enough that single frames are sharp. Do not rotate the phone between portrait and landscape.
5. Measure the bolt heights with calipers as usual; `targets.json` carries them.

## Run
```
python slidescan.py new ...                       (existing; make the run, then add the video to raw/)
python slidescan.py frames runs/<run> --every 3   (existing; about 10 frames per second)
python slidescan.py check runs/<run>              (existing; every meta field filled, "n/a" for the light fields;
                                                   texture_help must not be "none" for this method)
python methods/walkaround_sfm.py runs/<run> --focal-35mm 26 --max-image-size 2400 --threads 4
python methods/walkaround.py runs/<run>
python score.py runs/<run> --method walkaround --gate [--min-est 5.5]
```
(In practice the two `methods/` commands ran on a WSL-local copy of the run; the exact commands are in the `README.md` Quick start.)
- `--focal-35mm 26` tells COLMAP the iPhone main camera's 35 mm-equivalent focal length. A flat board is a hard case for
  SfM without a focal-length guess. Leave it off for another lens.
- Frames are read from `frames/`, `raw/frames/`, then `raw/`. Use `--images DIR` if `slidescan.py frames` puts them elsewhere.
- `--max-tag-images 6` makes the second step use the tag from only 6 frames (a tag-once test of your own footage).

## Reading the output (`runs/<run>/methods/walkaround/`)
| File | What it is |
|---|---|
| `scale.json` | How the tag fixed the scale. `rms_mm` is how well the tag corners fit the printed layout (1 mm or so is normal for ruler-placed markers). `drift.difference_pct` compares the scale from the first half of the tagged frames with the second half. |
| `heights.json` | One row per known target: estimate, caliper height, error, score. This is the proof-of-concept number. |
| `candidates.json` | Bumps found anywhere, for `score.py` (same format as the other methods). |
| `heightmap.png` | Height above the local board, targets circled: estimate, then caliper in brackets. |
| `diagnostics.json` | Settings and the frames used. |

My starting thresholds (guesses, set before any real run): mean absolute error under 0.5 mm is a clear pass; over 1 mm means
try Metashape on the same frames, then the known-pose triangulation (option A in the bench-test plan).
A target with a low score or "no local board" had nothing to match; add texture and refilm before blaming the method.

## Check the video first (added 2026-11-30)
`python methods/capture_check.py video.MOV` (add `--no-markers` for length-scale runs, `--report` for the raw numbers) looks at the video in seconds,
before COLMAP, and says what to redo with the seconds affected: too fast, blurry, frames not overlapping, too little sideways travel,
plain board, markers seen too rarely, too short. Exit code 1 means redo. `--selftest` is its self-test (synthetic video only). Every
threshold is a guess from the filming advice above; compare the `--report` numbers on your good and bad videos and move the constants at the top of the file.

## What to do when it stops
| Message | Meaning |
|---|---|
| `COLMAP built no model` | Too little overlap, blur, or a plain board. Add texture, film slower. |
| `fewer than 80% of the frames registered` | Usable, but coverage is thin. |
| `the tag fixed only N corners` | The tag was not seen sharply from two different positions. |
| `the tag does not fit the board layout` | A marker is glued rotated or off its `board.json` position, or the board y axis is not "toward the marker's top edge". |
| `cameras came out below the board` | The board frame is mirrored against the corner order assumed (see top of `walkaround.py`). |
| `... is WxH but COLMAP's camera is ...` | Frames changed or were rotated since `sfm.json` was written. Rerun step 1. |

## Assumptions I could not check (your files are on your PC, not here)
*Update 2026-11-10: run A (`runs/2026-10-29_walkaround-a`) confirmed 1, 2 and 4 (the tag fit 16 corners, rms 1.51 mm) and
3 (`walkaround` is now in `slidescan.py`'s method vocabulary). Run A's board had no added texture; `check` now rejects that.
`score.py --gate` also prints how many targets under 2 mm were flagged, because Gate A alone cannot show that.*
1. **`board.json` layout.** The loader wants a `markers` list of `{id, x_mm, y_mm}` (it falls back to `planned_xy_mm`)
   and a `marker_mm` size (default 40). It stops with a message naming the keys it found if that does not match.
2. **`targets.json` layout.** A `targets` list (or a bare list) of `{id, x_mm, y_mm, measured_mm}`. IDs starting with `D` are decoys.
3. **Where `slidescan.py frames` writes frames**, and whether `slidescan.py check` accepts `"method": "walkaround"` in
   `meta.json`. If `check` rejects it, add `walkaround` to the method vocabulary in `slidescan.py` (search for `grazing`).
4. **Marker orientation.** Corners are assumed TL, TR, BR, BL of a marker glued square with its top edge toward +y, as in the Phase 1 plan.
5. **Python.** The Windows base env is Python 3.14; pycolmap wheels for 3.14 may not exist, which is why step 1 is WSL.

## What was and was not tested
Tested on a synthetic scene (textured board, 4 markers, 7 flat-topped bolts at 1 to 10 mm, 24 camera positions, noise added):
- the plane sweep with the true poses, the tag-to-board fit, and COLMAP end to end (results in the log of this change).
Not tested: real video, real bolts (heads are shiny and have sides that occlude neighbours; the synthetic ones are matte flat discs),
motion blur, a rolling shutter, a real iPhone lens, and Windows. The apparent-size cue and refining poses with the markers are not built.
The first real run will be harder than the synthetic one; treat its number, not the synthetic one, as the result.

## Known limits
- Heights are swept from `--h-min -3` to `--h-max 16` mm (the default was 12 until 2026-11-11). Heights read high by about 3-4 mm
  on run B2, so a 10 mm bolt read 14 and was missed at 12. Keep `--h-max` well above the tallest target; a wider range is slower.
- Heights are read from horizontal patches. Slanted or very glossy surfaces give weaker scores.
- A bolt that occludes its neighbour in oblique views can bias the board reference next to it; the score uses the best 70% of views to blunt this.
- Blind mode only scores cells seen by at least 6 of the used frames, and leaves out the marker squares (plus 3 mm) so markers cannot become detections.
- Everything depends on the SfM poses. If `mean_reprojection_error_px` in `sfm.json` is above about 1 px, look at the frames before trusting the heights.

## Replay video (added 2026-11-11)
`python replay.py runs/<run>` (WSL, needs the run's `methods/walkaround/` including `colmap/`) writes `reconstruction_replay.mp4` and
`panel_topdown_map.png` into the run folder: the recording beside the COLMAP points appearing and the camera path, then the plane-sweep
height map as a turbo mesh labelled `caliper->scan` (mm), then a top-down colour map with rings on the candidates and a turning 3D colour
point map. `--hold` seconds of height surface (default 8, 0 skips it), `--tail` seconds of ending (10), `--every N` for a quick preview.
The relief is indicative, not measured; the last frames print the run's own height error. `python test_replay.py` is the self-test.
Added 2026-11-13: `--red-mm 5.5` paints red, on the 3D colour map and its rings, the bumps whose estimated height reaches 5.5 mm (the
score's `--min-est` cut). The whole bump as drawn turns red: smoothed height 1 mm or more within 10 mm of such a candidate. `--src-fps` sets the clock when the frame numbers
count a resampled video (the web job's HDR path: 10). ffmpeg must be on PATH for H.264; without it the file is MPEG-4 Part 2, which
browsers do not play (tex1's 2026-11-11 replay is one).
Added 2026-12-02: `replay.py runs/<run> --scale-from runs/<run>/methods/walkaround/ref_scale.json` renders a marker-free run (made by
`walkaround.py --scale-from`, results in `methods/walkaround_length/`). It rebuilds the same card-scaled frame (the RANSAC seed is fixed), draws the fitted
surface patch instead of the board, and has no markers, bolts or error line (it says so on screen). `panel_topdown_map.png` is overwritten by whichever run
rendered last. Tested on one run only (IMG_3036, card scale); `test_replay.py` still passes but does not cover this mode.
Other flags worth knowing: `walkaround_sfm.py --threads N` (4 on 4K frames), `walkaround.py --h-min/--h-max` (default -3..16 mm),
`walkaround.py --max-views N` (frames in the height sweep, default 30; 10 and 15 failed on tex1 and tex2, 60 and 100 added nothing) and
`--view-range LO HI` (take those views from only that fraction of the video, to test how little footage is enough),
`score.py --min-est MM`. Commands and gotchas are in the wiki pages "SlideScan - Command Reference" and "COLMAP Crashes WSL on 4K Frames ...".

## Without markers: scale from one measured length (added 2026-11-17)
1. Measure the straight distance between two points you can see (two screw heads, two tick marks on a tape measure lying in the
   scene). Note the pixel position of each point in a few frames from around the orbit (2 at least, 4 better) in a taps file:
   `{"A": {"frame.jpg": [x, y], ...}, "B": {...}}` (full-size frame pixels).
2. `python methods/length_scale.py runs/<run> --taps taps.json --mm <length>` writes `methods/walkaround/length_scale.json`
   (and compares with the marker scale if there is one). `--selftest` is its self-test.
3. `python methods/walkaround.py runs/<run> --scale-from runs/<run>/methods/walkaround/length_scale.json` measures heights with
   that scale and with the board plane fitted to COLMAP's own points (`colmap/sparse/` must be there). No tags are looked for.
   Outputs go to `methods/walkaround_length/`, so `score.py` grades it as its own method and the marker results stay.
   With no board layout it is blind only, positions are in a frame with x from point A toward B, and only the area where COLMAP
   found the surface, 20 mm in from its edge, is searched. `--anchor-ids T04 T08` (test boards only) puts that frame on the
   board layout so targets mode and `score.py` work like the marker run.
Tested on tex1 and tex2 only (taps by eye on the T04 and T08 screw heads): scale −0.01 and −0.04% off the marker's; with
`--anchor-ids`, mean height error +2.96 and +2.98 mm (marker runs +2.88 and +3.23) and every 3.2 mm-and-up bolt flagged at
the 5.5 mm cut. Without the layout, every such bolt was still flagged, with 3 and 2 false alarms near the board's edges and 2 and 1 on
the printed markers (which are not blanked when their positions are unknown). `test_walkaround.py` checks the frame and the
points3D.bin reader. Not tested: a real slide (a curved surface needs local planes, not one), a tape-measured length, a phone tap.

## Scale from a card, coin or screw heads (added 2026-11-30)
New file `methods/ref_scale.py` (nothing existing is changed). A reference object of known size lying on the surface replaces the printed markers.
```
python methods/ref_scale.py runs/<run> --ref card                 (85.60 x 53.98 mm; --mm LONG SHORT for another card)
python methods/ref_scale.py runs/<run> --ref coin                 (US quarter 24.26 mm; --mm D for another coin)
python methods/ref_scale.py runs/<run> --ref screw --mm 13.9      (rim diameter of the screw heads on the surface)
python methods/ref_scale.py --selftest
python methods/walkaround.py runs/<run> --scale-from runs/<run>/methods/walkaround/ref_scale.json --mode blind
```
Per detection, with no matching between frames: a plane is fitted to COLMAP's sparse points around the object, the outline (card corners, or the
rim ellipse of a coin or head) is back-projected onto it, and its size in SfM units against its size in mm is one reading. Readings are pooled, the
most common value (within +-3%) wins, and a second group of similar size is reported as a warning. The plane is lifted by the thickness (card 0.76,
quarter 1.75 mm; heads 0) and the scale re-read once. It stops with a plain reason if the object is found too rarely (under 5 readings for a card,
8 otherwise, or under 4 frames) or the readings spread by more than 3%. `ref_scale.json` has the same `scale_mm_per_unit` / `A` / `B` fields as
`length_scale.json`, so `walkaround.py --scale-from` takes it as is (blind mode, one plane, outputs in `methods/walkaround_length/`).
Circles come from OpenCV's Hough search and are then fitted as ellipses on the strongest edge; cards use `card_scale.detect_card`.

### Card check without COLMAP (`methods/card_check.py`, 2026-12-02)
New file, nothing existing changed. Quick test of the card idea on one video that shows a card and a printed marker: the card's four corners give a pixel -> mm homography
(everything is on one plane), the marker is measured through it and compared with its known size.
```
python methods/card_check.py VIDEO_OR_FOLDER [--marker-mm 38.3] [--every 6] [--card-mm 85.60 53.98] [--gate 0.10] [--window 0.10]
python methods/card_check.py --selftest
```
Two card finders are tried per frame (`card_scale.detect_card`, and a saturation-based one that masks the markers' white paper); the one that makes the marker most
square is used. A reading counts if the marker comes out square (`--gate`) and lies within `--window` of the median of the others (a wrong outline can still look
square at a wrong size; the median does not use the marker size). Prints readings tried/kept, mean/median/spread and error against `--marker-mm`; writes `card_check.json`.
**Tested:** rendered scene (card 38.19 vs 38.30 mm true; a card 5% too big reads 5.3% small, as it should; no card gives no kept reading), and one real video
(IMG_3036.MOV, iPhone, 4K, hand-held, `--every 3`): 81 of 358 marker readings kept, mean 38.50 mm vs the calipered 38.3 (+0.5%), spread 2.5% per frame, markers ID 0 and 3.
**Not tested / limits:** only that one video and board; the card size is nominal (not calipered); no lens-distortion correction; the saturation threshold is tuned on one tan
board; only about a fifth of readings pass (card often cut by the frame edge); the gate favours good frames; the marker size is assumed to be the 2026-10-14 sheets.

**Tested (synthetic only):** rendered boards with a card, a coin (plus three decoy discs) or six screw heads, ten views, a noisy sparse point cloud with
15% clutter: scale within 0.05% for all three (60 readings for the heads; the coin's 30 mm decoy disc was seen nearly as often and raised the warning).
Without the thickness lift a coin reads 0.7% off. **Not tested:** a real card, coin or screw head (glare, wear, similar colours, blur), real COLMAP
points and poses, a curved surface, a head standing off the surface, the web job end to end with COLMAP. The screw-head sizes on the web page come
from catalogue listings, not from slides.

## Bent or blurred tags: rescue (added 2026-12-08)
`detect_tags(detector, gray, expect)` (walkaround.py and replay.py pass the layout's ids) looks again for any expected id the
standard detector missed: `rescue_bent_tags` keeps nested quads (OpenCV otherwise keeps the paper outline and drops the bent
marker's own square) and decodes each under 242 bend hypotheses (homography plus a parabolic sag offset). It accepts only an
expected id with a black border, exact bits, clean cells and 3 agreeing hypotheses. Detector settings alone did not help
(96 combinations, 22 of 42 in every one).
`python test_marker_curve.py` (synthetic 40 mm marker on a cylinder, camera tilted across the bend): standard 22 of 42 cases,
with the rescue 33 of 42, rescued corners within 1 px. `python test_marker_curve.py --real runs/...` asks the rescue for the
45 ids that are not on the board: 0 false markers in 613 real frames. On tex1/tex2 it added 3 and 1 tagged frames (blurred
markers); tag-fit scale moved 0.001% and 0.013%.
Not handled: glare (a saturated spot a fifth of the marker wide hides it either way; print on matte paper), very tight bends
seen steeply (R 40 mm past 45 degrees, R 25 mm past 30). The tag fit still assumes the four corners of each marker lie on one
flat board, and `--surface` still needs `--scale-from`.
