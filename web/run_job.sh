#!/usr/bin/env bash
# One web job (called by web/server.py): upload -> frames -> COLMAP poses -> heights -> score -> replay video.
#   bash web/run_job.sh <job dir>     the job dir holds upload.<ext>; results land in <job dir>/out/
# Prints "STEP ..." lines; server.py shows the latest one on the page as progress.
# Same settings as the PC walkaround runs (Command Reference), with HDR tone-mapped first
# (an HDR video decoded straight by OpenCV reads about 0.4 mm off the PC; see SlideScan on Azure).
set -euo pipefail
J=$(realpath "$1"); R=$J/run; OUT=$J/out
P=${SLIDESCAN_PY:-$HOME/vslam/.venv/bin/python}
V=$(ls "$J"/upload.* | head -1)
REF=marker; MM=                           # what sets the scale; server.py writes options.env after checking the values
[ -f "$J/options.env" ] && . "$J/options.env"
cd "$(dirname "$(realpath "$0")")/.."    # SlideScan/, where board.json lives

mkdir -p "$R/raw" "$OUT"
cp board.json "$R/targets.json"           # the test board's marker layout and bolt heights
printf '{"date": "%s", "device": "web upload", "method": "walkaround", "notes": "web job"}\n' "$(date -u +%F)" > "$R/meta.json"

echo "STEP Checking the video"
TRC=$(ffprobe -v error -select_streams v:0 -show_entries stream=color_transfer -of csv=p=0 "$V" | head -1)
TRC=${TRC%%,*}                            # iPhone files print "arib-std-b67," (an empty side-data field)
FPS=$(ffprobe -v error -select_streams v:0 -show_entries stream=r_frame_rate -of csv=p=0 "$V" | head -1 | awk -F/ '{print $1/($2?$2:1)}')
FPS=${FPS:-30}; CLOCK=$FPS                 # frame numbers count source frames, for the replay video's clock
case "$TRC" in
  arib-std-b67|smpte2084)   # HLG (iPhone) or PQ; ponytail: PQ path untested
    echo "STEP Tone-mapping the HDR video ($TRC)"
    VF="select=not(mod(n\,3)),zscale=tin=$TRC:min=bt2020nc:pin=bt2020:rin=tv:t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv,format=yuv420p"
    ffmpeg -hide_banner -loglevel error -i "$V" -an -vf "$VF" -fps_mode passthrough -c:v libx264 -preset veryfast \
      -crf 12 -colorspace bt709 -color_primaries bt709 -color_trc bt709 "$R/raw/video_sdr.mp4"
    EVERY=1; CLOCK=$(awk "BEGIN{print $FPS/3}") ;;   # every 3rd frame already selected above
  *)
    ln -s "$V" "$R/raw/video.${V##*.}"
    EVERY=3 ;;
esac

echo "STEP Checking the filming"
# Plain-language warnings and redo tips, written to out/capture_check.json for the page (and printed to the log).
# Advisory: the job carries on, because the thresholds are guesses. SLIDESCAN_STOP_ON_REDO=1 (in ~/slidescan.env) makes a
# "redo" verdict stop the job here (exit 3) instead of spending 14 minutes on a video that will fail or read badly.
SRC=$(ls "$R"/raw/video* | head -1)
NOMARK=; [ "$REF" = marker ] || NOMARK=--no-markers   # no printed markers to look for with a card, coin or screw heads
$P methods/capture_check.py "$SRC" --fps "$CLOCK" $NOMARK --json "$OUT/capture_check.json" || [ -s "$OUT/capture_check.json" ] || echo "capture check could not run; carrying on"   # exit 1 = "redo", not a crash
if [ "${SLIDESCAN_STOP_ON_REDO:-0}" = 1 ] && grep -q '"verdict": "redo"' "$OUT/capture_check.json" 2>/dev/null; then
  echo "Stopping before the long steps. Film it again as the tips say."
  exit 3
fi

echo "STEP Extracting frames and finding markers"
$P slidescan.py frames "$R" --every $EVERY
echo "STEP Solving camera poses with COLMAP"
$P methods/walkaround_sfm.py "$R" --every 3 --max-image-size 2400 --focal-35mm 26 --threads 4
if [ "$REF" != marker ]; then
  # Scale from a card, coin or screw heads on the surface (methods/ref_scale.py), then bumps found blind: no known bolts to
  # score against and the replay video needs the markers, so both are skipped. Results come from methods/walkaround_length/.
  echo "STEP Setting the scale from the $REF"
  RARGS=(--ref "$REF"); [ -n "$MM" ] && RARGS+=(--mm "$MM")
  $P methods/ref_scale.py "$R" "${RARGS[@]}" | tee "$OUT/ref_scale.txt"      # a refusal prints its reason and stops the job
  cp "$R/methods/walkaround/ref_scale.json" "$OUT/"
  echo "STEP Measuring heights"
  $P methods/walkaround.py "$R" --scale-from "$R/methods/walkaround/ref_scale.json" --mode blind
  cp "$R"/methods/walkaround_length/{heightmap.png,candidates.json,scale.json} "$OUT/"
  echo "STEP Done"
  exit 0
fi
echo "STEP Measuring heights"
$P methods/walkaround.py "$R"
echo "STEP Scoring against the board's known bolts"
$P score.py "$R" --method walkaround --gate --min-est 5.5 > "$OUT/score.txt"
cp "$R"/methods/walkaround/{heightmap.png,heights.json,candidates.json,scale.json} "$OUT/"
echo "STEP Rendering the reconstruction video"
# red = the same 5.5 mm cut as the score; a failed video still leaves the measurements above
$P replay.py "$R" --out "$OUT/reconstruction.mp4" --red-mm 5.5 --src-fps "$CLOCK" || { echo "video failed; results kept"; rm -f "$OUT"/reconstruction.mp4*; }
echo "STEP Done"                          # server.py then deletes the video and frames
