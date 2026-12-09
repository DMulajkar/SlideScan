// Port of the decision rules in methods/capture_check.py (check_frames). Pure Dart, no phone needed: the native side
// measures one Sample per 0.1 s (shift, sharpness, phase-correlation response, tag seen) and this turns them into the
// same findings the server would give after the upload. Keep the constants equal to capture_check.py; they are GUESSES
// there too (not calibrated on real video). Agreement with the Python check on real clips is still to be tested.
import 'dart:math' as math;

const stepS = 0.1; // seconds between samples
const blurRel = 0.5; // a sample under this fraction of the median sharpness is blurry
const fastWPerS = 0.10; // frame widths per second
const lostResp = 0.05; // phase-correlation response below this = no overlap
const minExtentW = 0.5; // sideways travel, frame widths
const minSeconds = 10.0;
const minTagSamples = 3;
const minStretchS = 0.5;
const lowTexture = 8.0; // median Laplacian variance

class Sample {
  /// t seconds; dx, dy shift since the previous sample in frame widths; sharp = Laplacian variance;
  /// resp = phase-correlation response; tag = an ArUco tag was seen.
  final double t, dx, dy, sharp, resp;
  final bool tag;
  const Sample(this.t, this.dx, this.dy, this.sharp, this.resp, this.tag);

  factory Sample.fromMap(Map m) => Sample((m['t'] as num).toDouble(), (m['dx'] as num).toDouble(),
      (m['dy'] as num).toDouble(), (m['sharp'] as num).toDouble(), (m['resp'] as num).toDouble(), m['tag'] == true);
}

class Finding {
  final String level, code, message, tip; // level: redo | warn
  const Finding(this.level, this.code, this.message, this.tip);
}

class Verdict {
  final String verdict; // ok | warn | redo
  final List<Finding> findings;
  final Map<String, double> numbers;
  const Verdict(this.verdict, this.findings, this.numbers);
}

double _median(List<double> v) {
  final s = [...v]..sort();
  final n = s.length;
  return n.isOdd ? s[n ~/ 2] : (s[n ~/ 2 - 1] + s[n ~/ 2]) / 2;
}

List<(double, double)> _stretches(List<double> ts, List<bool> bad) {
  final out = <(double, double)>[];
  double? start, prev;
  for (var i = 0; i < ts.length; i++) {
    if (bad[i] && start == null) start = ts[i];
    if (!bad[i] && start != null) {
      out.add((start, prev!));
      start = null;
    }
    prev = ts[i];
  }
  if (start != null) out.add((start, prev!));
  return out.where((s) => s.$2 - s.$1 + stepS >= minStretchS).toList();
}

String _fmt(List<(double, double)> s) =>
    '${s.take(4).map((x) => '${x.$1.toStringAsFixed(0)}-${x.$2.toStringAsFixed(0)} s').join(', ')}${s.length > 4 ? ' ...' : ''}';

Verdict check(List<Sample> samples, {bool markers = true}) {
  final n = samples.length;
  if (n < 3) {
    return const Verdict('redo', [
      Finding('redo', 'no_video', 'The video has no usable frames.', 'Film it again and check that it plays.')
    ], {});
  }
  final ts = [for (final s in samples) s.t];
  final sharp = [for (final s in samples) s.sharp];
  final resp = [for (final s in samples) s.resp];
  final speed = [for (final s in samples) math.sqrt(s.dx * s.dx + s.dy * s.dy) / stepS];
  var cx = 0.0, cy = 0.0, minX = 0.0, maxX = 0.0, minY = 0.0, maxY = 0.0;
  for (final s in samples) {
    cx += s.dx;
    cy += s.dy;
    minX = math.min(minX, cx);
    maxX = math.max(maxX, cx);
    minY = math.min(minY, cy);
    maxY = math.max(maxY, cy);
  }
  final extent = math.max(maxX - minX, maxY - minY);
  final dur = ts.last - ts.first;
  final ref = _median(sharp);
  final tag = samples.where((s) => s.tag).length;
  final nums = <String, double>{
    'seconds': dur,
    'median_sharpness': ref,
    'blurry_frames_pct': 100 * sharp.where((x) => x < blurRel * ref).length / n,
    'median_speed_w_per_s': _median(speed.sublist(1)),
    'max_speed_w_per_s': speed.sublist(1).reduce(math.max),
    'travel_frame_widths': extent,
    'lost_overlap_pct': 100 * resp.sublist(1).where((x) => x < lostResp).length / (n - 1),
    'frames_with_tag': tag.toDouble(),
  };
  final f = <Finding>[];
  if (dur < minSeconds) {
    f.add(Finding('redo', 'too_short', 'The video is only ${dur.toStringAsFixed(0)} s long.',
        'Film one slow orbit of 15 to 30 seconds.'));
  }
  if (ref < lowTexture) {
    f.add(const Finding('redo', 'no_texture',
        'The board looks plain, so there is almost nothing to match between frames.',
        'Add matte tape scraps or a speckle of paint to the board, then film again.'));
  }
  final fast = _stretches(ts, [for (final v in speed) v > fastWPerS]);
  if (fast.isNotEmpty) {
    f.add(Finding('redo', 'too_fast', 'Camera moved too fast at ${_fmt(fast)}.',
        'Please slow down on the next pass: move the phone about 1 to 2 cm per second.'));
  }
  final blur = _stretches(ts, [for (final v in sharp) v < blurRel * ref]);
  if (blur.isNotEmpty && fast.isEmpty) {
    f.add(Finding('warn', 'blurry', 'Frames look blurry at ${_fmt(blur)}.',
        'Hold the phone steadier or add light, and tap the board to lock focus before filming.'));
  }
  final lost = _stretches(ts.sublist(1), [for (final r in resp.sublist(1)) r < lostResp]);
  if (lost.isNotEmpty) {
    f.add(Finding('redo', 'lost_overlap', 'Consecutive frames stopped overlapping at ${_fmt(lost)}.',
        'Slow down, and keep the same patch of board in view from one moment to the next.'));
  }
  if (dur >= minSeconds && extent < minExtentW) {
    f.add(const Finding('redo', 'too_little_travel',
        'The camera barely moved sideways, so depth cannot be worked out.',
        'Move the phone about 30 cm sideways across the board in one slow orbit, changing angle a little.'));
  }
  if (markers && tag < minTagSamples) {
    f.add(const Finding('redo', 'no_tag', 'The printed markers were seen in too few frames to set the scale.',
        'Keep at least one marker sharp and in view at the start and again at the end of the orbit.'));
  }
  final verdict = f.any((x) => x.level == 'redo') ? 'redo' : f.isNotEmpty ? 'warn' : 'ok';
  return Verdict(verdict, f, nums);
}
