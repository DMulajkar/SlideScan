// Mirrors capture_check.py's selftest on synthetic samples. Run: flutter test
import 'package:flutter_test/flutter_test.dart';
import 'package:slidescan/coach.dart';

List<Sample> pan({
  double seconds = 20,
  double Function(double t) wps = _slow,
  double Function(double t) sharp = _sharp,
  int tags = 5,
}) {
  final n = (seconds / stepS).round();
  return [
    for (var i = 0; i < n; i++)
      Sample(i * stepS, i == 0 ? 0 : wps(i * stepS) * stepS, 0, sharp(i * stepS), 0.5, i < tags),
  ];
}

double _slow(double t) => 0.04;
double _sharp(double t) => 100;
Set<String> codes(Verdict v) => {for (final f in v.findings) f.code};

void main() {
  test('a slow sharp orbit with tags is ok', () {
    final v = check(pan());
    expect(v.findings, isEmpty);
    expect(v.verdict, 'ok');
  });
  test('a fast stretch is too_fast and redo', () {
    final v = check(pan(wps: (t) => t >= 5 && t < 8 ? 0.25 : 0.04));
    expect(codes(v), contains('too_fast'));
    expect(v.verdict, 'redo');
  });
  test('blur alone is only a warning', () {
    final v = check(pan(sharp: (t) => t >= 5 && t < 8 ? 20 : 100));
    expect(codes(v), {'blurry'});
    expect(v.verdict, 'warn');
  });
  test('short, tagless and barely moving are caught', () {
    expect(codes(check(pan(seconds: 5))), contains('too_short'));
    expect(codes(check(pan(tags: 0))), contains('no_tag'));
    expect(codes(check(pan(wps: (t) => 0.005))), contains('too_little_travel'));
  });
  test('no tag needed when markers are off (card, coin, screw)', () {
    expect(check(pan(tags: 0), markers: false).verdict, 'ok');
  });
  test('almost no samples is no_video', () {
    expect(codes(check(pan(seconds: 0.2))), {'no_video'});
  });
}
