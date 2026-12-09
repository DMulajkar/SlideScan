// Dart side of the native capture module (android_overlay/.../CapturePlugin.kt). Flutter's own `camera` plugin is not
// used: SlideScan needs 4K SDR, stabilisation off, locked focus/exposure/white balance, per-frame metadata and a
// chosen physical lens, which that plugin does not expose. So the camera is native Camera2 behind these channels.
//
//   probeCameras  built (Kotlin written, not yet run on a phone)
//   start / stop  NOT built: Kotlin answers notImplemented until Phase F2 (see README.md)
import 'package:flutter/services.dart';

import 'coach.dart';

class Capture {
  static const _m = MethodChannel('slidescan/capture');
  static const _coach = EventChannel('slidescan/coach');

  /// One map per camera id: facing, physical ids, focal lengths, sensor size, zoom-ratio range, min focus distance,
  /// hardware level, timestamp source, stabilisation modes, intrinsics. Answers the "Open Questions" on the wiki page.
  static Future<List<dynamic>> probeCameras() async => await _m.invokeMethod<List<dynamic>>('probeCameras') ?? [];

  /// Returns the Flutter texture id to show with `Texture(textureId: ...)`.
  static Future<int> start({String? cameraId}) async => (await _m.invokeMethod<int>('start', {'cameraId': cameraId}))!;

  /// Returns the path of the finished .mp4 (the per-frame CSV and meta.json sit beside it).
  static Future<String> stop() async => (await _m.invokeMethod<String>('stop'))!;

  /// One Sample per 0.1 s while recording, measured on the phone from a 960 px gray stream.
  static Stream<Sample> get samples =>
      _coach.receiveBroadcastStream().map((e) => Sample.fromMap(Map<String, dynamic>.from(e as Map)));
}
