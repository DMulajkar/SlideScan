// Upload/check against a fake server (no network). Run: flutter test
import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:slidescan/api.dart';

void main() {
  test('check: 200 true, 401 false, 429 LockedOut', () async {
    for (final (code, headers) in [(200, <String, String>{}), (401, <String, String>{}), (429, {'retry-after': '120'})]) {
      final api = SlideScanApi('https://x.test', 'code', client: MockClient((r) async {
        expect(r.headers['X-Token'], 'code');
        return http.Response('{}', code, headers: headers);
      }));
      if (code == 429) {
        await expectLater(api.check(), throwsA(isA<LockedOut>()));
      } else {
        expect(await api.check(), code == 200);
      }
    }
  });

  test('upload streams the file with name, ref and token, returns the job id', () async {
    final dir = await Directory.systemTemp.createTemp('slidescan_test');
    final f = File('${dir.path}/IMG_1.mp4')..writeAsBytesSync(List.filled(1000, 7));
    late http.BaseRequest seen;
    int? bytes;
    final api = SlideScanApi('https://x.test', 'code', client: MockClient((r) async {
      seen = r;
      bytes = r.bodyBytes.length;
      return http.Response(jsonEncode({'id': 'abc'}), 201);
    }));
    expect(await api.upload(f, ref: 'card'), 'abc');
    expect(seen.url.path, '/api/jobs');
    expect(seen.url.queryParameters, {'name': 'IMG_1.mp4', 'ref': 'card'});
    expect(seen.headers['X-Token'], 'code');
    expect(bytes, 1000);
    await dir.delete(recursive: true);
  });

  test('plain http is refused', () {
    expect(() => SlideScanApi('http://x.test', 'code'), throwsArgumentError);
  });
}
