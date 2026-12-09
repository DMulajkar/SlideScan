// Client for web/server.py (GET /api/check, POST /api/jobs, GET /api/jobs/<id>). Same API the web page uses, so the
// server needs no change. The access code goes in the X-Token header; the server locks an address out after five wrong
// codes in 10 minutes (429 + Retry-After), which check() surfaces as LockedOut. HTTPS only.
import 'dart:convert';
import 'dart:io';

import 'package:http/http.dart' as http;

const defaultServer = 'https://slidescan-api.northcentralus.cloudapp.azure.com';

class LockedOut implements Exception {
  final int retryAfterS;
  LockedOut(this.retryAfterS);
  @override
  String toString() => 'Too many wrong codes. Try again in ${retryAfterS ~/ 60 + 1} min.';
}

class ApiError implements Exception {
  final int status;
  final String message;
  ApiError(this.status, this.message);
  @override
  String toString() => 'Server said $status: $message';
}

class Job {
  final String id, state, step; // state: queued | running | done | failed
  const Job(this.id, this.state, this.step);
  bool get finished => state == 'done' || state == 'failed';
}

class SlideScanApi {
  final Uri base;
  final String token;
  final http.Client _c;

  SlideScanApi(String baseUrl, this.token, {http.Client? client})
      : base = Uri.parse(baseUrl),
        _c = client ?? http.Client() {
    if (base.scheme != 'https') throw ArgumentError('The server address must start with https://');
  }

  Map<String, String> get _h => {'X-Token': token};
  Uri _u(String path, [Map<String, String>? q]) => base.replace(path: path, queryParameters: q);

  /// true = code accepted, false = wrong code. Throws LockedOut on 429.
  Future<bool> check() async {
    final r = await _c.get(_u('/api/check'), headers: _h);
    if (r.statusCode == 200) return true;
    if (r.statusCode == 401) return false;
    if (r.statusCode == 429) throw LockedOut(int.tryParse(r.headers['retry-after'] ?? '') ?? 600);
    throw ApiError(r.statusCode, r.body);
  }

  /// Streams the file (a 60 s 4K clip is about 200 MB; never read it into memory). ref: marker|card|coin|screw.
  Future<String> upload(File file, {String ref = 'marker', double? mm}) async {
    final req = http.StreamedRequest('POST', _u('/api/jobs', {
      'name': file.uri.pathSegments.last,
      if (ref != 'marker') 'ref': ref,
      if (mm != null) 'mm': '$mm',
    }))
      ..headers.addAll(_h)
      ..contentLength = await file.length();
    file.openRead().listen(req.sink.add, onError: req.sink.addError, onDone: req.sink.close, cancelOnError: true);
    final r = await http.Response.fromStream(await _c.send(req));
    if (r.statusCode != 201) throw ApiError(r.statusCode, r.body);
    return (jsonDecode(r.body) as Map)['id'] as String;
  }

  Future<Job> job(String id) async {
    final r = await _c.get(_u('/api/jobs/$id'), headers: _h);
    if (r.statusCode != 200) throw ApiError(r.statusCode, r.body);
    final m = jsonDecode(r.body) as Map;
    return Job(id, '${m['state']}', '${m['step'] ?? ''}');
  }

  Uri resultUrl(String id, String file) => _u('/api/jobs/$id/out/$file');
}
