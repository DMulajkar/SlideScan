import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_secure_storage/flutter_secure_storage.dart';

import 'api.dart';
import 'capture.dart';

void main() => runApp(const SlideScanApp());

class SlideScanApp extends StatelessWidget {
  const SlideScanApp({super.key});
  @override
  Widget build(BuildContext context) => MaterialApp(
        title: 'SlideScan',
        theme: ThemeData(colorSchemeSeed: Colors.teal, useMaterial3: true),
        home: const Home(),
      );
}

/// Server address and access code, in Android's encrypted storage. The code is typed by the user, never compiled in.
class Settings {
  static const _s = FlutterSecureStorage();
  static Future<(String, String)> load() async =>
      (await _s.read(key: 'server') ?? defaultServer, await _s.read(key: 'token') ?? '');
  static Future<void> save(String server, String token) async {
    await _s.write(key: 'server', value: server);
    await _s.write(key: 'token', value: token);
  }
}

class Home extends StatefulWidget {
  const Home({super.key});
  @override
  State<Home> createState() => _HomeState();
}

class _HomeState extends State<Home> {
  int _tab = 0;
  @override
  Widget build(BuildContext context) => Scaffold(
        appBar: AppBar(title: const Text('SlideScan')),
        body: [const CaptureTab(), const SettingsTab()][_tab],
        bottomNavigationBar: NavigationBar(
          selectedIndex: _tab,
          onDestinationSelected: (i) => setState(() => _tab = i),
          destinations: const [
            NavigationDestination(icon: Icon(Icons.videocam), label: 'Capture'),
            NavigationDestination(icon: Icon(Icons.settings), label: 'Server'),
          ],
        ),
      );
}

class CaptureTab extends StatefulWidget {
  const CaptureTab({super.key});
  @override
  State<CaptureTab> createState() => _CaptureTabState();
}

class _CaptureTabState extends State<CaptureTab> {
  String _out = 'Tap "Probe cameras" first: it lists what this phone lets an app do.';

  Future<void> _run(Future<String> Function() f) async {
    try {
      final s = await f();
      if (mounted) setState(() => _out = s);
    } on MissingPluginException {
      if (mounted) setState(() => _out = 'The native module is not installed (run setup.ps1).');
    } on PlatformException catch (e) {
      if (mounted) setState(() => _out = '${e.code}: ${e.message}');
    }
  }

  @override
  Widget build(BuildContext context) => Padding(
        padding: const EdgeInsets.all(16),
        child: Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
          FilledButton(
            onPressed: () => _run(() async =>
                const JsonEncoder.withIndent('  ').convert(await Capture.probeCameras())),
            child: const Text('Probe cameras'),
          ),
          OutlinedButton(
            onPressed: () => Clipboard.setData(ClipboardData(text: _out)),
            child: const Text('Copy result'),
          ),
          // ponytail: recording is a stub until the Camera2 recorder exists (README, Phase F2).
          OutlinedButton(
            onPressed: () => _run(() async => 'Texture ${await Capture.start()}'),
            child: const Text('Record (not built yet)'),
          ),
          const SizedBox(height: 12),
          Expanded(child: SingleChildScrollView(child: SelectableText(_out))),
        ]),
      );
}

class SettingsTab extends StatefulWidget {
  const SettingsTab({super.key});
  @override
  State<SettingsTab> createState() => _SettingsTabState();
}

class _SettingsTabState extends State<SettingsTab> {
  final _server = TextEditingController(), _token = TextEditingController();
  String _msg = '';

  @override
  void initState() {
    super.initState();
    Settings.load().then((v) {
      _server.text = v.$1;
      _token.text = v.$2;
    });
  }

  Future<void> _test() async {
    try {
      await Settings.save(_server.text.trim(), _token.text.trim());
      final ok = await SlideScanApi(_server.text.trim(), _token.text.trim()).check();
      setState(() => _msg = ok ? 'Access code accepted.' : 'Wrong access code.');
    } on ArgumentError catch (e) {
      setState(() => _msg = '${e.message}');
    } catch (e) {
      setState(() => _msg = '$e'); // never print the code itself
    }
  }

  @override
  Widget build(BuildContext context) => Padding(
        padding: const EdgeInsets.all(16),
        child: Column(children: [
          // changing the address clears the code, so it cannot be sent to a server typed in by mistake or by a prompt (SECURITY.md A3)
          TextField(
              controller: _server,
              onChanged: (_) => _token.clear(),
              decoration: const InputDecoration(labelText: 'Server address')),
          TextField(controller: _token, obscureText: true, decoration: const InputDecoration(labelText: 'Access code')),
          const SizedBox(height: 12),
          FilledButton(onPressed: _test, child: const Text('Save and test')),
          Text(_msg),
        ]),
      );
}
