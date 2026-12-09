# SlideScan app (Flutter, Android)

Films the walk-around, checks it live, uploads it to the existing SlideScan server (`web/server.py`, same API as the web page, no server change). Plan and reasoning: the vault pages *SlideScan Android Capture App - How to Build It Free* and *SlideScan Live Filming Coach - OpenCV on Android*. Store release steps: [PLAY_STORE.md](PLAY_STORE.md).

**Status (2026-12-09): framework only. Nothing here has been compiled or run** - Flutter is not installed on this PC, so `flutter analyze`, `flutter test` and the Kotlin build have not been tried. Expect small first-run fixes.

## Why Flutter, and where it stops
Flutter writes the screens, settings, upload, job polling and the coach's decision rules (all Dart, all testable on the PC). **The camera is not Flutter.** Flutter's `camera` plugin cannot give SlideScan what the pipeline needs (4K SDR, stabilisation off, locked focus/exposure/white balance, per-frame metadata, a chosen physical lens), so the recorder is native Kotlin (Camera2) behind a platform channel. That Kotlin piece is the hard 30% of the app; Flutter does not remove it.

## Layout
| Path | What |
|---|---|
| `lib/main.dart` | Two tabs: Capture (probe, record stub) and Server (address + access code) |
| `lib/api.dart` | `check`, streaming `upload`, `job`; HTTPS only; surfaces the server's 5-wrong-codes lockout |
| `lib/coach.dart` | Dart port of `methods/capture_check.py` `check_frames` (same constants and finding codes) |
| `lib/capture.dart` | Dart end of the native channels (`slidescan/capture`, `slidescan/coach`) |
| `android_overlay/` | Our Kotlin, copied over the generated `android/` by `setup.ps1` |
| `test/` | `coach_test.dart`, `api_test.dart` (no phone, no network) |

## Steps
1. **Install** Flutter (https://docs.flutter.dev/install/manual) and Android Studio for the SDK. Search results say the current Flutter needs JDK 17+ and recent Gradle/AGP; `flutter doctor -v` tells you what is missing. Skip the emulator: the camera needs the real phone.
2. **Generate the Android project:** `powershell -ExecutionPolicy Bypass -File .\setup.ps1` (runs `flutter create`, copies `android_overlay\`, sets minSdk 30 / targetSdk 36, adds INTERNET + CAMERA).
3. **Check:** `flutter analyze` then `flutter test`. Fix whatever the first run flags.
4. **Run on the Pixel:** USB debugging on, `flutter run`. Tap **Probe cameras**, **Copy result**, and paste it into the vault: that answers the Open Questions (lenses by zoom or physical id, hardware level, REALTIME timestamps, stabilisation modes, intrinsics).
5. **Server tab:** type the access code, **Save and test**.

## Phases (finish test each)
| | Phase | Done when |
|---|---|---|
| F0 | Toolchain + `setup.ps1` | `flutter analyze` clean, both test files pass |
| F1 | Probe on the Pixel | the JSON is pasted into the Pixel wiki page and its open questions are answered |
| F2 | Camera2 recorder in `CapturePlugin.kt` (4K SDR, stab off, locks, per-frame CSV, preview texture) | a 60 s recording runs through the unchanged server; CSV shows focus and intrinsics held; frame count equals the video's |
| F3 | Upload + job screen (progress, result link, retry; WorkManager only if foreground upload proves too fragile) | a recording uploads from the phone and the result page opens |
| F4 | Coach: native analysis stream (OpenCV phase correlation, Laplacian, ArUco) feeding `Capture.samples` into `coach.dart` | verdict matches `capture_check.py` on 9 of 10 recorded clips; no dropped frames with the coach on |
| F5 | Internal testing track on Play | one other person installs from Play and films a board unaided |
| F6 | Closed test (12 testers, 14 days) | Play grants production access |
| F7 | Production | live listing |

F0-F4 are the engineering; F5-F7 are in [PLAY_STORE.md](PLAY_STORE.md).

## Not decided / not verified
- **Package name** is `app.slidescan` (from `--org app --project-name slidescan` in `setup.ps1`; no personal name in it) and is **permanent after the first Play upload**. If it changes, rename the Kotlin folder `android_overlay/.../kotlin/app/slidescan/` and the two `package` lines to match.
- **Scope: proof of concept.** Aim for F0-F4 and sideloading or the internal track. Production-only items in PLAY_STORE.md (reviewer credentials, 12-tester closed test) can wait.
- Whether a 4K record stream + 960 px analysis stream + preview is allowed together on this phone (F1 probe, then F2).
- OpenCV for Android: the Gradle coordinate and 16 KB alignment of its native libraries were not checked.
- The access code is a single shared secret, fine for a handful of testers, not for a public store release (see PLAY_STORE.md, "App access").
- Security review of the app code is due before anyone else installs it (CLAUDE.md "Security check"); a first read is logged in the vault.
