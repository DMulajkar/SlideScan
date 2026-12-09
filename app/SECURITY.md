# SlideScan app - security and privacy workbook

Written 2026-12-09 from a read of `lib/`, `android_overlay/`, `setup.ps1` and `web/server.py` (the server side was read for how it treats what the app sends). **No tool was run**: there is no built APK, no running server was probed, Flutter is not installed. Every "verify" line below is a step to do, not a result. Use the IDs (A = app, S = server, P = privacy) when working through it.

Scope: proof of concept for the owner and a few testers (not a public release). Public-release items are marked **public only**.

## 1. What is being protected
| Asset | Why it matters |
|---|---|
| **Playground video** (up to about 200 MB, 4K) | Can show children, faces and a recognisable place. The most sensitive thing in the system |
| **Access code** (one shared secret, `SLIDESCAN_TOKEN`) | Lets anyone upload and start the Azure VM; leaks cost money and expose disk |
| **Job result links** (`/api/jobs/<id>/out/...`) | Read without any code: the link *is* the credential |
| **Results** (height map, replay video, JSON) | Equipment findings; the replay video may show scene imagery (not checked) |
| **The Azure VM and credit** | Uploaded media is parsed by ffmpeg/COLMAP/OpenCV on the server |
| **Upload key** (Play signing, later) | Lost or leaked key = someone else can ship updates |

## 2. Who could attack, and how far each gets
| Actor | Can do today | Notes |
|---|---|---|
| Stranger on the internet | Hit `/api/health`, guess codes (5 wrong per address per 10 min, then locked), guess job ids (128-bit, infeasible) | Lockout is in memory and per address |
| Holder of a leaked job link | Read that job's results; no uploads | Links never expire (S1, S2) |
| Someone with a lost/stolen tester phone | Open the app, read the code from the form (hidden, but the app sends it), upload, see recordings still on the phone | Phone lock screen is the barrier; app adds none |
| A tester with the shared code | Upload anything; cannot be told apart or revoked individually (S3) | |
| A compromised Flutter/pub dependency | Run code in the app: read the code, recordings | See A10 |
| Someone who gets the tester to change the server address | Receive the code and the video (A5) | Cheapest realistic attack; fixed partly below |
| Bystander in the video | Is recorded without agreeing | P1, P2 |

## 3. Findings
Severity is my judgement for a proof of concept with a handful of testers. **Status:** `done` = in the code now (uncompiled); `open`; `decide` = needs your call; `unchecked` = I could not see it.

### App (Flutter/Kotlin)
| ID | Sev | Finding | Fix | Verify | Status |
|---|---|---|---|---|---|
| A1 | High | Android backup is on by default, so recordings in the app's files folder and the encrypted prefs can be copied into Google backup / device transfer. A recording of children would leave the phone by a route nobody chose | `android:allowBackup="false"` on `<application>` (added to `setup.ps1`); also `android:dataExtractionRules` for Android 12+ if a plain false is not honoured | `apkanalyzer manifest print app-release.apk` shows `allowBackup=false`; after a recording run `adb shell bmgr backupnow app.slidescan` and confirm no data is staged | done in `setup.ps1`, unverified |
| A2 | High | Recording storage not built yet. If the recorder writes to shared storage (DCIM, MediaStore) other apps and Google Photos can read and sync it | Record only to the app's private `filesDir`/`cacheDir`; never ask for storage permissions; **do not call `setLocation`** so no GPS lands in the MP4; delete the file when the server returns 201 (and on a failed job only after the user chooses); sweep leftovers at app start | After a run: `adb shell run-as app.slidescan ls files cache` (debug build) is empty; Photos shows nothing; `ffprobe` on a recording shows no location tag | open (F2/F3) |
| A3 | Med | The user can type any `https://` address in the Server tab and the app will send the access code and video there. A message saying "set the server to X" would capture both | Clearing the code whenever the address is edited (added: `onChanged` clears the code field); show the host on the upload confirmation; in release builds consider a read-only address | Change the address; code field empties; upload sends nothing until re-entered | done (clear-on-edit), lock-down `decide` |
| A4 | Med | Cleartext and user-added certificate authorities are only blocked by platform defaults | Explicit `network_security_config.xml`: `cleartextTrafficPermitted="false"`, trust system CAs only (and `usesCleartextTraffic="false"` on `<application>`, added to `setup.ps1`) | mitmproxy with its CA installed as a *user* certificate: the app's requests fail, none appear in mitmproxy | partly done; config file open |
| A5 | Med | No certificate pinning, so a rogue CA the OS trusts could intercept | Not recommended for the proof of concept: Caddy renews its certificate automatically and a wrong pin locks every tester out. If wanted later, pin the intermediate's SPKI and ship a backup pin and an expiry | Only if pinning is added: test a renewal on a staging name | decide (defer) |
| A6 | Med | **Recents and screenshots** can show the live preview (children) and the code field | `FLAG_SECURE` on the activity while previewing/recording (blocks screenshots and recents thumbnail) | Take a screenshot during preview: blocked or black; recents card blank | open; `decide` (blocks the owner's own screenshots for write-ups) |
| A7 | Med | Debug and release builds not separated: a debug APK is debuggable (`run-as`, attach debugger) | Hand testers only `--release` builds; confirm `android:debuggable` absent in the merged release manifest | `apkanalyzer manifest print` on the release APK | open |
| A8 | Low | Release hygiene: no obfuscation or minification. Not a secret store, but it makes casual reverse engineering easier | `flutter build appbundle --release --obfuscate --split-debug-info=build/symbols` (keep the symbols, git-ignored); R8 stays on for Kotlin | `apkanalyzer dex packages` shows mangled Dart names | open |
| A9 | Low | Errors can echo server text: `_test` prints `'$e'`; `ApiError` carries the server body. The server returns the failed-job **log tail** (paths, tool errors) to the uploader | Never print or persist that log outside a screen the user opens; never log the code or a link; no crash-report SDKs | `adb logcat` during login, upload and a forced failure: grep for the code, the host path and `/api/jobs/` | partly done (code never printed); verify |
| A10 | Med | Supply chain: caret versions in `pubspec.yaml`; `flutter_secure_storage` 9.x relies on Jetpack's `security-crypto` on Android, which I believe Google has deprecated (from memory, **not checked today**). Gradle has no dependency verification | Commit `pubspec.lock`; `flutter pub outdated` and `dart pub deps` each release; read the changelog of any major bump; check the storage plugin's current Android backend and upgrade path; consider Gradle dependency verification later | The commands above; GitHub advisories for `http` and `flutter_secure_storage` | open |
| A11 | Low | Manifest surface: `MainActivity` must be exported (launcher) but should have no deep links, no extra intent filters, no content providers or services | Keep it that way; review the **merged** manifest after every plugin added (plugins add components) | `apkanalyzer manifest print`: only MAIN/LAUNCHER, permissions INTERNET and CAMERA | open |
| A12 | Low | Clipboard: "Copy result" copies the camera probe JSON (device facts, no secrets). Fine now; later copies of job links or notes would be bearer credentials | Never put the code or a job link on the clipboard without the user asking | review on each new copy button | ok today |
| A13 | Low | Runtime CAMERA permission flow not written yet (F2). If a foreground service is added on Android 14+, it needs a camera service type and its own Play declaration | Ask only when the user taps Record; handle "deny" and "don't ask again" without crashing | Deny the permission and tap Record | open (F2) |
| A14 | Low | Rooted/compromised phone, memory dumps of the in-app code | Out of scope for a proof of concept | | accepted |

### Server (`web/server.py`, read 2026-12-09; live VM not inspected)
| ID | Sev | Finding | Fix | Verify | Status |
|---|---|---|---|---|---|
| S1 | High (privacy) | **Retention.** Read 2026-12-09: video and frames were deleted at job end, but `out/`, `state.json`, `job.log` and `run/` stayed forever. `out/reconstruction.mp4` **is built from the recording's own frames** (`replay.py` reads `run/frames/*.jpg` and projects them onto the board), so a child in the footage stays visible in a served file. `run/` held the COLMAP database (75 to 125 MB per job in the local test runs) | **Fixed in `web/server.py` (not deployed):** `run/` deleted when a job succeeds (kept on failure for debugging); whole job folder (results, log, state) deleted `KEEP_DAYS` = 7 days after it ended, at start and hourly (`--keep-days` / `SLIDESCAN_KEEP_DAYS`, 0 = never; negative refused); finished state carries `expires` so a client can show it | `python web/test_server.py` prints ok (covers run/ removal, `expires`, sweep keeping fresh, queued, running and non-job folders, startup sweep, keep=0); a mutant with the sweep disabled fails it. On the VM after deploy: `ls ~/slidescan-jobs` shows nothing older than 7 days; `journalctl -u slidescan \| grep expired` | **done in code, not deployed.** Still open: the replay video shows the footage for those 7 days (face blur P2, or drop the video); the retention is not yet on the web page or the app; the race where a read lands as a folder is deleted can 500 once |
| S2 | Med | **Job links are bearer credentials** (now time-limited by S1's 7-day expiry once deployed): state and files need no code, 128 bits of randomness (`secrets.token_urlsafe(16)`), so guessing is infeasible but leaking is not | Expiry (S1); optionally require the code header for `/out/` (app can send it; the web page's plain links would break) | Fetch a result URL with no header (works today by design) | decide |
| S3 | Med | **One shared code.** No attribution, no revocation of one tester, a leaked phone leaks the service. A reviewer or demo code would be another copy of the same secret | Accept a list of labelled codes (env var), log the label per job, revoke by removing one | `test_server.py` extended with two codes | open; `decide` (not needed for 2-3 trusted testers) |
| S4 | Low | Lockout is per address and in memory: a restart clears it, a small race lets a few extra guesses through, and many phones behind one carrier address share a counter. A right code is refused too while locked | Fine for now; persist counters if abuse is ever seen | The journal line `locked out <addr>` appears after 5 misses | accepted |
| S5 | Low | Address comes from the last `X-Forwarded-For` entry when the socket peer is local: correct behind Caddy and the server binds `127.0.0.1`; spoofable only if port 8080 were ever exposed | Keep the VM's network security group closed except 443 | `nmap` the VM's public IP from outside: only 443 | unchecked |
| S6 | Med | Uploads of up to 2 GB per request, one job at a time, but I did not see a queue limit or disk check. A valid code can fill the disk (S1's `run/` removal and expiry cut what accumulates: about 100 MB or more per job before) | Reject when free disk is low; cap queue length | Try three large uploads with a test code on a scratch VM | unchecked |
| S7 | Med | The server parses attacker-supplied video with ffmpeg, COLMAP and OpenCV. A malformed file could hit a bug in those parsers (needs the code, so the actor is a tester or a thief of the code) | Run the pipeline as an unprivileged user with systemd hardening (`ProtectSystem`, `NoNewPrivileges`, private temp, limited network) and keep the tools updated; `slidescan.service` was not read for these | `systemd-analyze security slidescan` on the VM | unchecked |
| S8 | Low | `/api/health` is open and reveals queue length | Harmless; leave | | accepted |

### Privacy (the children question)
| ID | Finding | Action | Status |
|---|---|---|---|
| P1 | Equipment is often filmed with children nearby. The app cannot tell | First-run screen and a line above Record: film the equipment, not people; do not film children's faces; re-film if someone walks through | open; text is yours to approve |
| P2 | Face blur on the phone before upload was never researched | Research as its own step (on-device face detection plus blur on the saved MP4, cost in time and battery). Alternative: crop/aim guidance only | open (idea) |
| P3 | Privacy policy and Play's data safety form must match behaviour: video uploaded, processed, video and frames deleted after the job, **results retained** (today: forever) | Write the policy from what S1 ends up doing, not from what the web page promises | **public only** |
| P4 | Playground footage may be the property of a school or town; some sites forbid filming | Add "have permission to film here" to the first-run text | open |
| P5 | Phone leaves a recording behind (A1, A2) | Same fixes | open |

## 4. Controls already in place (read, not tested)
- `SlideScanApi` throws on `http://` base addresses (`api_test.dart` has the case; not run).
- The access code is stored through `flutter_secure_storage`, shown with `obscureText`, never interpolated into an error string, and sent only in the `X-Token` header, not the URL.
- The upload streams the file instead of reading it into memory (a 200 MB clip would otherwise risk out-of-memory).
- Only INTERNET and CAMERA are requested: no audio, location, storage or contacts.
- The server compares the code in constant time, answers 429 with Retry-After on lockout, sets `X-Content-Type-Options: nosniff` and `Cache-Control: no-store`, serves HTTPS with HSTS via Caddy, and deletes video and frames after each job.

## 5. Order of work
1. **Before anyone else installs a build (P0):** A1, A3 (done), A4 config file, A7, P1 text, P4 text, and a decision on S1 (look at the output files, then set an expiry).
2. **With the recorder (F2/F3):** A2, A6 decision, A9, A13.
3. **Before sharing the code beyond 2-3 people:** S3, S6, S7.
4. **Each release:** A8, A10 commands, A11 manifest review.
5. **Public release only:** P3, reviewer credentials (S3), pinning decision (A5), a real penetration test of the server.

## 6. Verification toolbox (all free)
- Static: `flutter analyze`; `flutter pub outdated`; `dart pub deps`; search the source for secrets and leaks: `rg -n "print\(|debugPrint|Log\.[dviwe]|X-Token|SLIDESCAN" lib android_overlay`.
- Built app: `apkanalyzer manifest print`, `apkanalyzer files list`, `apkanalyzer dex packages` (Android Studio command-line tools); `unzip -p app-release.apk | strings | rg -i "token|slidescan-api"` to confirm no code is inside.
- Traffic: mitmproxy with a user-installed CA (A4), and `adb logcat` while logging in, uploading and failing (A9).
- Files: `adb shell run-as app.slidescan ls -R files cache` on a debug build (A2).
- Optional static scanner: MobSF run locally (not evaluated here).
- Server: extend `web/test_server.py` for any server change (expiry, multiple codes); `nmap` from outside and `systemd-analyze security slidescan` on the VM.

## 7. Not covered
The live VM and its firewall, Caddy and journal logs, `slidescan.service` and `run_job.sh` hardening, the Vercel start function, the portfolio web page, any compiled app, Play Console settings, and legal advice about filming children. Record results back in the vault `log.md` as a `Security:` line when each step is done.
