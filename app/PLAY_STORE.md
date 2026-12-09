# Getting the SlideScan app on Google Play

Checked against Google's pages on 2026-12-09 where a link is given; "from memory" means not re-checked today. Re-read the live page before each step: Play's rules change often.

## Scope: proof of concept (2026-12-09)
This is a proof of concept for you and a few testers, not a public release. So: **sideload a debug/release APK or use the internal testing track** (sections 1 and 3, step 1). Everything marked **production only** below (reviewer credentials, the 12-tester closed test, the full listing and data safety polish) is parked until a public release is actually wanted. Security work does not wait: see [SECURITY.md](SECURITY.md).

## 0. Decide first (hard to undo)
| Decision | Why it matters | Default |
|---|---|---|
| **Package name** (`applicationId`) | Permanent once uploaded | `app.slidescan` (no personal name) |
| **Account type: personal or organization** | A personal account created after 2023-11-13 must run a closed test with **12 testers opted in for 14 continuous days** before production ([Google](https://support.google.com/googleplay/android-developer/answer/14151465)). Secondary sources say organization accounts are exempt; Google's page was not seen saying so, and an organization account needs a D-U-N-S number | Personal |
| **Whose name is on the account** | Personal needs government ID and a card in the legal name (from the earlier wiki research). A VT-owned phone does not make VT the publisher | You, personally |
| **Is a public listing wanted at all?** | The cheaper route for Dr. Abrahams and a few testers is the **internal testing track** (from memory: up to 100 testers by email, no review, no 12-tester rule) or the free limited-distribution registration. Production only if strangers should install it | Start internal, decide later |
| **Who can use it** | The server needs an access code and runs on a limited Azure credit | Testers only; not a public service |

## 1. Release engineering
1. **Upload key:** `keytool -genkeypair -v -keystore slidescan-upload.jks -keyalg RSA -keysize 2048 -validity 10000 -alias upload`. Keep the file and its password **outside the repo and backed up twice**; reference them from `android/key.properties` (git-ignored). Enrol in **Play App Signing** (the default for new apps): Google holds the real signing key, so a lost upload key can be reset, a lost *app-signing* key cannot.
2. **Wire signing** in `android/app/build.gradle.kts` (release `signingConfig` reading `key.properties`) per Flutter's Android deployment guide.
3. **Version:** raise the number after `+` in `pubspec.yaml` on every upload.
4. **Build:** `flutter build appbundle --release` (Play takes an `.aab`, not an `.apk`).
5. **Target API:** Play lists **Android 16 (API 36)** for new apps and updates, deadline 2026-08-31 ([Play Console help](https://support.google.com/googleplay/android-developer/answer/11926878)). `setup.ps1` sets `targetSdk = 36`.
6. **16 KB page size:** Google says apps with native code targeting Android 15+ must support 16 KB pages, with updates blocked from **2027-02-01** ([Android docs](https://developer.android.com/guide/practices/page-sizes)). Pure Kotlin/Java code is unaffected. **The OpenCV native libraries (Phase F4) are the risk**: check with Android Studio's APK Analyzer before relying on any OpenCV build.
7. **Smaller APK:** `flutter build appbundle` already splits by ABI on Play. Nothing to do.

## 2. Play Console setup (once per app)
From memory of the console; confirm in the live "Dashboard" checklist.
- **Store listing:** name, short (80) and full description, 512x512 icon, 1024x500 feature graphic, at least 2 phone screenshots. Describe it honestly as an inspection capture tool for the SlideScan service, not a consumer app.
- **Privacy policy URL** (required: the app uses the camera and sends video off the device). Host a page on the portfolio site. It must say: video of playground equipment is uploaded to the SlideScan server over HTTPS, processed, and **deleted after the job** (server behaviour per the web README), the access code is stored only on the device, no ads, no analytics, nothing sold. Check this against what the server really does before publishing it, and mention that footage can incidentally show children.
- **Data safety form:** declare **video/photos collected, shared with nothing beyond your own server, encrypted in transit, deletable on request**. Device-ID, location, contacts, audio: none (the manifest asks only for INTERNET and CAMERA). Answer from what the code does at submission time.
- **Content rating** questionnaire (no violence etc.; expect "Everyone").
- **Target audience:** adults/inspectors, **not children**, so the Families policy does not apply.
- **App access (production only; not needed for the proof of concept):** the app is locked behind an access code, so reviewers cannot use it. Play requires working test credentials for restricted apps: give a **separate reviewer access code**, and revoke it afterward. **This is the awkward part**: the server has one shared code (`SLIDESCAN_TOKEN`), so a reviewer code means either sharing that one or adding a second code to `server.py` (a server change not made yet).
- **Permissions declaration:** CAMERA only. No foreground-service declaration unless F2 adds a recording service (Android 14+ camera service type needs its own declaration).
- **Ads:** none. **Government app / financial / health:** no.
- **Developer verification:** Google is rolling out identity verification for apps installed on certified devices (global in 2027 per the earlier wiki research); Play-distributed apps are registered through the Console, so this is covered by having the account. Re-check the rollout page.

## 3. Release path
| Step | Track | Needs | Gate |
|---|---|---|---|
| 1 | Internal testing | the `.aab`, a tester email list | installs from Play in minutes; Phase F5 test |
| 2 | Closed testing | 12 testers opted in, 14 continuous days (personal account) | then **Apply for production** in the Console |
| 3 | Production | Google review (secondary sources: days, up to about a week) | live listing |
Rejected production application restarts the closed-test clock on one secondary source's word (single vendor article), so recruit 15+ testers to stay above 12 if one drops out. Updates after that go internal, then production, no 12-tester wait.

## 4. Security checklist before anyone else installs it
**The detailed version, with threats, findings, fixes and verification steps, is [SECURITY.md](SECURITY.md).** This is the short list.
(CLAUDE.md "Security check"; first read of 2026-12-09, no tool run on the compiled app because none exists yet.)
- [x] HTTPS only: `SlideScanApi` refuses `http://`; Android also blocks cleartext by default for modern targets.
- [x] Access code only in `flutter_secure_storage` (Android Keystore-backed), never in source or the APK; never printed in errors.
- [x] No audio, location or storage permission requested.
- [ ] The server's lockout (5 wrong codes per address per 10 min) covers brute force; a **shared code** means one leaked phone leaks the service. Per-tester codes would need a `server.py` change.
- [ ] Android backup: `flutter_secure_storage` data is excluded from auto-backup by default in its recent versions (from memory); set `android:allowBackup="false"` to be sure, since recordings may show children.
- [ ] Recordings stay in app-private storage and are deleted after a successful upload (not built; F3).
- [ ] Run `flutter build apk --release` and check with APK Analyzer that no string of the code or server secret is inside; run a dependency audit (`flutter pub outdated`).
- [ ] Re-run the Security check on the real F2/F3 code.

## 5. Not verified
No Play Console account exists; none of section 2's form wording was seen today; nothing was built, signed or uploaded; Flutter is not installed on this PC.
