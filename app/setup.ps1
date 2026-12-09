# One-time: turns this folder into a full Flutter Android project, then lays our native code and settings on top.
# Run from the app folder:  powershell -ExecutionPolicy Bypass -File .\setup.ps1
# Safe to re-run. Needs Flutter on PATH (https://docs.flutter.dev/install/manual) and Android Studio's SDK.
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
if (-not (Get-Command flutter -ErrorAction SilentlyContinue)) { throw 'flutter not found on PATH. Install it first (see README.md, Step 1).' }

# applicationId is permanent once uploaded to Play. Change --org BEFORE the first upload if you want a different one.
flutter create --org app --project-name slidescan --platforms=android .

# our Kotlin on top of the generated files
Copy-Item -Recurse -Force .\android_overlay\* .\android\

# minSdk 30 (Android 11: zoom-ratio API, wireless debugging), targetSdk 36 (Play requires 36 for new apps and updates)
$g = Get-ChildItem .\android\app -Filter 'build.gradle*' | Select-Object -First 1
$t = Get-Content $g.FullName -Raw
$n = $t -replace 'minSdk(Version)?\s*=\s*flutter\.minSdkVersion', 'minSdk = 30' -replace 'targetSdk(Version)?\s*=\s*flutter\.targetSdkVersion', 'targetSdk = 36'
if ($n -eq $t) { Write-Warning "Did not find the minSdk/targetSdk lines in $($g.Name): set minSdk 30 and targetSdk 36 by hand." } else { Set-Content $g.FullName $n -NoNewline }

# permissions: internet to upload, camera to film. No audio, location or storage: SlideScan needs none.
$mf = '.\android\app\src\main\AndroidManifest.xml'
$x = Get-Content $mf -Raw
if ($x -notmatch 'android.permission.CAMERA') {
  $perm = "<uses-permission android:name=`"android.permission.INTERNET`"/>`n    <uses-permission android:name=`"android.permission.CAMERA`"/>`n    <application"
  Set-Content $mf ($x -replace '<application', $perm) -NoNewline
}

# no backup (recordings may show children; SECURITY.md A1) and no cleartext traffic (A4)
$x = Get-Content $mf -Raw
if ($x -notmatch 'allowBackup') {
  Set-Content $mf ($x -replace '<application', '<application android:allowBackup="false" android:usesCleartextTraffic="false"') -NoNewline
}
flutter pub get
Write-Host "Done. Next: flutter analyze; flutter test; flutter run (phone plugged in, USB debugging on)."
