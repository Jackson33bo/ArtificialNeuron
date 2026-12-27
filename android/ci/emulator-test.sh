#!/usr/bin/env bash
# Install the built APK on a running emulator, disable networking and test it.
set -euo pipefail
apks="$1"
mkdir -p report

adb shell svc wifi disable
adb shell svc data disable
adb shell getprop ro.build.version.release | tee report/android-version.txt
adb shell getprop ro.product.cpu.abilist | tee report/abis.txt

adb install "$apks/ArtificialNeuron-debug.apk"
adb install "$apks/app-debug-androidTest.apk"
adb shell am instrument -w \
  io.github.jackson33bo.artificialneuron.test/androidx.test.runner.AndroidJUnitRunner \
  | tee report/instrumentation.txt
# "am instrument" exits with 0 even when tests fail, so check its report.
grep -Eq "^OK \([0-9]+ tests?\)" report/instrumentation.txt

adb shell am start -W -n io.github.jackson33bo.artificialneuron/.MainActivity
sleep 8
adb shell pidof io.github.jackson33bo.artificialneuron
adb exec-out screencap -p > report/screenshot.png
echo "::notice::Android $(tr -d '\r' < report/android-version.txt), ABIs $(tr -d '\r' < report/abis.txt), networking disabled, instrumentation: $(grep -E '^OK' report/instrumentation.txt | tr -d '\r')"
adb logcat -d -s python.stdout python.stderr AndroidRuntime > report/logcat.txt
