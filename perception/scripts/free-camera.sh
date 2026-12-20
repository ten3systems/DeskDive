#!/usr/bin/env bash
# Make sure the webcam is free. A ddperc left over from an earlier run is stopped;
# anything else holding the camera is named, and this exits 1.
dev=${1:-/dev/video0}
[ -e "$dev" ] || { echo "No webcam at $dev. Is it plugged in?"; exit 1; }
ours() { tr '\0' ' ' <"/proc/$1/cmdline" | grep -q 'bin/ddperc '; }
for pid in $(fuser "$dev" 2>/dev/null); do
  ours "$pid" && echo "Stopping an earlier ddperc that still had the webcam." && kill -INT "$pid"
done
for _ in $(seq 50); do
  held=$(fuser "$dev" 2>/dev/null) || exit 0
  # only wait while one of ours is still shutting down
  for pid in $held; do ours "$pid" && { sleep 0.1; continue 2; }; done
  break
done
for pid in $(fuser "$dev" 2>/dev/null); do
  echo "The webcam is in use by $(cat "/proc/$pid/comm" 2>/dev/null) (process $pid). Close it and try again."; busy=1
done
exit ${busy:-0}
