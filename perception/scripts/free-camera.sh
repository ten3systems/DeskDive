#!/usr/bin/env bash
# Make sure the webcam is free. Only a ddperc whose launcher is gone (left over from a
# crashed run) is stopped. A running session, or any other program, is named, and this exits 1.
dev=${1:-/dev/video0}
[ -e "$dev" ] || { echo "No webcam at $dev. Is it plugged in?"; exit 1; }
name() { ps -o comm= -p "$1" 2>/dev/null; }
orphan() {
  [ "$(name "$1")" = ddperc ] || return 1
  local parent; parent=$(ps -o ppid= -p "$1" | tr -d ' ')
  [ "$parent" = 1 ] || [ "$(name "$parent")" = systemd ]
}
for pid in $(fuser "$dev" 2>/dev/null); do
  orphan "$pid" && echo "Stopping a ddperc left over from an earlier run." && kill "$pid"
done
for _ in $(seq 50); do
  held=$(fuser "$dev" 2>/dev/null) || exit 0
  for pid in $held; do orphan "$pid" && { sleep 0.1; continue 2; }; done
  break
done
for pid in $(fuser "$dev" 2>/dev/null); do
  if [ "$(name "$pid")" = ddperc ]; then
    echo "It's already running in another terminal ($(ps -o tty= -p "$pid" | tr -d ' ')). Press Ctrl-C there first."
  else
    echo "The webcam is in use by $(name "$pid") (process $pid). Close it and try again."
  fi
  busy=1
done
exit ${busy:-0}
