#!/usr/bin/env bash
# Is the Tobii 4C visible to Linux, and is anything driving it?
# The 4C's IR illuminators stay dark until a tracking engine (tobiiusbservice +
# a Stream Engine client) subscribes to gaze, so dark LEDs alone do NOT mean
# the device is dead. This script checks the layers below that.
set -u
echo "== USB enumeration (Tobii vendor id 2104) =="
if lsusb -d 2104: ; then
  dev=$(lsusb -d 2104: | head -1 | awk '{print $2"/"$4}' | tr -d :)
  echo "-- device node permissions"
  ls -l "/dev/bus/usb/${dev}" 2>/dev/null || true
  echo "-- descriptor summary"
  lsusb -v -d 2104: 2>/dev/null | grep -E 'idProduct|iProduct|iSerial|MaxPower|bcdUSB' | head
else
  echo "NOT ENUMERATED. Try another port (USB 2/3 on the board, not a hub or front panel), another cable,"
  echo "and watch: sudo dmesg -w   while re-plugging."
fi
echo
echo "== recent kernel messages =="
(dmesg 2>/dev/null || sudo -n dmesg 2>/dev/null) | grep -iE 'tobii|2104|usb .*(disconnect|over-current|cannot|error)' | tail -15 || echo "(need sudo for dmesg)"
echo
echo "== Tobii engine on this machine =="
for b in tobiiusbserviced tobiiusbservice; do command -v "$b" && echo "found $b"; done
pgrep -l tobiiusb || echo "no tobiiusb* process running"
ldconfig -p 2>/dev/null | grep -i tobii || echo "no libtobii_stream_engine in ldconfig"
systemctl list-unit-files 2>/dev/null | grep -i tobii || true
echo
echo "== Talon (ships its own Tobii driver on Linux) =="
if [ -x "$HOME/talon/run.sh" ] || [ -d "$HOME/talon" ]; then
  echo "Talon install: $HOME/talon"
  pgrep -l talon || echo "Talon not running (start it to light the tracker)"
  log="$HOME/.talon/talon.log"
  [ -f "$log" ] && { echo "-- last Tobii lines in $log"; grep -iE 'tobii|eye ?track' "$log" | tail -5; }
  echo "Gaze source: copy perception/talon/ddperc_gaze.py to ~/.talon/user/ and run: ddperc --gaze talon"
else
  echo "no ~/talon"
fi
echo
echo "== udev rules =="
grep -ril 2104 /etc/udev/rules.d /lib/udev/rules.d 2>/dev/null || echo "no udev rule mentions 2104 (non-root access will fail)"
