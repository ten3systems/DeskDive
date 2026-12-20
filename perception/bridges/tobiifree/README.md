# tobiifree bridge (GPL-3.0-or-later)

Relays gaze from [tobiifree](https://github.com/Aetherall/tobiifree) (Tobii 4C / ET5,
no Talon, no Tobii binaries) to ddperc over local UDP. This directory is a separate
program under GPL-3.0-or-later because it links the GPL tobiifree SDK; ddperc only
reads the UDP datagrams, so the rest of the tree keeps its MIT/Apache licence.

Prerequisite: the tobiifree SDK imports `usb` from its own folder, so install it in
the tobiifree clone once: `cd ~/Projects/prototypes/tobiifree && npm install usb`.
The bridge is an `.mts` file so tsx runs it as an ES module (top-level await).

```sh
# Talon must be closed: only one program can hold the tracker.
TOBIIFREE_DIR=~/Projects/prototypes/tobiifree npx tsx ddperc-tobiifree.mts --stats
# other terminal
ddperc --gaze tobiifree --preview
```

Flags: `--area w,h,ox,oy,z` (mm, bottom-left origin, tracker-relative; default
`1084,305,-542,10,0`: Dave's ultrawide, two EDID halves of 542x305 mm, tracker centred
under it; the 10 mm vertical offset is a guess). An optional sixth value is the panel
tilt in degrees (top edge leaning away), sent as explicit corners: the wide-test fit is
`--area 1084,305,-542,64,130,17` (tl/tr at y=356, z=219), untested with a person yet,
`--calibration <file>` (re-applies a saved personal calibration blob with calApply after the
display area, on every start; personal data, keep it outside the repo), `--port 47811`, `--flip-y` (if gaze moves up when you look down), `--stats`
(frames and eye-valid percentage every 2 s).

Datagram: `{"x":0..1,"y":0..1,"valid":true,"vl":0,"vr":0}`, or `{"valid":false,...}` when
no eye is found (validity 4, or gaze (-1,-1)).

Measured on TURBO (tracker on a stand, `--area 1084,305,-542,64,130,17`, calibrated): one eye
found on all 21 targets, both eyes 81%+. Error: 8 mm median within 325 mm of centre, 74 mm
median at the 499 mm edges (outward overshoot). A software correction on the ddperc side
(`ddperc --gaze-correction`) brings the edges to about 17 mm in leave-one-out tests from that one run.
