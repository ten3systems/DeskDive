# tobiifree bridge (GPL-3.0-or-later)

Relays gaze from [tobiifree](https://github.com/Aetherall/tobiifree) (Tobii 4C / ET5,
no Talon, no Tobii binaries) to ddperc over local UDP. This directory is a separate
program under GPL-3.0-or-later because it links the GPL tobiifree SDK; ddperc only
reads the UDP datagrams, so the rest of the tree keeps its MIT/Apache licence.

```sh
# Talon must be closed: only one program can hold the tracker.
TOBIIFREE_DIR=~/Projects/prototypes/tobiifree npx tsx ddperc-tobiifree.ts --stats
# other terminal
ddperc --gaze tobiifree --preview
```

Flags: `--area w,h,ox,oy,z` (mm, bottom-left origin, tracker-relative; default
`542,305,-271,10,0`, a 24.5" 16:9 panel with the tracker 10 mm below it, the 10 mm is a guess),
`--port 47811`, `--flip-y` (if gaze moves up when you look down), `--stats`
(frames and eye-valid percentage every 2 s).

Datagram: `{"x":0..1,"y":0..1,"valid":true,"vl":0,"vr":0}`, or `{"valid":false,...}` when
no eye is found (validity 4, or gaze (-1,-1)).

Open: accuracy and calibration are not measured yet; eye detection was 79% both-eyes
in one 25 s run and 15% in a later 10 s run.
