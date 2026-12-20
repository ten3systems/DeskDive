// SPDX-License-Identifier: GPL-3.0-or-later
//
// ddperc-tobiifree: relay Tobii gaze from tobiifree to the ddperc sidecar.
//
// A separate program on purpose: tobiifree is GPL-3.0, ddperc/DeskDive are
// MIT OR Apache-2.0. The only interface between them is local UDP datagrams:
//   {"x": 0..1, "y": 0..1, "valid": true|false, "vl": n, "vr": n}
// sent to 127.0.0.1:<port> (default 47811), one per tracker frame (~89 Hz).
//
// Run (tracker must not be held by another program):
//   TOBIIFREE_DIR=~/Projects/prototypes/tobiifree npx tsx ddperc-tobiifree.mts \
//     [--area 1084,305,-542,10,0[,tiltDeg]] [--calibration calibration.bin]
//     [--port 47811] [--flip-y] [--stats]
//
// ddperc can ask it to recalibrate, over the same UDP link and with the same token:
//   {"cmd": "cal_start" | "cal_point" (x, y) | "cal_finish" | "cal_abort"}, answered
//   {"cal": cmd, "ok": bool, "err"?}. cal_finish saves the new calibration where
//   --calibration points (default ~/.config/ddperc/calibration-tobii4c.bin), keeping the
//   previous one as .bak; cal_abort puts back the calibration from before cal_start.
//
// --area is the display area in mm, tracker-relative: w,h,ox,oy,z where
// (ox,oy) is the bottom-left corner, plus an optional tilt in degrees (sent
// as explicit corners via setDisplayAreaCorners). It is set on EVERY start, because the
// tracker otherwise keeps a tiny default area and finds no eyes. The readback
// right after setting is stale until a reconnect, so we don't verify it here.
import { randomBytes } from 'node:crypto';
import dgram from 'node:dgram';
import { closeSync, constants, copyFileSync, existsSync, lstatSync, openSync, readFileSync, renameSync, writeFileSync, writeSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

type Vec2 = { x: number; y: number };
type GazeSample = { validity_L?: number; validity_R?: number; gaze_point_2d_norm?: Vec2 };
type DisplayRect = { w: number; h: number; ox: number; oy: number; z: number };

function arg(name: string, def?: string): string | undefined {
  const i = process.argv.indexOf(`--${name}`);
  return i >= 0 ? process.argv[i + 1] : def;
}
const flag = (name: string) => process.argv.includes(`--${name}`);

const port = Number(arg('port', '47811'));
const [w, h, ox, oy, z, tiltDeg = 0] = (arg('area', '1084,305,-542,10,0') as string).split(',').map(Number);
const area: DisplayRect = { w, h, ox, oy, z };

// Optional 6th --area value: panel tilt in degrees, positive = top edge leans
// away from the user. The bottom edge stays at (ox..ox+w, oy, z); the top edge
// is h mm further along the tilted panel: +h*cos(t) in y, +h*sin(t) in z.
type Vec3 = { x: number; y: number; z: number };
function tiltedCorners(r: DisplayRect, deg: number): { tl: Vec3; tr: Vec3; bl: Vec3 } {
  const t = (deg * Math.PI) / 180;
  const topY = r.oy + r.h * Math.cos(t);
  const topZ = r.z + r.h * Math.sin(t);
  return {
    tl: { x: r.ox, y: topY, z: topZ },
    tr: { x: r.ox + r.w, y: topY, z: topZ },
    bl: { x: r.ox, y: r.oy, z: r.z },
  };
}
const corners = tiltDeg ? tiltedCorners(area, tiltDeg) : undefined;
const flipY = flag('flip-y');
const calibrationPath = arg('calibration')?.replace(/^~/, os.homedir());
const calibrationOut = calibrationPath ?? path.join(os.homedir(), '.config/ddperc/calibration-tobii4c.bin');
const showStats = flag('stats');
const dir = (process.env.TOBIIFREE_DIR ?? '~/Projects/prototypes/tobiifree').replace(/^~/, os.homedir());

const { Tobii } = await import(pathToFileURL(path.join(dir, 'sdk/src/index.ts')).href);

// Shared secret with ddperc (read or created 0600 in the runtime dir, whichever
// side starts first): ddperc drops datagrams without it, so other local
// processes can't steer the menu by faking gaze.
function gazeToken(): string {
  const base = process.env.XDG_RUNTIME_DIR || `/tmp/ddperc-${process.getuid!()}`;
  const file = path.join(base, 'ddperc-gaze.token');
  try {
    const fd = openSync(file, constants.O_WRONLY | constants.O_CREAT | constants.O_EXCL | constants.O_NOFOLLOW, 0o600);
    const token = randomBytes(16).toString('hex');
    writeSync(fd, token + '\n');
    closeSync(fd);
    return token;
  } catch (e: any) {
    if (e?.code !== 'EEXIST') throw e;
    const st = lstatSync(file);
    if (st.uid !== process.getuid!() || (st.mode & 0o077) !== 0) throw new Error(`${file} must be yours and 0600`);
    return readFileSync(file, 'utf8').trim();
  }
}
const k = gazeToken();
const sock = dgram.createSocket('udp4');
const send = (m: object) => sock.send(JSON.stringify({ ...m, k }), port, '127.0.0.1');

const tracker = await Tobii.fromUsb({ requestTimeoutMs: 5000 });
if (corners) await tracker.setDisplayAreaCorners(corners);
else await tracker.setDisplayArea(area);
const fmt = (v: Vec3) => `(${v.x.toFixed(0)},${v.y.toFixed(0)},${v.z.toFixed(0)})`;
const desc = corners ? `corners tl${fmt(corners.tl)} tr${fmt(corners.tr)} bl${fmt(corners.bl)} (tilt ${tiltDeg}°)` : JSON.stringify(area);
// Re-apply a saved personal calibration on every start, after the display
// area (the blob is calibrated against it). Personal data: keep it out of git.
if (calibrationPath) {
  const blob = new Uint8Array(await readFile(calibrationPath));
  await tracker.calApply(blob);
  console.error(`tobiifree: calibration applied from ${calibrationPath} (${blob.byteLength} bytes)`);
}
console.error(`tobiifree: display area set ${desc}; relaying to udp 127.0.0.1:${port}${flipY ? ' (y flipped)' : ''}`);

let frames = 0, bothValid = 0, anyValid = 0;
const unsub = tracker.subscribeToGaze((s: GazeSample) => {
  frames++;
  const vl = s.validity_L ?? 4, vr = s.validity_R ?? 4;
  const g = s.gaze_point_2d_norm;
  const ok = g !== undefined && (vl === 0 || vr === 0) && !(g.x === -1 && g.y === -1);
  if (vl === 0 && vr === 0) bothValid++;
  if (ok) anyValid++;
  if (!ok) return void send({ valid: false, vl, vr });
  send({ x: g!.x, y: flipY ? 1 - g!.y : g!.y, valid: true, vl, vr });
});

const timer = showStats
  ? setInterval(() => {
      if (frames) console.error(`${frames} frames/2s, any eye valid ${Math.round((100 * anyValid) / frames)}%, both ${Math.round((100 * bothValid) / frames)}%`);
      frames = bothValid = anyValid = 0;
    }, 2000)
  : undefined;

// Calibration asked for by ddperc. Only datagrams with the token count, as for gaze.
let before: Uint8Array | undefined;
sock.on('message', async (data, from) => {
  let c: any;
  try { c = JSON.parse(String(data)); } catch { return; }
  if (!c || c.k !== k || typeof c.cmd !== 'string' || from.address !== '127.0.0.1') return;
  const answer = (m: object) => sock.send(JSON.stringify({ cal: c.cmd, k, ...m }), from.port, from.address);
  try {
    if (c.cmd === 'cal_start') {
      before = await tracker.calRetrieve();
      await tracker.startCalibration();
    } else if (c.cmd === 'cal_point') {
      const x = Number(c.x), y = Number(c.y);
      if (!(x >= 0 && x <= 1 && y >= 0 && y <= 1)) throw new Error('point off the screen');
      await tracker.addCalibrationPoint(x, y);
    } else if (c.cmd === 'cal_finish') {
      const blob = await tracker.finishCalibration();
      if (existsSync(calibrationOut)) copyFileSync(calibrationOut, calibrationOut + '.bak');
      writeFileSync(calibrationOut + '.new', blob, { mode: 0o600 });
      renameSync(calibrationOut + '.new', calibrationOut);
      console.error(`tobiifree: new calibration saved to ${calibrationOut} (${blob.byteLength} bytes)`);
    } else if (c.cmd === 'cal_abort') {
      if (before) await tracker.calApply(before);
    } else return;
    answer({ ok: true });
  } catch (e) {
    answer({ ok: false, err: String(e).slice(0, 200) });
  }
});

let closing = false;
async function shutdown() {
  if (closing) return;
  closing = true;
  if (timer) clearInterval(timer);
  unsub();
  try { await tracker.close(); } catch { /* already gone */ }
  sock.close();
  process.exit(0);
}
process.on('SIGINT', shutdown);
process.on('SIGTERM', shutdown);
