// SPDX-License-Identifier: GPL-3.0-or-later
//
// ddperc-tobiifree: relay Tobii gaze from tobiifree to the ddperc sidecar.
//
// A separate program on purpose: tobiifree is GPL-3.0, ddperc/DeskDive are
// MIT OR Apache-2.0. The only interface between them is local UDP datagrams:
//   {"x": 0..1, "y": 0..1, "valid": true|false, "vl": n, "vr": n}
// sent to 127.0.0.1:<port> (default 47811), one per tracker frame (~89 Hz).
//
// Run (tracker must not be held by Talon or another program):
//   TOBIIFREE_DIR=~/Projects/prototypes/tobiifree npx tsx ddperc-tobiifree.mts \
//     [--area 1084,305,-542,10,0] [--port 47811] [--flip-y] [--stats]
//
// --area is the display area in mm, tracker-relative: w,h,ox,oy,z where
// (ox,oy) is the bottom-left corner. It is set on EVERY start, because the
// tracker otherwise keeps a tiny default area and finds no eyes. The readback
// right after setting is stale until a reconnect, so we don't verify it here.
import dgram from 'node:dgram';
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
const [w, h, ox, oy, z] = (arg('area', '1084,305,-542,10,0') as string).split(',').map(Number);
const area: DisplayRect = { w, h, ox, oy, z };
const flipY = flag('flip-y');
const showStats = flag('stats');
const dir = (process.env.TOBIIFREE_DIR ?? '~/Projects/prototypes/tobiifree').replace(/^~/, os.homedir());

const { Tobii } = await import(pathToFileURL(path.join(dir, 'sdk/src/index.ts')).href);

const sock = dgram.createSocket('udp4');
const send = (m: object) => sock.send(JSON.stringify(m), port, '127.0.0.1');

const tracker = await Tobii.fromUsb({ requestTimeoutMs: 5000 });
await tracker.setDisplayArea(area);
console.error(`tobiifree: display area set ${JSON.stringify(area)}; relaying to udp 127.0.0.1:${port}${flipY ? ' (y flipped)' : ''}`);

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
