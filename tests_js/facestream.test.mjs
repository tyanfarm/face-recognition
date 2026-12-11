import { test } from "node:test";
import assert from "node:assert/strict";
import { frameSize, mirrorBox, ovalGeometry } from "../static/js/facestream.js";

const round6 = a => a.map(v => Math.round(v * 1e6) / 1e6);

test("frameSize keeps aspect, never upscales", () => {
  assert.deepEqual(frameSize(1280, 720, 640), { w: 640, h: 360 });
  assert.deepEqual(frameSize(480, 640, 320), { w: 240, h: 320 });
  assert.deepEqual(frameSize(320, 240, 640), { w: 320, h: 240 });
});

test("mirrorBox", () => assert.deepEqual(round6(mirrorBox([0.1, 0.2, 0.3, 0.4])), [0.7, 0.2, 0.9, 0.4]));

test("ovalGeometry uses pixel aspect", () => {
  const g = ovalGeometry({ cx: 0.5, cy: 0.45, w: 0.45, aspect: 1.3 }, 480, 640);
  assert.deepEqual({ cx: g.cx, cy: g.cy, rx: g.rx, ry: Math.round(g.ry * 1e6) / 1e6 }, { cx: 240, cy: 288, rx: 108, ry: 140.4 });
});
