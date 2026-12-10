import { test } from "node:test";
import assert from "node:assert/strict";
import {
  CFG, MESSAGES, evaluate, Debouncer, HoldTimer, selectFrames, poseFromMatrix, boxFromLandmarks,
  LOOSE, LOOSE_MESSAGES, evaluateLoose, foregroundFaces, BACKGROUND_RATIO, hairlinePath,
} from "../static/js/guidance.js";

const face = (cx, cy, w, pose = { yaw: 0, pitch: 0, roll: 0 }) =>
  ({ box: { x1: cx - w / 2, x2: cx + w / 2, y1: cy - w / 2, y2: cy + w / 2 }, pose });
const ok = { brightness: 120, sharpness: 200 };

test("priority: no face, multi", () => {
  assert.equal(evaluate({ faces: [], ...ok }).code, "NO_FACE");
  assert.equal(evaluate({ faces: [face(.5, .45, .4), face(.2, .2, .3)], ...ok }).code, "MULTI");
});

test("mirror: face on raw-left appears on screen-right -> MOVE_LEFT", () => {
  assert.equal(evaluate({ faces: [face(.3, .45, .4)], ...ok }).code, "MOVE_LEFT");
  assert.equal(evaluate({ faces: [face(.3, .45, .4)], ...ok }, CFG, false).code, "MOVE_RIGHT");
});

test("vertical offset", () => {
  assert.equal(evaluate({ faces: [face(.5, .65, .4)], ...ok }).code, "MOVE_UP");
  assert.equal(evaluate({ faces: [face(.5, .25, .4)], ...ok }).code, "MOVE_DOWN");
});

test("distance then pose then light then blur", () => {
  assert.equal(evaluate({ faces: [face(.5, .45, .2)], ...ok }).code, "FAR");
  assert.equal(evaluate({ faces: [face(.5, .45, .5)], ...ok }).code, "NEAR");
  assert.equal(evaluate({ faces: [face(.5, .45, .4, { yaw: 25, pitch: 0, roll: 0 })], ...ok }).code, "POSE");
  assert.equal(evaluate({ faces: [face(.5, .45, .4, { yaw: 0, pitch: 0, roll: 12 })], ...ok }).code, "POSE");
  assert.equal(evaluate({ faces: [face(.5, .45, .4)], brightness: 40, sharpness: 200 }).code, "DARK");
  assert.equal(evaluate({ faces: [face(.5, .45, .4)], brightness: 230, sharpness: 200 }).code, "BRIGHT");
  assert.equal(evaluate({ faces: [face(.5, .45, .4)], brightness: 120, sharpness: 10 }).code, "BLUR");
  assert.equal(evaluate({ faces: [face(.5, .45, .4)], ...ok }).code, "OK");
  assert.equal(evaluate({ faces: [face(.5, .45, .4)], brightness: null, sharpness: null }).code, "OK");
});

test("every code has a message", () => {
  for (const c of ["NO_FACE", "MULTI", "MOVE_LEFT", "MOVE_RIGHT", "MOVE_UP", "MOVE_DOWN", "FAR", "NEAR",
                   "POSE", "DARK", "BRIGHT", "BLUR", "OK"]) assert.ok(MESSAGES[c], c);
});

test("debouncer holds new code 400ms", () => {
  const d = new Debouncer(400);
  assert.equal(d.update("FAR", 0), "FAR");
  assert.equal(d.update("OK", 100), "FAR");
  assert.equal(d.update("OK", 500), "OK");
});

test("debouncer resets candidate when code flickers", () => {
  const d = new Debouncer(400);
  d.update("FAR", 0);
  d.update("OK", 100);
  d.update("FAR", 200);
  assert.equal(d.update("OK", 450), "FAR");
});

test("hold timer resets", () => {
  const h = new HoldTimer(1000);
  h.update(true, 0); assert.equal(h.update(true, 500), 0.5);
  assert.equal(h.update(false, 600), 0); assert.equal(h.update(true, 700), 0);
  assert.equal(h.update(true, 2000), 1);
});

test("selectFrames spaced", () => {
  const c = [...Array(20).keys()].map(i => ({ idx: i, score: i === 10 || i === 11 ? 100 : i }));
  const r = selectFrames(c, 5, 4).map(x => x.idx);
  assert.equal(r.length, 5); assert.ok(r.includes(10) && !r.includes(11));
  for (let i = 1; i < r.length; i++) assert.ok(r[i] - r[i - 1] >= 4);
});

test("poseFromMatrix identity is zero", () => {
  const p = poseFromMatrix([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
  assert.ok(Math.abs(p.yaw) < 1e-9 && Math.abs(p.pitch) < 1e-9 && Math.abs(p.roll) < 1e-9);
});

test("poseFromMatrix yaw 30deg", () => {
  const a = 30 * Math.PI / 180, c = Math.cos(a), s = Math.sin(a);
  // rotation around Y, column-major: col0=(c,0,-s), col1=(0,1,0), col2=(s,0,c)
  const p = poseFromMatrix([c, 0, -s, 0, 0, 1, 0, 0, s, 0, c, 0, 0, 0, 0, 1]);
  assert.ok(Math.abs(Math.abs(p.yaw) - 30) < 1e-6 && Math.abs(p.pitch) < 1e-6 && Math.abs(p.roll) < 1e-6);
});

test("boxFromLandmarks", () => {
  assert.deepEqual(boxFromLandmarks([{ x: .2, y: .3 }, { x: .6, y: .1 }, { x: .4, y: .7 }]),
                   { x1: .2, y1: .1, x2: .6, y2: .7 });
});

test("loose: off-centre and moderate turn are OK", () => {
  assert.equal(evaluateLoose({ faces: [face(.2, .3, .2, { yaw: 25, pitch: 20, roll: 20 })], ...ok }).code, "OK");
});

test("loose: priorities", () => {
  assert.equal(evaluateLoose({ faces: [], ...ok }).code, "NO_FACE");
  assert.equal(evaluateLoose({ faces: [face(.5, .5, .3), face(.2, .2, .25)], ...ok }).code, "MULTI");
  assert.equal(evaluateLoose({ faces: [face(.05, .5, .2)], ...ok }).code, "EDGE");
  assert.equal(evaluateLoose({ faces: [face(.5, .5, .05)], ...ok }).code, "FAR");
  assert.equal(evaluateLoose({ faces: [face(.5, .5, .3, { yaw: 35, pitch: 0, roll: 0 })], ...ok }).code, "POSE");
  assert.equal(evaluateLoose({ faces: [face(.5, .5, .3)], brightness: 40, sharpness: 200 }).code, "DARK");
  assert.equal(evaluateLoose({ faces: [face(.5, .5, .3)], brightness: 230, sharpness: 200 }).code, "BRIGHT");
  assert.equal(evaluateLoose({ faces: [face(.5, .5, .3)], brightness: 120, sharpness: 20 }).code, "BLUR");
});

test("loose: every code has a message; multi copy", () => {
  for (const c of ["NO_FACE", "MULTI", "EDGE", "FAR", "POSE", "DARK", "BRIGHT", "BLUR", "OK"]) assert.ok(LOOSE_MESSAGES[c]);
  assert.equal(LOOSE_MESSAGES.MULTI, "Có nhiều hơn một khuôn mặt — chỉ để một người trong khung");
  assert.equal(LOOSE.minWidth, 0.07);
});

test("strict evaluate unchanged for the same off-centre face", () => {
  assert.notEqual(evaluate({ faces: [face(.2, .3, .2)], ...ok }).code, "OK");
});

test("loose: seated ~1.5 m away (face ≈ 8% of frame width) is OK", () => {
  assert.equal(evaluateLoose({ faces: [face(.5, .5, .08)], ...ok }).code, "OK");
  assert.equal(evaluateLoose({ faces: [face(.5, .5, .06)], ...ok }).code, "FAR");
});

test("loose: much smaller background face is ignored; comparable second face is MULTI", () => {
  const me = face(.5, .5, .24), behind = face(.85, .45, .09), beside = face(.15, .5, .2);
  assert.equal(evaluateLoose({ faces: [behind, me], ...ok }).code, "OK");
  assert.equal(evaluateLoose({ faces: [me, beside], ...ok }).code, "MULTI");
  assert.deepEqual(foregroundFaces([behind, me]), [me]);
  assert.equal(foregroundFaces([me, beside]).length, 2);
  assert.equal(LOOSE.backgroundRatio, 0.6);
});

test("enroll: background person is ignored, centred main face still OK; same-size neighbour is MULTI", () => {
  const me = face(.5, .45, .36), behind = face(.15, .5, .12), beside = face(.2, .45, .3);
  assert.equal(evaluate({ faces: [behind, me], ...ok }).code, "OK");
  assert.equal(evaluate({ faces: [me, beside], ...ok }).code, "MULTI");
  assert.equal(BACKGROUND_RATIO, 0.6);
  assert.equal(LOOSE.backgroundRatio, BACKGROUND_RATIO);
});

test("hairline zigzag: V teeth inside the upper part of the oval", () => {
  const W = 640, H = 480;
  const pts = hairlinePath(W, H);
  const cx = CFG.oval.cx * W, cy = CFG.oval.cy * H, rx = CFG.oval.w * W / 2, ry = rx * 1.3;
  assert.ok(pts.length >= 9 && pts.length % 2 === 1);           // bắt đầu và kết thúc ở đỉnh
  for (const [x, y] of pts) {
    assert.ok(y > cy - ry && y < cy, `y=${y} phải ở nửa trên oval`);
    assert.ok(((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 < 1, `(${x},${y}) phải nằm trong oval`);
  }
  for (let i = 1; i < pts.length; i++) {                         // răng chữ V: lên xuống xen kẽ
    assert.ok(pts[i][0] > pts[i - 1][0]);
    assert.ok(i % 2 === 1 ? pts[i][1] > pts[i - 1][1] : pts[i][1] < pts[i - 1][1]);
  }
  const mid = (pts[0][0] + pts.at(-1)[0]) / 2;
  assert.ok(Math.abs(mid - cx) < 1);                              // canh giữa oval
});
