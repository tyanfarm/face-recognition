// Thin WS client for /faces/stream (spec §9.1): camera → JPEG frames → server; shows guide text and draws
// the oval (enroll) or the mirrored face box (search). All decisions are made by the server.

import { getKey, wsProtocols } from "./auth.js";

/** Downscale only, keep the camera's aspect ratio. */
export function frameSize(vw, vh, longSide) {
  const s = Math.min(1, longSide / Math.max(vw, vh));
  return { w: Math.round(vw * s), h: Math.round(vh * s) };
}

/** Box on the raw (unmirrored) frame → box on the mirrored preview. */
export const mirrorBox = ([x1, y1, x2, y2]) => [1 - x2, y1, 1 - x1, y2];

/** Oval in canvas pixels; the vertical radius is rx·aspect in pixels, for landscape and portrait alike. */
export function ovalGeometry(t, W, H) {
  const rx = (t.w * W) / 2;
  return { cx: t.cx * W, cy: t.cy * H, rx, ry: rx * t.aspect };
}

const GREEN = "#22c55e", RED = "#ef4444";

function drawOval(overlay, target, ok, progress) {
  const W = (overlay.width = overlay.clientWidth), H = (overlay.height = overlay.clientHeight);
  const ctx = overlay.getContext("2d");
  const { cx, cy, rx, ry } = ovalGeometry(target, W, H);
  ctx.fillStyle = "rgba(0,0,0,0.45)";
  ctx.beginPath(); ctx.rect(0, 0, W, H); ctx.ellipse(cx, cy, rx, ry, 0, 0, 2 * Math.PI, true); ctx.fill("evenodd");
  ctx.lineWidth = 4; ctx.strokeStyle = ok ? GREEN : RED;
  ctx.beginPath(); ctx.ellipse(cx, cy, rx, ry, 0, 0, 2 * Math.PI); ctx.stroke();
  if (progress > 0) {
    ctx.lineWidth = 8; ctx.strokeStyle = GREEN;
    ctx.beginPath(); ctx.ellipse(cx, cy, rx + 10, ry + 10, 0, -Math.PI / 2, -Math.PI / 2 + 2 * Math.PI * progress); ctx.stroke();
  }
}

function drawBox(overlay, box, ok) {
  const W = (overlay.width = overlay.clientWidth), H = (overlay.height = overlay.clientHeight);
  const ctx = overlay.getContext("2d");
  ctx.clearRect(0, 0, W, H);
  if (!box) return;
  const [x1, y1, x2, y2] = mirrorBox(box);
  ctx.lineWidth = 3; ctx.strokeStyle = ok ? GREEN : RED;
  ctx.strokeRect(x1 * W, y1 * H, (x2 - x1) * W, (y2 - y1) * H);
}

/**
 * Open the camera and a /faces/stream connection. Calls onResult(msg) or onError({code, message}) once.
 * query: e.g. "mode=search&top_k=5". The API key goes in the subprotocol (browsers cannot set WS headers).
 */
export async function openStream({ video, overlay, hintEl, query, onResult, onError }) {
  const media = await navigator.mediaDevices.getUserMedia({
    video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" }, audio: false,
  });
  video.srcObject = media;
  await video.play();
  if (video.videoWidth) video.parentElement.style.aspectRatio = `${video.videoWidth} / ${video.videoHeight}`;

  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  let ws;
  try {
    ws = new WebSocket(`${proto}//${location.host}/faces/stream?${query}&hints=true`, wsProtocols(getKey()));
  } catch (e) {                   // vd. key không hợp lệ làm subprotocol: tắt camera trước khi báo lỗi
    media.getTracks().forEach(t => t.stop());
    video.srcObject = null;
    throw e;
  }
  ws.binaryType = "arraybuffer";
  const canvas = document.createElement("canvas");
  let longSide = 640, quality = 0.85, waiting = false, target = null, finished = false, lastSent = 0;

  const stop = () => {
    clearInterval(timer);
    media.getTracks().forEach(t => t.stop());
    video.srcObject = null;
    overlay.getContext("2d").clearRect(0, 0, overlay.width, overlay.height);
  };
  const finish = (cb, arg) => {
    if (finished) return;
    finished = true;
    stop();
    cb(arg);
  };

  ws.onmessage = e => {
    const m = JSON.parse(e.data);
    if (m.resolution) ({ long_side: longSide, quality } = m.resolution);
    if (m.message) hintEl.textContent = m.message;
    if (m.type === "ready") target = m.target || null;
    if (m.type === "guide") {
      if (target) drawOval(overlay, target, m.code === "OK", m.progress || 0);
      else drawBox(overlay, m.box, m.code === "OK");
    }
    if (m.type === "processing") hintEl.textContent = "Đang xử lý…";
    if (m.type === "result") finish(onResult, m);
    if (m.type === "error") finish(onError, m);
    waiting = false;
  };
  ws.onclose = ev => finish(onError, { code: `CLOSED_${ev.code}`, message: "Mất kết nối tới server" });

  const timer = setInterval(() => {
    const vw = video.videoWidth, vh = video.videoHeight, now = performance.now();
    if (waiting || !vw || ws.readyState !== WebSocket.OPEN || now - lastSent < 150) return;
    const { w, h } = frameSize(vw, vh, longSide);
    canvas.width = w; canvas.height = h;
    canvas.getContext("2d").drawImage(video, 0, 0, w, h);   // raw frame, not mirrored
    waiting = true; lastSent = now;
    canvas.toBlob(b => (b && ws.readyState === WebSocket.OPEN ? ws.send(b) : (waiting = false)), "image/jpeg", quality);
  }, 50);

  return {
    close() {
      finished = true;
      stop();
      if (ws.readyState <= WebSocket.OPEN) ws.close();
    },
  };
}
