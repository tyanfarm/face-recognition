// Logic hướng dẫn đặt khuôn mặt — thuần, không đụng DOM (test bằng `node --test`).

/** Mặt hẹp hơn tỉ lệ này × mặt lớn nhất = người phía sau, bỏ qua (cả đăng ký và nhận diện; khớp server). */
export const BACKGROUND_RATIO = 0.6;

export const CFG = {
  oval: { cx: 0.5, cy: 0.45, w: 0.45, aspect: 1.3 }, // toạ độ chuẩn hoá theo khung hình (đã mirror); aspect = cao/rộng
  // Vạch răng cưa chỉ chỗ đặt chân tóc: đỉnh hộp landmark (≈ chân tóc) khi mặt rộng targetRatio × oval, ở giữa oval.
  hairline: { targetRatio: 0.85, faceAspect: 1.25, span: 0.6, teeth: 5, depth: 0.06 },
  maxOffset: 0.08,
  minRatio: 0.70,
  maxRatio: 1.05,
  maxYaw: 15,
  maxPitch: 15,
  maxRoll: 10,
  minBrightness: 70,
  maxBrightness: 200,
  minSharpness: 60, // giá trị khởi điểm: phương sai Laplacian trên crop mặt rộng 128 px
  debounceMs: 400,
  holdMs: 1000,
  collectMs: 1500,
  nFrames: 5,
  minGap: 4,
};

export const MESSAGES = {
  NO_FACE: "Đưa khuôn mặt vào khung",
  MULTI: "Chỉ một người trong khung",
  MOVE_LEFT: "Dịch sang trái",
  MOVE_RIGHT: "Dịch sang phải",
  MOVE_UP: "Dịch lên trên",
  MOVE_DOWN: "Dịch xuống dưới",
  FAR: "Đưa mặt lại gần hơn",
  NEAR: "Lùi ra xa một chút",
  POSE: "Nhìn thẳng vào camera",
  DARK: "Thiếu sáng, hãy ra chỗ sáng hơn",
  BRIGHT: "Quá sáng",
  BLUR: "Giữ yên",
  OK: "Giữ nguyên…",
};

const DEG = 180 / Math.PI;

/** Ma trận 4×4 column-major (facialTransformationMatrixes của MediaPipe) → góc đầu (độ). */
export function poseFromMatrix(m) {
  return {
    yaw: Math.atan2(-m[8], Math.hypot(m[9], m[10])) * DEG,
    pitch: Math.atan2(m[9], m[10]) * DEG,
    roll: Math.atan2(m[4], m[0]) * DEG,
  };
}

/** Landmark chuẩn hoá 0–1 → bbox {x1,y1,x2,y2}. */
export function boxFromLandmarks(lms) {
  let x1 = Infinity, y1 = Infinity, x2 = -Infinity, y2 = -Infinity;
  for (const p of lms) {
    if (p.x < x1) x1 = p.x;
    if (p.x > x2) x2 = p.x;
    if (p.y < y1) y1 = p.y;
    if (p.y > y2) y2 = p.y;
  }
  return { x1, y1, x2, y2 };
}

/**
 * Đánh giá một khung hình, trả mã hướng dẫn ưu tiên cao nhất.
 * mirror=true: video hiển thị dạng gương, nên lật trục x trước khi so với oval
 * để "trái/phải" khớp với hình người dùng nhìn thấy.
 */
export function evaluate({ faces: all, brightness, sharpness }, cfg = CFG, mirror = true) {
  const faces = foregroundFaces(all);
  if (faces.length === 0) return { code: "NO_FACE" };
  if (faces.length > 1) return { code: "MULTI" };
  const { box, pose } = faces[0];
  const x1 = mirror ? 1 - box.x2 : box.x1;
  const x2 = mirror ? 1 - box.x1 : box.x2;
  const dx = (x1 + x2) / 2 - cfg.oval.cx;
  const dy = (box.y1 + box.y2) / 2 - cfg.oval.cy;
  if (Math.abs(dx) > cfg.maxOffset || Math.abs(dy) > cfg.maxOffset) {
    if (Math.abs(dx) >= Math.abs(dy)) return { code: dx > 0 ? "MOVE_LEFT" : "MOVE_RIGHT" };
    return { code: dy > 0 ? "MOVE_UP" : "MOVE_DOWN" };
  }
  const ratio = (x2 - x1) / cfg.oval.w;
  if (ratio < cfg.minRatio) return { code: "FAR" };
  if (ratio > cfg.maxRatio) return { code: "NEAR" };
  if (pose && (Math.abs(pose.yaw) > cfg.maxYaw || Math.abs(pose.pitch) > cfg.maxPitch ||
               Math.abs(pose.roll) > cfg.maxRoll)) return { code: "POSE" };
  if (brightness != null && brightness < cfg.minBrightness) return { code: "DARK" };
  if (brightness != null && brightness > cfg.maxBrightness) return { code: "BRIGHT" };
  if (sharpness != null && sharpness < cfg.minSharpness) return { code: "BLUR" };
  return { code: "OK" };
}

/**
 * Điểm [x, y] (pixel canvas) của vạch răng cưa chữ V chỉ chỗ đặt chân tóc, nằm trong nửa trên oval.
 * Đặt chân tóc lên vạch → mặt vừa cỡ và đúng độ cao.
 */
export function hairlinePath(W, H, cfg = CFG) {
  const { oval, hairline: h } = cfg;
  const ovalW = oval.w * W, cx = oval.cx * W, cy = oval.cy * H;
  const faceW = h.targetRatio * ovalW;
  const y0 = cy - 0.5 * h.faceAspect * faceW;
  const span = h.span * faceW, depth = h.depth * faceW, n = 2 * h.teeth;
  return Array.from({ length: n + 1 }, (_, i) => [cx - span / 2 + (i * span) / n, i % 2 ? y0 + depth : y0]);
}

/** Chỉ đổi mã hiển thị khi mã mới giữ liên tục ≥ ms (mã đầu tiên hiện ngay). */
export class Debouncer {
  constructor(ms) { this.ms = ms; this.shown = null; this.cand = null; this.since = 0; }
  update(code, now) {
    if (this.shown === null || code === this.shown) {
      this.shown = code;
      this.cand = null;
      return this.shown;
    }
    if (code !== this.cand) { this.cand = code; this.since = now; }
    if (now - this.since >= this.ms) { this.shown = code; this.cand = null; }
    return this.shown;
  }
  reset() { this.shown = null; this.cand = null; }
}

/** Tiến độ 0..1 của thời gian đạt OK liên tục; mất OK → về 0. */
export class HoldTimer {
  constructor(ms) { this.ms = ms; this.start = null; }
  update(isOk, now) {
    if (!isOk) { this.start = null; return 0; }
    if (this.start === null) this.start = now;
    return Math.min(1, (now - this.start) / this.ms);
  }
  reset() { this.start = null; }
}

/** Chọn tối đa k ứng viên điểm cao nhất, cách nhau ≥ minGap (theo idx); trả về theo idx tăng. */
export function selectFrames(cands, k, minGap) {
  const chosen = [];
  for (const c of [...cands].sort((a, b) => b.score - a.score)) {
    if (chosen.length >= k) break;
    if (chosen.every(s => Math.abs(s.idx - c.idx) >= minGap)) chosen.push(c);
  }
  return chosen.sort((a, b) => a.idx - b.idx);
}

// ---------- Chế độ nhận diện: kiểm tra lỏng, không oval, không yêu cầu căn vị trí ----------

export const LOOSE = {
  backgroundRatio: BACKGROUND_RATIO,
  minWidth: 0.07, // bề rộng mặt / bề rộng khung hình (~45 px ở 640 px, ngồi tới ~1.5 m; server chặn ở 40 px)
  maxYaw: 30,
  maxPitch: 25,
  maxRoll: 25,
  minBrightness: 50,
  maxBrightness: 220,
  minSharpness: 30,
  settleMs: 300,
  collectMs: 1000,
  loseMs: 300,
  nFrames: 5,
  minGap: 4,
};

export const LOOSE_MESSAGES = {
  NO_FACE: "Không thấy khuôn mặt",
  MULTI: "Có nhiều hơn một khuôn mặt — chỉ để một người trong khung",
  EDGE: "Khuôn mặt bị khuất mép khung",
  FAR: "Ngồi gần camera hơn một chút",
  POSE: "Hãy nhìn về phía camera",
  DARK: MESSAGES.DARK,
  BRIGHT: MESSAGES.BRIGHT,
  BLUR: MESSAGES.BLUR,
  OK: "Đang nhận diện…",
};

/** Bỏ các mặt nền (hẹp hơn backgroundRatio × mặt lớn nhất); trả về theo bề rộng giảm dần. */
export function foregroundFaces(faces, ratio = BACKGROUND_RATIO) {
  if (!faces || faces.length === 0) return [];
  const w = f => f.box.x2 - f.box.x1;
  const widest = Math.max(...faces.map(w));
  return faces.filter(f => w(f) >= ratio * widest).sort((a, b) => w(b) - w(a));
}

/** Đánh giá lỏng cho nhận diện: mặt ở đâu trong khung cũng được, miễn đủ lớn, đủ thẳng, đủ sáng, đủ nét. */
export function evaluateLoose({ faces: all, brightness, sharpness }, cfg = LOOSE) {
  const faces = foregroundFaces(all, cfg.backgroundRatio);
  if (faces.length === 0) return { code: "NO_FACE" };
  if (faces.length > 1) return { code: "MULTI" };
  const { box, pose } = faces[0];
  if (box.x1 < 0 || box.y1 < 0 || box.x2 > 1 || box.y2 > 1) return { code: "EDGE" };
  if (box.x2 - box.x1 < cfg.minWidth) return { code: "FAR" };
  if (pose && (Math.abs(pose.yaw) > cfg.maxYaw || Math.abs(pose.pitch) > cfg.maxPitch ||
               Math.abs(pose.roll) > cfg.maxRoll)) return { code: "POSE" };
  if (brightness != null && brightness < cfg.minBrightness) return { code: "DARK" };
  if (brightness != null && brightness > cfg.maxBrightness) return { code: "BRIGHT" };
  if (sharpness != null && sharpness < cfg.minSharpness) return { code: "BLUR" };
  return { code: "OK" };
}
