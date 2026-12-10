// Camera + MediaPipe Face Landmarker + gom frame. Dùng chung cho Đăng ký (mode "enroll": oval, hướng dẫn chặt)
// và Nhận diện (mode "identify": kiểm tra lỏng, không oval, khung quanh từng mặt).
import { FilesetResolver, FaceLandmarker } from "/vendor/tasks-vision/vision_bundle.mjs";
import {
  CFG, MESSAGES, evaluate, Debouncer, HoldTimer, selectFrames, poseFromMatrix, boxFromLandmarks,
  LOOSE, LOOSE_MESSAGES, evaluateLoose, foregroundFaces, hairlinePath,
} from "./guidance.js";

const PROC_INTERVAL_MS = 1000 / 15; // xử lý tối đa ~15 fps
const CROP_W = 128; // crop mặt để đo độ sáng / độ nét

let landmarkerPromise = null;

async function createLandmarker() {
  const fileset = await FilesetResolver.forVisionTasks("/vendor/tasks-vision/wasm");
  const base = {
    runningMode: "VIDEO",
    numFaces: 4, // đủ để thấy cả người phía sau (nhận diện bỏ qua mặt nền nhỏ)
    outputFacialTransformationMatrixes: true,
  };
  for (const delegate of ["GPU", "CPU"]) {
    try {
      const lm = await FaceLandmarker.createFromOptions(fileset, {
        ...base, baseOptions: { modelAssetPath: "/vendor/face_landmarker.task", delegate },
      });
      console.info(`FaceLandmarker: delegate ${delegate}`);
      return lm;
    } catch (e) {
      console.warn(`FaceLandmarker ${delegate} lỗi`, e);
    }
  }
  throw new Error("Không khởi tạo được MediaPipe Face Landmarker");
}

/** Độ sáng trung bình và phương sai Laplacian 3×3 trên ảnh xám. */
function measure(imgData) {
  const { data, width: w, height: h } = imgData;
  const g = new Float32Array(w * h);
  let sum = 0;
  for (let i = 0, j = 0; i < data.length; i += 4, j++) {
    const v = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
    g[j] = v; sum += v;
  }
  let n = 0, s1 = 0, s2 = 0;
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const k = y * w + x;
      const lap = g[k - w] + g[k + w] + g[k - 1] + g[k + 1] - 4 * g[k];
      s1 += lap; s2 += lap * lap; n++;
    }
  }
  const mean = s1 / Math.max(n, 1);
  return { brightness: sum / (w * h), sharpness: s2 / Math.max(n, 1) - mean * mean };
}

export class FaceCapture {
  constructor(videoEl, overlayCanvas, { onGuide, onFrames, onFaces, mode = "enroll" }) {
    this.mode = mode;
    this.onFaces = onFaces || (() => {});
    this.video = videoEl;
    this.overlay = overlayCanvas;
    this.onGuide = onGuide || (() => {});
    this.onFrames = onFrames || (() => {});
    this.cropCanvas = document.createElement("canvas");
    this.cropCtx = this.cropCanvas.getContext("2d", { willReadFrequently: true });
    this.state = "idle"; // idle | guide (enroll) | settle (identify) | collect | encode
    this.raf = null;
    this.stream = null;
  }

  async init() {
    if (!landmarkerPromise) landmarkerPromise = createLandmarker();
    this.landmarker = await landmarkerPromise;
    if (!this.stream) {
      this.stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 640, height: 480, facingMode: "user" }, audio: false,
      });
      this.video.srcObject = this.stream;
      this.video.muted = true;
      this.video.playsInline = true;
      await this.video.play();
      // Khớp tỉ lệ khung chứa với khung hình thật để toạ độ oval (chuẩn hoá theo video) đúng với hình hiển thị.
      if (this.video.videoWidth && this.video.parentElement) {
        this.video.parentElement.style.aspectRatio = `${this.video.videoWidth} / ${this.video.videoHeight}`;
      }
    }
  }

  start() {
    this.debouncer = new Debouncer(CFG.debounceMs);
    this.hold = new HoldTimer(CFG.holdMs);
    this.procIdx = 0;
    this.lastProc = 0;
    this.lastLog = 0;
    this.lastVideoTime = -1;
    this.cands = [];
    this.settleStart = null;
    this.loseSince = null;
    this.state = this.mode === "identify" ? "settle" : "guide";
    if (!this.raf) this.raf = requestAnimationFrame(t => this._loop(t));
  }

  stop() {
    this.state = "idle";
    if (this.raf) cancelAnimationFrame(this.raf);
    this.raf = null;
    this._clearOverlay();
  }

  /** Tắt hẳn camera (khi rời trang / đóng khung quét). */
  close() {
    this.stop();
    if (this.stream) this.stream.getTracks().forEach(t => t.stop());
    this.stream = null;
    this.video.srcObject = null;
  }

  _loop(now) {
    this.raf = requestAnimationFrame(t => this._loop(t));
    if (this.state !== "guide" && this.state !== "settle" && this.state !== "collect") return;
    if (now - this.lastProc < PROC_INTERVAL_MS) return;
    if (this.video.readyState < 2 || this.video.currentTime === this.lastVideoTime) return;
    this.lastProc = now;
    this.lastVideoTime = this.video.currentTime;
    this._process(now);
  }

  _process(now) {
    const res = this.landmarker.detectForVideo(this.video, now);
    const mats = res.facialTransformationMatrixes || [];
    const faces = (res.faceLandmarks || []).map((lms, i) => ({
      box: boxFromLandmarks(lms),
      pose: mats[i] ? poseFromMatrix(mats[i].data) : null,
    }));
    let brightness = null, sharpness = null;
    if (this.mode === "identify") {
      const fg = foregroundFaces(faces);
      if (fg.length === 1) ({ brightness, sharpness } = this._measureFace(fg[0].box));
      this._processLoose(now, fg, faces.length - fg.length, brightness, sharpness);
      return;
    }
    const fg = foregroundFaces(faces); // bỏ người phía sau; evaluate cũng lọc như vậy
    if (fg.length === 1) ({ brightness, sharpness } = this._measureFace(fg[0].box));
    const code = evaluate({ faces, brightness, sharpness }).code;
    const shown = this.debouncer.update(code, now);
    const idx = this.procIdx++;

    if (now - this.lastLog > 1000 && fg.length === 1) {
      this.lastLog = now;
      const p = fg[0].pose || {};
      console.debug(`[capture] code=${code} brightness=${brightness?.toFixed(0)} sharpness=${sharpness?.toFixed(0)} ` +
        `yaw=${p.yaw?.toFixed(1)} pitch=${p.pitch?.toFixed(1)} roll=${p.roll?.toFixed(1)}`);
    }

    if (this.state === "guide") {
      if (shown === "OK" && this.hold.start === null) console.debug(`[capture] t=${now.toFixed(0)} OK → hold start`);
      const progress = this.hold.update(shown === "OK" && code === "OK", now);
      this._draw(shown === "OK", progress);
      this.onGuide(shown, MESSAGES[shown], progress);
      if (progress >= 1) {
        console.debug(`[capture] t=${now.toFixed(0)} hold done → collect`);
        this.state = "collect";
        this.collectStart = now;
        this.cands = [];
      }
      return;
    }

    // state === "collect"
    if (shown !== "OK") { // mất trạng thái OK → huỷ, quay lại hướng dẫn
      this.hold.reset();
      this.cands = [];
      this.state = "guide";
      this._draw(false, 0);
      this.onGuide(shown, MESSAGES[shown], 0);
      return;
    }
    if (code === "OK") {
      const pose = fg[0].pose || { yaw: 0, pitch: 0 };
      const score = sharpness * (1 - (Math.abs(pose.yaw) + Math.abs(pose.pitch)) / 90);
      this.cands.push({ idx, score, canvas: this._grabFrame() });
    }
    this._draw(true, 1);
    this.onGuide("OK", "Đang chụp…", 1);
    if (now - this.collectStart >= CFG.collectMs) this._finish();
  }

  /** Chế độ nhận diện: settle (mặt hợp lệ liên tục settleMs) → collect (collectMs) → gửi. Nhiều mặt → huỷ ngay. */
  /** faces: chỉ mặt tiền cảnh (đã bỏ mặt nền), lớn nhất trước; nBackground: số mặt nền đã bỏ (để log). */
  _processLoose(now, faces, nBackground, brightness, sharpness) {
    const code = evaluateLoose({ faces, brightness, sharpness }).code;
    const idx = this.procIdx++;
    if (nBackground && now - this.lastLog > 1000) {
      this.lastLog = now;
      console.debug(`[capture] bỏ qua ${nBackground} mặt nền`);
    }
    this.onFaces(faces.length);
    if (this.state === "idle") return; // onFaces có thể đã kết thúc phiên
    this._drawBoxes(faces, code);
    this.onGuide(code, LOOSE_MESSAGES[code]);

    if (this.state === "settle") {
      if (code !== "OK") { this.settleStart = null; return; }
      if (this.settleStart === null) this.settleStart = now;
      if (now - this.settleStart >= LOOSE.settleMs) {
        this.state = "collect";
        this.collectStart = now;
        this.cands = [];
        this.loseSince = null;
      }
      return;
    }

    // state === "collect"
    if (code !== "OK") {
      if (this.loseSince === null) this.loseSince = now;
      if (code === "MULTI" || now - this.loseSince > LOOSE.loseMs) {
        console.debug(`[capture] collect aborted: ${code}`);
        this.cands = [];
        this.settleStart = null;
        this.state = "settle";
      }
      return;
    }
    this.loseSince = null;
    const pose = faces[0].pose || { yaw: 0, pitch: 0 };
    const score = sharpness * (1 - (Math.abs(pose.yaw) + Math.abs(pose.pitch)) / 90);
    this.cands.push({ idx, score, canvas: this._grabFrame() });
    if (now - this.collectStart >= LOOSE.collectMs) this._finish();
  }

  async _finish() {
    this.state = "encode";
    const [n, gap] = this.mode === "identify" ? [LOOSE.nFrames, LOOSE.minGap] : [CFG.nFrames, CFG.minGap];
    const chosen = selectFrames(this.cands, n, gap);
    console.debug(`[capture] collect done: ${this.procIdx} frames processed, ${this.cands.length} candidates, ` +
      `chosen idx=${chosen.map(c => c.idx).join(",")}`);
    this.cands = [];
    if (chosen.length === 0) { this.start(); return; }
    const blobs = await Promise.all(chosen.map(c => new Promise(resolve =>
      c.canvas.toBlob(resolve, "image/jpeg", 0.9))));
    this.stop();
    this.onFrames(blobs.filter(Boolean));
  }

  /** Chụp khung hình gốc (không lật, không cắt). */
  _grabFrame() {
    const c = document.createElement("canvas");
    c.width = this.video.videoWidth;
    c.height = this.video.videoHeight;
    c.getContext("2d").drawImage(this.video, 0, 0, c.width, c.height);
    return c;
  }

  _measureFace(box) {
    const vw = this.video.videoWidth, vh = this.video.videoHeight;
    const x = Math.max(0, box.x1 * vw), y = Math.max(0, box.y1 * vh);
    const w = Math.min(vw - x, (box.x2 - box.x1) * vw), h = Math.min(vh - y, (box.y2 - box.y1) * vh);
    if (w < 8 || h < 8) return { brightness: null, sharpness: null };
    const ch = Math.max(8, Math.round(CROP_W * h / w));
    this.cropCanvas.width = CROP_W;
    this.cropCanvas.height = ch;
    this.cropCtx.drawImage(this.video, x, y, w, h, 0, 0, CROP_W, ch);
    return measure(this.cropCtx.getImageData(0, 0, CROP_W, ch));
  }

  _clearOverlay() {
    const c = this.overlay;
    c.getContext("2d").clearRect(0, 0, c.width, c.height);
  }

  /** Khung quanh từng mặt (đã lật như video): xanh khi một mặt hợp lệ, đỏ trong mọi trường hợp khác. */
  _drawBoxes(faces, code) {
    const c = this.overlay;
    const W = c.clientWidth, H = c.clientHeight;
    if (c.width !== W || c.height !== H) { c.width = W; c.height = H; }
    const ctx = c.getContext("2d");
    ctx.clearRect(0, 0, W, H);
    ctx.lineWidth = 3;
    ctx.strokeStyle = code === "OK" ? "#22c55e" : "#ef4444";
    for (const { box } of faces) {
      ctx.strokeRect((1 - box.x2) * W, box.y1 * H, (box.x2 - box.x1) * W, (box.y2 - box.y1) * H);
    }
  }

  _draw(isOk, progress) {
    const c = this.overlay;
    const W = c.clientWidth, H = c.clientHeight;
    if (c.width !== W || c.height !== H) { c.width = W; c.height = H; }
    const ctx = c.getContext("2d");
    ctx.clearRect(0, 0, W, H);
    const cx = CFG.oval.cx * W, cy = CFG.oval.cy * H;
    const rx = CFG.oval.w * W / 2, ry = rx * CFG.oval.aspect;
    // làm tối vùng ngoài oval
    ctx.save();
    ctx.fillStyle = "rgba(0,0,0,0.45)";
    ctx.beginPath();
    ctx.rect(0, 0, W, H);
    ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2, true);
    ctx.fill("evenodd");
    ctx.restore();
    ctx.lineWidth = 4;
    ctx.strokeStyle = isOk ? "#22c55e" : "#ef4444";
    ctx.beginPath();
    ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
    ctx.stroke();
    // vạch răng cưa chữ V: đặt chân tóc lên đây
    ctx.lineWidth = 3;
    ctx.lineJoin = "round";
    ctx.beginPath();
    hairlinePath(W, H).forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
    ctx.stroke();
    if (progress > 0) {
      ctx.lineWidth = 8;
      ctx.strokeStyle = "#22c55e";
      ctx.beginPath();
      ctx.ellipse(cx, cy, rx + 10, ry + 10, 0, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * progress);
      ctx.stroke();
    }
  }
}
