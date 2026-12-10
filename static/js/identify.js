import { FaceCapture } from "./capture.js";
import * as api from "./api.js";
import { esc, fmt, nav, renderFrames } from "./ui.js";
import { verdict } from "./verdict.js";
import { SESSION, newSession, onResult, onTick, outcomeMessage } from "./session.js";

nav("identify.html");

const $ = id => document.getElementById(id);
const MAX_RECENT = 20;
let capture = null;
let session = null;
let last = null; // {resp, blobs} của lần gửi gần nhất
let retryTimer = null;
const recent = [];

async function init() {
  const health = await api.getHealth();
  $("thr").value = health.threshold;
  $("thr-val").textContent = Number(health.threshold).toFixed(2);
}

$("thr").addEventListener("input", () => {
  $("thr-val").textContent = Number($("thr").value).toFixed(2);
  if (session?.outcome) renderResult();
});

$("start").addEventListener("click", async () => {
  $("placeholder").classList.add("hidden");
  $("capture-area").classList.remove("hidden");
  await startSession();
});

$("again").addEventListener("click", startSession);

$("close").addEventListener("click", () => {
  clearTimeout(retryTimer);
  capture?.close();
  session = null;
  $("start").disabled = false;
  $("multi").classList.add("hidden");
  $("capture-area").classList.add("hidden");
  $("placeholder").classList.remove("hidden");
});

async function startSession() {
  clearTimeout(retryTimer);
  $("start").disabled = true;
  $("again").classList.add("hidden");
  $("result").innerHTML = "";
  $("multi").classList.add("hidden");
  $("guide").textContent = "Đang mở camera…";
  last = null;
  try {
    if (!capture) {
      capture = new FaceCapture($("video"), $("overlay"), { mode: "identify", onGuide, onFrames, onFaces });
    }
    await capture.init();
  } catch (e) {
    $("guide").innerHTML = `<span class="error">Không mở được camera / MediaPipe: ${esc(e.message)}</span>`;
    $("again").classList.remove("hidden");
    $("start").disabled = false;
    return;
  }
  session = newSession(performance.now());
  capture.start();
}

function attemptLabel() {
  return session && session.attempts > 0 ? ` (lần ${session.attempts + 1})` : "";
}

function onGuide(code, message) {
  if (!session || session.outcome) return;
  $("guide").textContent = message + (code === "OK" ? attemptLabel() : "");
}

function onFaces(n) {
  if (!session || session.outcome) return;
  $("multi").classList.toggle("hidden", n < 2);
  session = onTick(session, performance.now(), n);
  if (session.outcome) finish();
}

async function onFrames(blobs) {
  if (!session || session.outcome) return;
  const id = session.id;
  const current = () => session && session.id === id && !session.outcome; // phiên này còn chạy?
  $("guide").textContent = "Đang xử lý…" + attemptLabel();
  let resp;
  try {
    resp = await api.identify(blobs);
  } catch (e) {
    if (current()) finish(e.message);
    return;
  }
  if (!current()) return; // đã tắt camera hoặc bắt đầu phiên mới trong lúc chờ
  last = { resp, blobs };
  session = onResult(session, resp, performance.now(), id);
  if (session.outcome) { finish(); return; }
  if (resp.status === "rejected") $("guide").textContent = `${resp.message} — thử lại…`;
  retryTimer = setTimeout(() => { if (session && !session.outcome) capture.start(); }, SESSION.retryDelayMs);
}

/** Kết thúc phiên: tắt camera, hiện kết quả, ghi vào danh sách gần đây. errorMessage: lỗi mạng/server. */
function finish(errorMessage = null) {
  clearTimeout(retryTimer);
  capture.close();
  $("multi").classList.add("hidden");
  const o = session.outcome;
  const text = errorMessage ?? outcomeMessage(o);
  $("guide").textContent = "";
  recent.unshift({ time: new Date(), text, ok: o?.kind === "identified", attempts: session.attempts,
                   score: o?.resp?.top5?.[0]?.score });
  recent.length = Math.min(recent.length, MAX_RECENT);
  if (errorMessage) session = { ...session, outcome: { kind: "error", message: errorMessage } };
  renderResult();
  renderRecent();
  $("again").classList.remove("hidden");
  $("start").disabled = false;
}

function renderResult() {
  const o = session.outcome;
  if (o.kind === "error") {
    $("result").innerHTML = `<p class="verdict bad">${esc(o.message)}</p>`;
    return;
  }
  const head = o.kind === "identified"
    ? `<p class="verdict ok" style="font-size:2rem">${esc(o.name ?? `#${o.personId}`)}</p>`
    : `<p class="verdict bad">${esc(outcomeMessage(o))}</p>`;
  const meta = `<p class="muted">Số lần gửi ảnh: <b>${session.attempts}</b></p>`;
  if (!last) { $("result").innerHTML = head + meta; return; }
  const { resp, blobs } = last;
  let detail = "";
  if (resp.status === "scored") {
    const thr = Number($("thr").value);
    const v = verdict(resp.top5, null, thr);
    detail = `<p class="muted">Ngưỡng server: ${fmt(resp.threshold, 2)} · Norm: ${fmt(resp.query_norm, 1)} ·
        Theo ngưỡng hiển thị ${thr.toFixed(2)}: ${v.matchedId != null ? `<b>${esc(v.matchedName)}</b>` : "không nhận ra"}</p>
      <details><summary>Top 5 (lần gửi cuối)</summary><table><thead><tr><th>#</th><th>Tên</th><th>Điểm cosine</th></tr></thead><tbody>${
        resp.top5.length ? resp.top5.map((t, i) => `<tr><td>${i + 1}</td><td>${esc(t.name ?? `#${t.person_id}`)}</td><td>${fmt(t.score)}</td></tr>`).join("")
        : '<tr><td colspan="3" class="muted">Chưa có template nào</td></tr>'}</tbody></table></details>`;
  } else {
    detail = `<p class="muted">Lần gửi cuối bị từ chối: ${esc(resp.message)}</p>`;
  }
  $("result").innerHTML = `${head}${meta}${detail}
    <h3 style="font-size:1rem">Các frame của lần gửi cuối</h3><div id="frames"></div>`;
  renderFrames($("frames"), resp.frames, blobs);
}

function renderRecent() {
  $("session").innerHTML = `<table><tbody>${recent.map(r => `<tr>
    <td>${esc(r.time.toLocaleTimeString("vi-VN"))}</td>
    <td class="${r.ok ? "ok" : "bad"}"><b>${esc(r.text)}</b></td>
    <td class="muted">${r.attempts} lần${r.score != null ? ` · ${fmt(r.score)}` : ""}</td></tr>`).join("")}</tbody></table>`;
}

init().catch(e => { $("placeholder").innerHTML = `<span class="error">${esc(e.message)}</span>`; });
