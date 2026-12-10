import { FaceCapture } from "./capture.js";
import * as api from "./api.js";
import { esc, fmt, nav, renderFrames } from "./ui.js";
import { verdict } from "./verdict.js";

nav("identify.html");

const $ = id => document.getElementById(id);
const STRANGER = "stranger";
let capture = null;
let last = null; // {resp, blobs, label}
const session = { n: 0, correct: 0, rejected: 0 };

function currentLabel() {
  const v = $("label").value;
  return v === STRANGER ? null : Number(v);
}

function labelName(label) {
  if (label == null) return "Người lạ";
  return $("label").querySelector(`option[value="${label}"]`)?.textContent ?? `#${label}`;
}

async function init() {
  const [health, persons] = await Promise.all([api.getHealth(), api.getPersons()]);
  $("thr").value = health.threshold;
  $("thr-val").textContent = Number(health.threshold).toFixed(2);
  const enrolled = persons.filter(p => p.enrolled);
  $("label").innerHTML = '<option value="">— chọn —</option>' +
    enrolled.map(p => `<option value="${p.id}">${esc(p.name)}</option>`).join("") +
    `<option value="${STRANGER}">Người lạ</option>`;
  if (!enrolled.length) $("placeholder").textContent = "Chưa có ai đăng ký — hãy đăng ký ở trang Đăng ký trước (vẫn có thể test \"Người lạ\").";
}

$("label").addEventListener("change", () => { $("start").disabled = $("label").value === ""; });

$("thr").addEventListener("input", () => {
  $("thr-val").textContent = Number($("thr").value).toFixed(2);
  if (last) renderResult();
});

$("start").addEventListener("click", async () => {
  $("placeholder").classList.add("hidden");
  $("capture-area").classList.remove("hidden");
  $("guide").textContent = "Đang mở camera…";
  try {
    if (!capture) {
      capture = new FaceCapture($("video"), $("overlay"), {
        onGuide: (code, message) => { $("guide").textContent = message; },
        onFrames,
      });
    }
    await capture.init();
    scan();
  } catch (e) {
    $("guide").innerHTML = `<span class="error">Không mở được camera / MediaPipe: ${esc(e.message)}</span>`;
  }
});

function scan() {
  $("again").classList.add("hidden");
  $("result").innerHTML = "";
  last = null;
  capture.start();
}

async function onFrames(blobs) {
  const label = currentLabel();
  $("guide").textContent = "Đang xử lý…";
  try {
    const resp = await api.identify(blobs, label);
    last = { resp, blobs, label };
    session.n++;
    if (resp.status === "rejected") session.rejected++;
    $("guide").textContent = resp.status === "rejected" ? resp.message : "Xong";
    renderResult();
    if (resp.status === "scored" && verdict(resp.top5, label, resp.threshold).correct) session.correct++;
    renderSession();
  } catch (e) {
    $("guide").innerHTML = `<span class="error">${esc(e.message)}</span>`;
  }
  $("again").classList.remove("hidden");
}

function renderResult() {
  const { resp, blobs, label } = last;
  const thr = Number($("thr").value);
  const frames = '<h3 style="font-size:1rem">Các frame đã gửi</h3><div id="frames"></div>';
  if (resp.status === "rejected") {
    $("result").innerHTML = `<p class="verdict bad">Không lấy được mẫu: ${esc(resp.message)}</p>
      <p class="muted">Lần quét đã được ghi log (tính vào FTA). Nhãn: ${esc(labelName(label))}</p>${frames}`;
  } else {
    const v = verdict(resp.top5, label, thr);
    $("result").innerHTML = `
      <p class="verdict">${v.matchedId != null ? `Nhận là <b>${esc(v.matchedName)}</b>` : "Không nhận ra"}
        <span class="badge ${v.correct ? "ok" : "bad"}" style="font-size:1rem;vertical-align:middle">${v.correct ? "ĐÚNG" : "SAI"}</span></p>
      <p class="muted">Nhãn thật: <b>${esc(labelName(label))}</b> · Ngưỡng hiển thị: ${thr.toFixed(2)}
        (server lúc quét: ${fmt(resp.threshold, 2)}) · Norm query: ${fmt(resp.query_norm, 1)}</p>
      <table><thead><tr><th>#</th><th>Tên</th><th>Điểm cosine</th></tr></thead><tbody>${
        resp.top5.length ? resp.top5.map((t, i) => `<tr class="${t.person_id === label ? "ok" : ""}">
          <td>${i + 1}</td><td>${esc(t.name ?? `#${t.person_id}`)}</td><td>${fmt(t.score)}</td></tr>`).join("")
        : '<tr><td colspan="3" class="muted">Chưa có template nào</td></tr>'}</tbody></table>${frames}`;
  }
  renderFrames($("frames"), resp.frames, blobs);
}

function renderSession() {
  const scored = session.n - session.rejected;
  $("session").innerHTML = `Số lần quét: <b>${session.n}</b> · Bị từ chối: <b>${session.rejected}</b><br>
    Đúng (theo ngưỡng server): <b>${session.correct}/${scored}</b>
    <br><a href="/stats.html">Xem thống kê đầy đủ →</a>`;
}

$("again").addEventListener("click", scan);
$("close").addEventListener("click", () => {
  capture?.close();
  $("capture-area").classList.add("hidden");
  $("placeholder").classList.remove("hidden");
});

init().catch(e => { $("placeholder").innerHTML = `<span class="error">${esc(e.message)}</span>`; });
