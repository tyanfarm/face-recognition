import * as api from "./api.js";
import { requireLogin } from "./auth.js";
import { openStream } from "./facestream.js";
import { esc, fmt, nav } from "./ui.js";
import { verdict } from "./verdict.js";

nav("identify.html");
await requireLogin();      // không có key → form đăng nhập, phần dưới không chạy

const $ = id => document.getElementById(id);
const MAX_RECENT = 20;
let stream = null;
let last = null; // last result or error message
const recent = [];

async function init() {
  await api.getFaces();          // gọi có auth: key sai → 401 → về form đăng nhập (WS bị từ chối chỉ thấy close 1006)
  const health = await api.getHealth();
  $("thr").value = health.threshold;
  $("thr-val").textContent = Number(health.threshold).toFixed(2);
}

$("thr").addEventListener("input", () => {
  $("thr-val").textContent = Number($("thr").value).toFixed(2);
  if (last) renderResult();
});

$("start").addEventListener("click", async () => {
  $("placeholder").classList.add("hidden");
  $("capture-area").classList.remove("hidden");
  await startScan();
});

$("again").addEventListener("click", startScan);

$("close").addEventListener("click", () => {
  stream?.close();
  stream = null;
  $("start").disabled = false;
  $("capture-area").classList.add("hidden");
  $("placeholder").classList.remove("hidden");
});

async function startScan() {
  stream?.close();
  $("start").disabled = true;
  $("again").classList.add("hidden");
  $("result").innerHTML = "";
  $("guide").textContent = "Đang mở camera…";
  last = null;
  try {
    stream = await openStream({
      video: $("video"), overlay: $("overlay"), hintEl: $("guide"), query: "mode=search&top_k=5",
      onResult: r => done({ result: r }),
      onError: e => done({ error: e.message }),
    });
  } catch (e) {
    done({ error: `Không mở được camera: ${e.message}` });
  }
}

function done(outcome) {
  last = outcome;
  $("guide").textContent = "";
  const r = outcome.result;
  const top = r?.matched;
  recent.unshift({ time: new Date(), ok: !!top,
                   text: outcome.error ?? (top ? (top.name ?? top.user_id) : "Không nhận ra"),
                   score: r?.results?.[0]?.score });
  recent.length = Math.min(recent.length, MAX_RECENT);
  renderResult();
  renderRecent();
  $("again").classList.remove("hidden");
  $("start").disabled = false;
}

function renderResult() {
  if (last.error) {
    $("result").innerHTML = `<p class="verdict bad">${esc(last.error)}</p>`;
    return;
  }
  const r = last.result;
  const head = r.matched
    ? `<p class="verdict ok" style="font-size:2rem">${esc(r.matched.name ?? r.matched.user_id)}</p>`
    : '<p class="verdict bad">Không nhận ra</p>';
  const thr = Number($("thr").value);
  const v = verdict(r.results, null, thr);
  $("result").innerHTML = `${head}
    <p class="muted">Ngưỡng server: ${fmt(r.threshold, 2)} · Norm: ${fmt(r.quality.norm, 1)} · ${r.quality.frames_used} frame ·
      Theo ngưỡng hiển thị ${thr.toFixed(2)}: ${v.matchedId != null ? `<b>${esc(v.matchedName ?? v.matchedId)}</b>` : "không nhận ra"}</p>
    <details><summary>Top ${r.results.length}</summary><table><thead><tr><th>#</th><th>Tên</th><th>Điểm cosine</th></tr></thead><tbody>${
      r.results.length ? r.results.map((t, i) => `<tr><td>${i + 1}</td><td>${esc(t.name ?? t.user_id)}</td><td>${fmt(t.score)}</td></tr>`).join("")
      : '<tr><td colspan="3" class="muted">Chưa có template nào</td></tr>'}</tbody></table></details>`;
}

function renderRecent() {
  $("session").innerHTML = `<table><tbody>${recent.map(r => `<tr>
    <td>${esc(r.time.toLocaleTimeString("vi-VN"))}</td>
    <td class="${r.ok ? "ok" : "bad"}"><b>${esc(r.text)}</b></td>
    <td class="muted">${r.score != null ? fmt(r.score) : ""}</td></tr>`).join("")}</tbody></table>`;
}

init().catch(e => { $("placeholder").innerHTML = `<span class="error">${esc(e.message)}</span>`; });
