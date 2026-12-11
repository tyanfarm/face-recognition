import * as api from "./api.js";
import { requireLogin } from "./auth.js";
import { esc, fmt, nav, pct } from "./ui.js";

nav("stats.html");
await requireLogin();      // không có key → form đăng nhập, phần dưới không chạy

const $ = id => document.getElementById(id);
const REASON = {
  INVALID_IMAGE: "Ảnh không hợp lệ", NO_FACE: "Không thấy mặt", MULTIPLE_FACES: "Nhiều mặt",
  FACE_TOO_SMALL: "Mặt quá nhỏ", LOW_QUALITY: "Chất lượng thấp", NOT_ENOUGH_GOOD_FRAMES: "Không đủ ảnh tốt",
  MULTI: "Nhiều mặt", FAR: "Mặt quá xa", NEAR: "Mặt quá gần", EDGE: "Khuất mép khung", POSE: "Nghiêng mặt",
  DARK: "Thiếu sáng", BRIGHT: "Quá sáng", BLUR: "Mờ / rung", MOVE_LEFT: "Lệch khung", MOVE_RIGHT: "Lệch khung",
  MOVE_UP: "Lệch khung", MOVE_DOWN: "Lệch khung", FRAME_TOO_LARGE: "Ảnh quá lớn",
};
let charts = {};
let names = {};
let allAttempts = [];

// Plugin vẽ vạch dọc tại ngưỡng đang chọn.
const thresholdLine = {
  id: "thresholdLine",
  afterDatasetsDraw(chart, _args, opts) {
    if (opts.value == null) return;
    const x = chart.scales.x.getPixelForValue(opts.value);
    const { top, bottom } = chart.chartArea;
    const ctx = chart.ctx;
    ctx.save();
    ctx.strokeStyle = "#111827"; ctx.setLineDash([5, 4]); ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(x, top); ctx.lineTo(x, bottom); ctx.stroke();
    ctx.fillStyle = "#111827"; ctx.font = "12px system-ui"; ctx.fillText(`ngưỡng ${opts.value.toFixed(2)}`, x + 4, top + 12);
    ctx.restore();
  },
};

function tile(label, value, sub = "") {
  return `<div class="stat"><div class="v">${value}</div><div class="l">${label}</div>${sub ? `<div class="l">${sub}</div>` : ""}</div>`;
}

function renderTiles(s, thr) {
  const i = s.thresholds.findIndex(t => Math.abs(t - thr) < 1e-9);
  const atThr = arr => (i >= 0 ? arr[i] : null);
  const reasons = Object.entries(s.fta_by_reason).map(([k, v]) => `${REASON[k] ?? k}: ${v}`).join(", ");
  $("tiles").innerHTML = [
    tile("Chưa gắn nhãn", s.n_unlabeled, s.n_unlabeled ? "không tính vào thống kê — gắn nhãn ở bảng dưới" : ""),
    tile("Số lần quét", s.n_attempts, `scored ${s.n_scored} · từ chối ${s.n_rejected}`),
    tile("FTA (không lấy được mẫu)", pct(s.fta), reasons || ""),
    tile("Cặp genuine / impostor", `${s.n_genuine} / ${s.n_impostor}`, s.stale_attempts ? `${s.stale_attempts} lần quét dùng template cũ (bỏ qua)` : ""),
    tile("EER", pct(s.eer, 2), s.eer_threshold != null ? `tại ngưỡng ${fmt(s.eer_threshold, 2)}` : ""),
    tile(`Ngưỡng tại FAR ≤ ${pct(s.target_far, 1)}`, fmt(s.threshold_at_target, 2)),
    tile(`FAR @ ${thr.toFixed(2)}`, pct(atThr(s.far), 2)),
    tile(`FRR @ ${thr.toFixed(2)}`, pct(atThr(s.frr), 2), `toàn trình (gồm FTA): ${pct(atThr(s.frr_e2e), 2)}`),
    tile(`Rank-1 @ ${thr.toFixed(2)}`, pct(s.ident.rank1_accuracy), `${s.ident.n_known} lần quét người đã đăng ký`),
    tile("Nhận nhầm người", pct(s.ident.misident_rate)),
    tile("Người lạ bị nhận nhầm", pct(s.ident.unknown_false_accept_rate), `${s.ident.n_unknown} lần quét người lạ`),
  ].join("");
}

function renderWarnings(s) {
  const w = [];
  if (s.eer == null) w.push("Chưa đủ dữ liệu (cần cả người đã đăng ký và người khác/người lạ).");
  if (s.n_impostor > 0) w.push(`Chỉ có ${s.n_impostor} điểm impostor — FAR dưới ${pct(s.min_measurable_far, 2)} không đo được.`);
  if (s.n_genuine > 0 && s.n_genuine < 30) w.push(`Chỉ có ${s.n_genuine} điểm genuine — FRR còn dao động lớn.`);
  $("warnings").innerHTML = w.map(x => `<div class="warning">${esc(x)}</div>`).join("");
}

function renderCharts(s, thr) {
  Object.values(charts).forEach(c => c.destroy());
  const centers = s.hist.bins.slice(0, -1).map((b, i) => (b + s.hist.bins[i + 1]) / 2);
  charts.hist = new Chart($("hist"), {
    type: "bar",
    data: { datasets: [
      { label: "Genuine (cùng người)", data: centers.map((x, i) => ({ x, y: s.hist.genuine[i] })), backgroundColor: "rgba(22,163,74,.45)", grouped: false, barPercentage: 1, categoryPercentage: 1 },
      { label: "Impostor (khác người)", data: centers.map((x, i) => ({ x, y: s.hist.impostor[i] })), backgroundColor: "rgba(220,38,38,.45)", grouped: false, barPercentage: 1, categoryPercentage: 1 },
    ] },
    options: {
      animation: false, parsing: false,
      scales: { x: { type: "linear", min: -0.2, max: 1, title: { display: true, text: "Điểm cosine" } },
                y: { beginAtZero: true, title: { display: true, text: "Số lượng" }, ticks: { precision: 0 } } },
      plugins: { thresholdLine: { value: thr } },
    },
    plugins: [thresholdLine],
  });
  const pts = arr => s.thresholds.map((t, i) => ({ x: t, y: arr[i] == null ? null : arr[i] * 100 }));
  charts.curves = new Chart($("curves"), {
    type: "line",
    data: { datasets: [
      { label: "FAR", data: pts(s.far), borderColor: "#dc2626", pointRadius: 0 },
      { label: "FRR", data: pts(s.frr), borderColor: "#16a34a", pointRadius: 0 },
      { label: "FRR toàn trình (gồm FTA)", data: pts(s.frr_e2e), borderColor: "#2563eb", borderDash: [6, 4], pointRadius: 0 },
    ] },
    options: {
      animation: false, parsing: false, spanGaps: false,
      scales: { x: { type: "linear", min: -0.2, max: 1, title: { display: true, text: "Ngưỡng" } },
                y: { min: 0, max: 100, title: { display: true, text: "%" } } },
      plugins: { thresholdLine: { value: thr } },
    },
    plugins: [thresholdLine],
  });
}

function renderLog() {
  const attempts = $("only-unlabeled").checked ? allAttempts.filter(a => !a.labeled) : allAttempts;
  $("log").innerHTML = attempts.length ? attempts.map(a => {
    // "-unlabeled" / "" không thể là user_id (user_id bắt đầu bằng chữ hoặc số)
    const opts = [`<option value="-unlabeled" ${!a.labeled ? "selected" : ""}>— chưa gắn nhãn —</option>`,
                  `<option value="" ${a.labeled && a.true_user_id == null ? "selected" : ""}>Người lạ</option>`]
      .concat(a.candidate_ids.map(pid => `<option value="${esc(pid)}" ${pid === a.true_user_id ? "selected" : ""}>${esc(names[pid] ?? `#${pid}`)}</option>`));
    if (a.true_user_id != null && !a.candidate_ids.includes(a.true_user_id)) {
      opts.push(`<option value="${esc(a.true_user_id)}" selected disabled>${esc(a.true_user_name ?? `#${a.true_user_id} (đã xoá)`)}</option>`);
    }
    const top = a.top5[0];
    const status = a.status === "scored" ? '<span class="badge ok">scored</span>'
      : `<span class="badge bad">từ chối: ${esc(REASON[a.reject_reason] ?? a.reject_reason)}</span>`;
    return `<tr class="${a.labeled ? "" : "unlabeled"}">
      <td>${a.image_path ? `<a target="_blank"><img class="thumb" data-path="${esc(a.image_path)}"></a>` : ""}</td>
      <td>${esc(new Date(a.created_at).toLocaleString("vi-VN"))}</td>
      <td><select data-id="${a.id}" data-act="label" ${a.status === "rejected" ? "" : ""}>${opts.join("")}</select></td>
      <td>${top ? `${esc(top.name ?? `#${top.user_id}`)} (${fmt(top.score)})` : "—"}</td>
      <td>${status} ${a.stale ? '<span class="badge warn">template cũ</span>' : ""}</td>
      <td><input type="checkbox" data-id="${a.id}" data-act="exclude" ${a.excluded ? "checked" : ""}></td></tr>`;
  }).join("") : '<tr><td colspan="6" class="muted">Chưa có lần quét nào</td></tr>';
  loadThumbs();
}

let thumbUrls = [];
/** Tải ảnh có Bearer rồi gắn object URL cho <img> và link mở tab mới; URL của lần vẽ trước được revoke. */
function loadThumbs() {
  thumbUrls.forEach(u => URL.revokeObjectURL(u));
  thumbUrls = [];
  for (const img of $("log").querySelectorAll("img.thumb[data-path]")) {
    api.imageUrl(img.dataset.path).then(u => {
      thumbUrls.push(u);
      img.src = u;
      img.parentElement.href = u;
    }).catch(() => { img.alt = "Không tải được ảnh"; });
  }
}

async function load() {
  $("err").textContent = "";
  const thr = Number($("thr").value);
  try {
    const [s, attempts, users] = await Promise.all([
      api.getStats(Number($("far").value), thr), api.getAttempts(), api.getFaces()]);
    names = Object.fromEntries(users.map(p => [p.user_id, p.name]));
    renderTiles(s, thr);
    renderWarnings(s);
    renderCharts(s, thr);
    allAttempts = attempts;
    renderLog();
  } catch (e) {
    $("err").textContent = e.message;
  }
}

$("log").addEventListener("change", async ev => {
  const el = ev.target, id = Number(el.dataset.id);
  try {
    if (el.dataset.act === "label") {
      await api.patchAttempt(id, el.value === "-unlabeled" ? { labeled: false }
        : { true_user_id: el.value === "" ? null : el.value });
    }
    if (el.dataset.act === "exclude") await api.patchAttempt(id, { excluded: el.checked });
  } catch (e) {
    alert(e.message);
  }
  await load();
});

$("reload").addEventListener("click", load);
$("far").addEventListener("change", load);
$("thr").addEventListener("change", load);

api.getHealth()
  .then(h => { $("thr").value = Number(h.threshold).toFixed(2); })
  .catch(() => { $("thr").value = "0.40"; })
  .finally(load);

$("only-unlabeled").addEventListener("change", renderLog);
