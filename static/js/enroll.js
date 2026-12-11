import * as api from "./api.js";
import { requireLogin } from "./auth.js";
import { openStream } from "./facestream.js";
import { esc, fmt, nav } from "./ui.js";

nav("enroll.html");
await requireLogin();      // không có key → form đăng nhập, phần dưới không chạy

const $ = id => document.getElementById(id);
let stream = null;
let current = null; // {userId, name, overwrite}

async function loadFaces() {
  const faces = await api.getFaces();
  $("faces").innerHTML = faces.length ? faces.map(f => `<tr>
      <td><code>${esc(f.user_id)}</code></td>
      <td>${esc(f.name)}</td>
      <td><div class="row nowrap">
        <button data-act="redo" data-id="${esc(f.user_id)}" data-name="${esc(f.name)}">Đăng ký lại</button>
        <button class="danger" data-act="delete" data-id="${esc(f.user_id)}" data-name="${esc(f.name)}">Xoá</button>
      </div></td></tr>`).join("")
    : '<tr><td colspan="3" class="muted">Chưa có ai</td></tr>';
  return faces;
}

$("enroll-form").addEventListener("submit", async ev => {
  ev.preventDefault();
  $("form-msg").textContent = "";
  const userId = $("user-id").value;
  if (!userId.trim()) { $("form-msg").textContent = "Cần nhập user_id"; return; }
  current = { userId, name: $("name").value.trim(), overwrite: $("overwrite").checked };
  // A browser cannot read the HTTP status of a rejected WS handshake, so check FACE_EXISTS here first.
  if (!current.overwrite) {
    const faces = await api.getFaces().catch(() => []);
    if (faces.some(f => f.user_id === userId)) {
      $("form-msg").textContent = "Người dùng này đã có khuôn mặt — chọn \"Ghi đè\" để đăng ký lại";
      return;
    }
  }
  await startScan();
});

$("faces").addEventListener("click", async ev => {
  const b = ev.target.closest("button");
  if (!b) return;
  const id = b.dataset.id, name = b.dataset.name;
  if (b.dataset.act === "delete") {
    if (!confirm(`Xoá "${name}"? Template và ảnh đăng ký sẽ bị xoá; log nhận diện của người này bị loại khỏi thống kê.`)) return;
    try { await api.deleteFace(id); } catch (e) { alert(e.message); }
    await loadFaces();
  } else {
    $("user-id").value = id;
    $("name").value = name;
    $("overwrite").checked = true;
    $("user-id").focus();
  }
});

async function startScan() {
  stream?.close();
  const user = current;
  $("capture-title").textContent = `Đăng ký: ${user.name || user.userId}`;
  $("capture-area").classList.remove("hidden");
  $("rescan").classList.add("hidden");
  $("result").innerHTML = "";
  $("guide").textContent = "Đang mở camera…";
  const q = new URLSearchParams({ mode: "enroll", user_id: user.userId, overwrite: String(user.overwrite) });
  if (user.name) q.set("name", user.name);
  try {
    stream = await openStream({
      video: $("video"), overlay: $("overlay"), hintEl: $("guide"), query: q.toString(),
      onResult: async r => {
        $("guide").innerHTML = `<span class="ok">Đã lưu template cho ${esc(r.name)}</span>`;
        $("result").innerHTML = `<p class="muted">template #${r.template_id} · ${r.created ? "người dùng mới" : "ghi đè"} ·
          ${r.quality.frames_used} frame · norm ${fmt(r.quality.norm, 1)}</p>`;
        current = { ...user, overwrite: true };
        $("rescan").classList.remove("hidden");
        await loadFaces();
      },
      onError: e => {
        $("guide").innerHTML = `<span class="error">${esc(e.message)}</span>`;
        $("rescan").classList.remove("hidden");
      },
    });
  } catch (e) {
    $("guide").innerHTML = `<span class="error">Không mở được camera: ${esc(e.message)}</span>`;
  }
}

function closeCapture() {
  stream?.close();
  stream = null;
  $("capture-area").classList.add("hidden");
  $("capture-title").textContent = 'Nhập user_id rồi bấm "Bắt đầu"';
  $("result").innerHTML = "";
}

$("rescan").addEventListener("click", startScan);
$("close").addEventListener("click", closeCapture);

loadFaces().catch(e => { $("faces").innerHTML = `<tr><td colspan="3" class="error">${esc(e.message)}</td></tr>`; });
