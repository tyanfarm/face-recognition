import { FaceCapture } from "./capture.js";
import * as api from "./api.js";
import { esc, nav, renderFrames } from "./ui.js";

nav("enroll.html");

const $ = id => document.getElementById(id);
let current = null; // người đang đăng ký {id: user_id, name}
let capture = null;

async function loadUsers() {
  const users = await api.getUsers();
  $("users").innerHTML = users.length ? users.map(p => `<tr>
      <td><code>${esc(p.user_id)}</code></td>
      <td>${esc(p.name)}</td>
      <td>${p.enrolled ? '<span class="badge ok">Đã đăng ký</span>' : '<span class="badge warn">Chưa đăng ký</span>'}</td>
      <td><div class="row nowrap">
        <button data-act="enroll" data-id="${esc(p.user_id)}" data-name="${esc(p.name)}">${p.enrolled ? "Đăng ký lại" : "Đăng ký"}</button>
        <button class="danger" data-act="delete" data-id="${esc(p.user_id)}" data-name="${esc(p.name)}">Xoá</button>
      </div></td></tr>`).join("")
    : '<tr><td colspan="4" class="muted">Chưa có ai</td></tr>';
}

$("create").addEventListener("submit", async ev => {
  ev.preventDefault();
  $("create-msg").textContent = "";
  try {
    await api.createUser($("user-id").value.trim(), $("name").value.trim());
    $("user-id").value = "";
    $("name").value = "";
    await loadUsers();
  } catch (e) {
    $("create-msg").textContent = e.message;
  }
});

$("users").addEventListener("click", async ev => {
  const b = ev.target.closest("button");
  if (!b) return;
  const id = b.dataset.id, name = b.dataset.name;
  if (b.dataset.act === "delete") {
    if (!confirm(`Xoá "${name}"? Template và ảnh đăng ký sẽ bị xoá; log nhận diện của người này bị loại khỏi thống kê.`)) return;
    try { await api.deleteUser(id); } catch (e) { alert(e.message); }
    if (current?.id === id) closeCapture();
    await loadUsers();
  } else {
    current = { id, name };
    await openCapture();
  }
});

async function openCapture() {
  $("capture-title").textContent = `Đăng ký: ${current.name}`;
  $("capture-area").classList.remove("hidden");
  $("result").innerHTML = "";
  $("guide").textContent = "Đang mở camera…";
  try {
    if (!capture) {
      capture = new FaceCapture($("video"), $("overlay"), {
        onGuide: (code, message) => { $("guide").textContent = message; },
        onFrames: onFrames,
      });
    }
    await capture.init();
    startScan();
  } catch (e) {
    $("guide").innerHTML = `<span class="error">Không mở được camera / MediaPipe: ${esc(e.message)}</span>`;
  }
}

function startScan() {
  $("rescan").classList.add("hidden");
  $("result").innerHTML = "";
  capture.start();
}

async function onFrames(blobs) {
  $("guide").textContent = "Đang xử lý…";
  const user = current;
  try {
    const r = await api.enroll(user.id, blobs);
    $("guide").innerHTML = `<span class="ok">Đã lưu template cho ${esc(user.name)}</span>`;
    $("result").innerHTML = "<div></div>";
    renderFrames($("result").firstChild, r.frames, blobs);
    await loadUsers();
  } catch (e) {
    $("guide").innerHTML = `<span class="error">${esc(e.message)}</span>`;
    $("result").innerHTML = "<div></div>";
    if (e.body?.frames) renderFrames($("result").firstChild, e.body.frames, blobs);
  }
  $("rescan").classList.remove("hidden");
}

function closeCapture() {
  capture?.close();
  $("capture-area").classList.add("hidden");
  $("capture-title").textContent = "Chọn một người để đăng ký";
  $("result").innerHTML = "";
  current = null;
}

$("rescan").addEventListener("click", startScan);
$("close").addEventListener("click", closeCapture);

loadUsers().catch(e => { $("users").innerHTML = `<tr><td colspan="4" class="error">${esc(e.message)}</td></tr>`; });
