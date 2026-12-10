import { FaceCapture } from "./capture.js";
import * as api from "./api.js";
import { esc, nav, renderFrames } from "./ui.js";

nav("enroll.html");

const $ = id => document.getElementById(id);
let current = null; // người đang đăng ký {id, name}
let capture = null;

async function loadPersons() {
  const persons = await api.getPersons();
  $("persons").innerHTML = persons.length ? persons.map(p => `<tr>
      <td>${esc(p.name)}</td>
      <td>${p.enrolled ? '<span class="badge ok">Đã đăng ký</span>' : '<span class="badge warn">Chưa đăng ký</span>'}</td>
      <td><div class="row nowrap">
        <button data-act="enroll" data-id="${p.id}" data-name="${esc(p.name)}">${p.enrolled ? "Đăng ký lại" : "Đăng ký"}</button>
        <button class="danger" data-act="delete" data-id="${p.id}" data-name="${esc(p.name)}">Xoá</button>
      </div></td></tr>`).join("")
    : '<tr><td colspan="3" class="muted">Chưa có ai</td></tr>';
}

$("create").addEventListener("submit", async ev => {
  ev.preventDefault();
  $("create-msg").textContent = "";
  try {
    await api.createPerson($("name").value);
    $("name").value = "";
    await loadPersons();
  } catch (e) {
    $("create-msg").textContent = e.message;
  }
});

$("persons").addEventListener("click", async ev => {
  const b = ev.target.closest("button");
  if (!b) return;
  const id = Number(b.dataset.id), name = b.dataset.name;
  if (b.dataset.act === "delete") {
    if (!confirm(`Xoá "${name}"? Template và ảnh đăng ký sẽ bị xoá; log nhận diện của người này bị loại khỏi thống kê.`)) return;
    try { await api.deletePerson(id); } catch (e) { alert(e.message); }
    if (current?.id === id) closeCapture();
    await loadPersons();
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
  const person = current;
  try {
    const r = await api.enroll(person.id, blobs);
    $("guide").innerHTML = `<span class="ok">Đã lưu template cho ${esc(person.name)}</span>`;
    $("result").innerHTML = "<div></div>";
    renderFrames($("result").firstChild, r.frames, blobs);
    await loadPersons();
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

loadPersons().catch(e => { $("persons").innerHTML = `<tr><td colspan="3" class="error">${esc(e.message)}</td></tr>`; });
