// Tiện ích giao diện dùng chung.

export function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

export const fmt = (v, d = 3) => (v == null ? "—" : Number(v).toFixed(d));
export const pct = (v, d = 1) => (v == null ? "—" : `${(v * 100).toFixed(d)}%`);

/** Bảng kết quả từng frame: ảnh thu nhỏ (từ blob gửi đi), hợp lệ?, thông điệp, norm, det_score. */
export function renderFrames(el, frames, blobs) {
  const urls = (blobs || []).map(b => URL.createObjectURL(b));
  el.innerHTML = `<table><thead><tr><th>Ảnh</th><th>Kết quả</th><th>Norm</th><th>Det score</th></tr></thead><tbody>${
    (frames || []).map(f => `<tr>
      <td>${urls[f.index] ? `<img class="thumb" src="${urls[f.index]}">` : ""}</td>
      <td>${f.accepted ? '<span class="badge ok">Hợp lệ</span>' : `<span class="badge bad">${esc(f.message)}</span>`}</td>
      <td>${fmt(f.norm, 1)}</td><td>${fmt(f.det_score, 2)}</td></tr>`).join("")
  }</tbody></table>`;
}

/** Thanh điều hướng. */
export function nav(active) {
  const links = [["index.html", "Trang chủ"], ["enroll.html", "Đăng ký"], ["identify.html", "Nhận diện"], ["stats.html", "Thống kê"]];
  document.querySelector("header").innerHTML = `<span class="brand">Face Recognition Eval</span>${
    links.map(([h, t]) => `<a href="/${h}" class="${h === active ? "active" : ""}">${t}</a>`).join("")}`;
}
