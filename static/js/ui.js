// Tiện ích giao diện dùng chung.
import { getKey, logout } from "./auth.js";

export function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

export const fmt = (v, d = 3) => (v == null ? "—" : Number(v).toFixed(d));
export const pct = (v, d = 1) => (v == null ? "—" : `${(v * 100).toFixed(d)}%`);

/** Thanh điều hướng. */
export function nav(active) {
  const links = [["index.html", "Trang chủ"], ["enroll.html", "Đăng ký"], ["identify.html", "Nhận diện"], ["stats.html", "Thống kê"]];
  document.querySelector("header").innerHTML = `<span class="brand">Face Recognition Eval</span>${
    links.map(([h, t]) => `<a href="/${h}" class="${h === active ? "active" : ""}">${t}</a>`).join("")}${
    getKey() ? '<a href="#" id="logout">Đăng xuất</a>' : ""}`;
  document.getElementById("logout")?.addEventListener("click", e => { e.preventDefault(); logout(); });
}
