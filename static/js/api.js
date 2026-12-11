// Hàm gọi API. Lỗi HTTP → ném Error có code, message, body.
// Mọi request gửi Authorization: Bearer <key> (key lấy khi admin đăng nhập, xem auth.js).
// 401 → key hết hiệu lực: xoá key và tải lại trang để hiện form đăng nhập.
import { authHeader, clearKey, getKey } from "./auth.js";

async function request(method, url, { json, form } = {}) {
  const key = getKey();
  const opts = { method, headers: key ? authHeader(key) : {} };
  if (json !== undefined) { opts.headers["Content-Type"] = "application/json"; opts.body = JSON.stringify(json); }
  if (form) opts.body = form;
  let res;
  try {
    res = await fetch(url, opts);
  } catch (e) {
    const err = new Error("Không kết nối được tới server");
    err.code = "NETWORK"; err.body = null;
    throw err;
  }
  if (res.status === 204) return null;
  let body = null;
  try { body = await res.json(); } catch { body = null; }
  if (res.status === 401 && key) {
    clearKey();
    location.reload();
  }
  if (!res.ok) {
    const err = new Error(body?.message || `Lỗi server (${res.status})`);
    err.code = body?.code || `HTTP_${res.status}`;
    err.body = body;
    err.status = res.status;
    throw err;
  }
  return body;
}

export const getHealth = () => request("GET", "/api/health");

/** Ảnh cần key nên <img src> không dùng được: tải bằng fetch có Bearer, trả object URL (nhớ revoke). */
export async function imageUrl(path) {
  const key = getKey();
  const res = await fetch(`/api/images/${encodeURI(path)}`, { headers: key ? authHeader(key) : {} });
  if (res.status === 401 && key) { clearKey(); location.reload(); }
  if (!res.ok) throw new Error(`Lỗi ảnh (${res.status})`);
  return URL.createObjectURL(await res.blob());
}
export const getFaces = () => request("GET", "/faces");
export const deleteFace = id => request("DELETE", `/faces/${encodeURIComponent(id)}`);
export const getAttempts = () => request("GET", "/api/attempts");
export const patchAttempt = (id, patch) => request("PATCH", `/api/attempts/${id}`, { json: patch });
export function getStats(targetFar, threshold) {
  const q = new URLSearchParams({ target_far: String(targetFar) });
  if (threshold != null && threshold !== "") q.set("threshold", String(threshold));
  return request("GET", `/api/stats?${q}`);
}
