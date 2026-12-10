// Hàm gọi API. Lỗi HTTP → ném Error có code, message, body.

async function request(method, url, { json, form } = {}) {
  const opts = { method, headers: {} };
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
  if (!res.ok) {
    const err = new Error(body?.message || `Lỗi server (${res.status})`);
    err.code = body?.code || `HTTP_${res.status}`;
    err.body = body;
    err.status = res.status;
    throw err;
  }
  return body;
}

function imagesForm(blobs) {
  const fd = new FormData();
  blobs.forEach((b, i) => fd.append("images", b, `frame_${i}.jpg`));
  return fd;
}

export const getHealth = () => request("GET", "/api/health");
export const getUsers = () => request("GET", "/api/users");
export const createUser = (userId, name) =>
  request("POST", "/api/users", { json: name ? { user_id: userId, name } : { user_id: userId } });
export const deleteUser = id => request("DELETE", `/api/users/${encodeURIComponent(id)}`);
export const enroll = (id, blobs) => request("POST", `/api/users/${encodeURIComponent(id)}/enroll`, { form: imagesForm(blobs) });
export const identify = blobs => request("POST", "/api/identify", { form: imagesForm(blobs) });
export const getAttempts = () => request("GET", "/api/attempts");
export const patchAttempt = (id, patch) => request("PATCH", `/api/attempts/${id}`, { json: patch });
export function getStats(targetFar, threshold) {
  const q = new URLSearchParams({ target_far: String(targetFar) });
  if (threshold != null && threshold !== "") q.set("threshold", String(threshold));
  return request("GET", `/api/stats?${q}`);
}
