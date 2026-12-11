// API key cho các trang demo: admin đăng nhập một lần, key giữ trong sessionStorage (theo tab, mất khi đóng tab).
// Mọi request gửi `Authorization: Bearer <key>`; WebSocket không đặt được header nên gửi subprotocol ["bearer", key].
// Không đụng tới sessionStorage/document khi import, để node test được các hàm thuần.

const STORE = "faceApiKey";

export const authHeader = key => ({ Authorization: `Bearer ${key}` });
export const wsProtocols = key => ["bearer", key];

export const getKey = () => sessionStorage.getItem(STORE);
export const setKey = key => sessionStorage.setItem(STORE, key);
export const clearKey = () => sessionStorage.removeItem(STORE);

export function logout() {
  clearKey();
  location.href = "/";
}

/** Có key → resolve ngay. Không có → thay <main> bằng form đăng nhập; đăng nhập xong thì tải lại trang (không resolve). */
export function requireLogin() {
  if (getKey()) return Promise.resolve();
  const main = document.querySelector("main");
  main.className = "";
  main.innerHTML = `
    <div class="card login">
      <h2>Đăng nhập admin</h2>
      <form id="login-form">
        <input type="text" id="login-user" placeholder="Tên đăng nhập" autocomplete="username" required>
        <input type="password" id="login-pass" placeholder="Mật khẩu" autocomplete="current-password" required>
        <button class="primary" type="submit" id="login-btn">Đăng nhập</button>
      </form>
      <p id="login-msg" class="error"></p>
    </div>`;
  const form = main.querySelector("#login-form");
  const msg = main.querySelector("#login-msg");
  const btn = main.querySelector("#login-btn");
  form.addEventListener("submit", async e => {
    e.preventDefault();
    msg.textContent = "";
    btn.disabled = true;
    try {
      const res = await fetch("/auth/login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ username: form.querySelector("#login-user").value,
                               password: form.querySelector("#login-pass").value }),
      });
      const body = await res.json().catch(() => null);
      if (res.ok && body?.api_key) {
        setKey(body.api_key);
        location.reload();
        return;
      }
      msg.textContent = body?.message || `Lỗi server (${res.status})`;
    } catch {
      msg.textContent = "Không kết nối được tới server";
    }
    btn.disabled = false;
  });
  return new Promise(() => {});
}
