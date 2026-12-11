import { test } from "node:test";
import assert from "node:assert/strict";
import { authHeader, wsProtocols } from "../static/js/auth.js";

test("authHeader builds a Bearer header", () => {
  assert.deepEqual(authHeader("k"), { Authorization: "Bearer k" });
});

test("wsProtocols carries the key as a subprotocol pair", () => {
  assert.deepEqual(wsProtocols("k"), ["bearer", "k"]);
});
