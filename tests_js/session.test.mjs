import { test } from "node:test";
import assert from "node:assert/strict";
import { SESSION, newSession, onResult, onTick, outcomeMessage } from "../static/js/session.js";

const scored = (pid, name) => ({ status: "scored", matched_person_id: pid, matched_name: name ?? null });

test("identified ends session", () => {
  const s = onResult(newSession(0), scored(1, "An"), 1000);
  assert.deepEqual([s.outcome.kind, s.outcome.name, s.outcome.personId, s.attempts], ["identified", "An", 1, 1]);
});

test("rejected retries, no outcome", () => {
  const s = onResult(newSession(0), { status: "rejected" }, 1000);
  assert.equal(s.outcome, null);
  assert.equal(s.attempts, 1);
});

test("three below-threshold → unknown", () => {
  let s = newSession(0);
  for (let i = 0; i < 2; i++) s = onResult(s, scored(null), 1000 * (i + 1));
  assert.equal(s.outcome, null);
  assert.equal(onResult(s, scored(null), 3000).outcome.kind, "unknown");
  assert.equal(SESSION.maxBelow, 3);
});

test("timeout on tick, flags multi", () => {
  assert.equal(onTick(newSession(0), 29999, 1).outcome, null);
  assert.deepEqual(onTick(newSession(0), 30000, 2).outcome, { kind: "timeout", multi: true });
  assert.deepEqual(onTick(newSession(0), 30000, 0).outcome, { kind: "timeout", multi: false });
});

test("result after timeout: identified wins, rejected → timeout", () => {
  assert.equal(onResult(newSession(0), scored(1, "An"), 31000).outcome.kind, "identified");
  assert.equal(onResult(newSession(0), { status: "rejected" }, 31000).outcome.kind, "timeout");
});

test("finished session is frozen", () => {
  const done = onResult(newSession(0), scored(1, "An"), 1000);
  assert.equal(onTick(done, 40000, 2), done);
  assert.equal(onResult(done, scored(null), 2000), done);
});

test("reducers do not mutate input", () => {
  const s = newSession(0);
  const copy = { ...s };
  onResult(s, scored(null), 1000);
  assert.deepEqual(s, copy);
});

test("outcome messages", () => {
  assert.equal(outcomeMessage({ kind: "identified", name: "An" }), "An");
  assert.equal(outcomeMessage({ kind: "unknown" }), "Không nhận ra");
  assert.equal(outcomeMessage({ kind: "timeout", multi: true }), "Không nhận diện được: có nhiều hơn một khuôn mặt");
  assert.equal(outcomeMessage({ kind: "timeout", multi: false }), "Không nhận diện được, hãy thử lại");
});

test("each session gets a distinct id; replies for another session are ignored", () => {
  const old = newSession(0), cur = newSession(0);
  assert.notEqual(old.id, cur.id);
  assert.equal(onResult(cur, scored(1, "An"), 1000, old.id), cur);
  assert.equal(onResult(cur, scored(1, "An"), 1000, cur.id).outcome.kind, "identified");
});
