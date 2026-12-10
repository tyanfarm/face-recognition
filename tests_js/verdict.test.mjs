import { test } from "node:test";
import assert from "node:assert/strict";
import { verdict } from "../static/js/verdict.js";

const top5 = [{ person_id: 1, name: "An", score: 0.62 }, { person_id: 2, name: "Bình", score: 0.1 }];

test("known person matched above threshold is correct", () => {
  assert.deepEqual(verdict(top5, 1, 0.4), { matchedId: 1, matchedName: "An", correct: true });
});
test("known person below threshold is not recognised -> wrong", () => {
  assert.deepEqual(verdict(top5, 1, 0.95), { matchedId: null, matchedName: null, correct: false });
});
test("known person matched as someone else -> wrong", () => {
  assert.equal(verdict(top5, 2, 0.4).correct, false);
});
test("stranger: correct only when nobody matched", () => {
  assert.equal(verdict(top5, null, 0.4).correct, false);
  assert.equal(verdict(top5, null, 0.7).correct, true);
  assert.equal(verdict([], null, 0.4).correct, true);
});
