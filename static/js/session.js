// Phiên nhận diện: thử lại đến khi nhận ra, hoặc hết lượt / hết giờ. Thuần, không DOM (test bằng `node --test`).

export const SESSION = { maxBelow: 3, timeoutMs: 30000, retryDelayMs: 500 };

let nextId = 1;

export function newSession(now) {
  return { id: nextId++, start: now, attempts: 0, below: 0, outcome: null };
}

const timedOut = (s, now) => now - s.start >= SESSION.timeoutMs;

/**
 * Kết quả một lần gọi /api/identify. Nhận ra được luôn thắng, kể cả khi đã quá giờ.
 * sessionId: id của phiên đã gửi request; phản hồi muộn của phiên cũ bị bỏ qua.
 */
export function onResult(s, resp, now, sessionId = s.id) {
  if (s.outcome || sessionId !== s.id) return s;
  const n = { ...s, attempts: s.attempts + 1 };
  if (resp.status === "scored" && resp.matched_person_id != null) {
    return { ...n, outcome: { kind: "identified", personId: resp.matched_person_id, name: resp.matched_name, resp } };
  }
  if (resp.status === "scored") {
    n.below = s.below + 1;
    if (n.below >= SESSION.maxBelow) return { ...n, outcome: { kind: "unknown", resp } };
  }
  if (timedOut(n, now)) return { ...n, outcome: { kind: "timeout", multi: false } };
  return n;
}

/** Gọi mỗi frame; faceCount để biết hết giờ có phải do nhiều khuôn mặt. */
export function onTick(s, now, faceCount) {
  if (s.outcome || !timedOut(s, now)) return s;
  return { ...s, outcome: { kind: "timeout", multi: faceCount >= 2 } };
}

export function outcomeMessage(outcome) {
  switch (outcome.kind) {
    case "identified": return outcome.name;
    case "unknown": return "Không nhận ra";
    case "timeout": return outcome.multi ? "Không nhận diện được: có nhiều hơn một khuôn mặt"
                                         : "Không nhận diện được, hãy thử lại";
    default: return "";
  }
}
