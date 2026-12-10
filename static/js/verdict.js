// Kết luận nhận diện theo ngưỡng (cùng định nghĩa `correct` với server).

/**
 * top5: [{person_id, name, score}] giảm dần; label: person_id thật hoặc null (= người lạ).
 * Nhận là top-1 nếu điểm ≥ threshold. Đúng: người lạ → không nhận ai; người đã biết → nhận đúng người đó.
 */
export function verdict(top5, label, threshold) {
  const top = top5 && top5.length ? top5[0] : null;
  const matched = top && top.score >= threshold ? top : null;
  const matchedId = matched ? matched.person_id : null;
  return { matchedId, matchedName: matched ? matched.name : null, correct: matchedId === (label ?? null) };
}
