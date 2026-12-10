"""SCRFD-10G face detector (det_10g.onnx của insightface buffalo_l), giải mã tự viết."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .onnx_session import create_session

_STRIDES = (8, 16, 32)
_NUM_ANCHORS = 2
_NMS_IOU = 0.4


@dataclass
class Detection:
    bbox: np.ndarray  # [4] x1, y1, x2, y2 (pixel ảnh gốc)
    kps: np.ndarray  # [5, 2] mắt trái-ảnh, mắt phải-ảnh, mũi, miệng trái, miệng phải
    score: float


def _nms(boxes: np.ndarray, scores: np.ndarray, iou: float) -> list[int]:
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size:
        i = int(order[0])
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1 + 1) * np.maximum(0.0, yy2 - yy1 + 1)
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        order = order[1:][ovr <= iou]
    return keep


class ScrfdDetector:
    def __init__(self, model_path: Path, providers: list[str], det_size: int = 640):
        self.session = create_session(model_path, providers)
        self.input_name = self.session.get_inputs()[0].name
        self.det_size = det_size
        self._centers: dict[tuple[int, int, int], np.ndarray] = {}

    def _anchor_centers(self, h: int, w: int, stride: int) -> np.ndarray:
        key = (h, w, stride)
        if key not in self._centers:
            ys, xs = np.mgrid[:h, :w]
            c = (np.stack([xs, ys], axis=-1).astype(np.float32) * stride).reshape(-1, 2)
            self._centers[key] = np.repeat(c, _NUM_ANCHORS, axis=0)
        return self._centers[key]

    def detect(self, img_bgr: np.ndarray, thresh: float) -> list[Detection]:
        size = self.det_size
        h, w = img_bgr.shape[:2]
        scale = min(size / h, size / w)
        nh, nw = int(round(h * scale)), int(round(w * scale))
        canvas = np.zeros((size, size, 3), np.uint8)
        canvas[:nh, :nw] = cv2.resize(img_bgr, (nw, nh))
        blob = cv2.dnn.blobFromImage(canvas, 1.0 / 128, (size, size), (127.5, 127.5, 127.5), swapRB=True)
        outs = self.session.run(None, {self.input_name: blob})

        all_scores, all_boxes, all_kps = [], [], []
        for i, stride in enumerate(_STRIDES):
            scores = outs[i].reshape(-1)
            dist = outs[i + 3] * stride
            kps = outs[i + 6] * stride
            centers = self._anchor_centers(size // stride, size // stride, stride)
            keep = scores >= thresh
            if not keep.any():
                continue
            c, d, k = centers[keep], dist[keep], kps[keep].reshape(-1, 5, 2)
            all_scores.append(scores[keep])
            all_boxes.append(np.concatenate([c - d[:, :2], c + d[:, 2:]], axis=1))
            all_kps.append(k + c[:, None, :])
        if not all_scores:
            return []
        scores = np.concatenate(all_scores)
        boxes = np.concatenate(all_boxes) / scale
        kps = np.concatenate(all_kps) / scale
        keep = _nms(boxes, scores, _NMS_IOU)
        keep.sort(key=lambda j: -scores[j])
        return [Detection(boxes[j].astype(np.float32), kps[j].astype(np.float32), float(scores[j])) for j in keep]
