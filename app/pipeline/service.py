"""FacePipeline: decode → detect → cổng chất lượng → align → embed (1 batch) → gộp."""
from __future__ import annotations

import cv2
import numpy as np

from ..config import Settings
from .detector import ScrfdDetector
from .embedder import AdaFaceEmbedder
from .preprocess import align_face, to_model_input
from .quality import aggregate, check_detections
from .types import FrameResult, ProcessResult, RejectCode


class FacePipeline:
    def __init__(self, settings: Settings):
        detector = ScrfdDetector(settings.det_model_path, settings.providers, settings.det_size)
        embedder = AdaFaceEmbedder(settings.model_path, settings.providers)
        self._init(settings, detector, embedder)

    @classmethod
    def from_parts(cls, settings: Settings, detector, embedder) -> "FacePipeline":
        obj = cls.__new__(cls)
        obj._init(settings, detector, embedder)
        return obj

    def _init(self, settings, detector, embedder) -> None:
        self.settings = settings
        self.detector = detector
        self.embedder = embedder

    def info(self) -> dict:
        return {"model_version": self.settings.model_version, "provider": self.embedder.provider}

    def process(self, images: list[bytes], profile: str = "enroll") -> ProcessResult:
        """profile: "enroll" (chặt) hoặc "identify" (mặt nhỏ hơn vẫn nhận)."""
        s = self.settings
        if profile == "enroll":
            min_face_px, min_good, bg_ratio = s.min_face_px, s.min_good_frames, None
        elif profile == "identify":
            min_face_px, min_good, bg_ratio = (s.identify_min_face_px, s.identify_min_good_frames,
                                               s.identify_background_ratio)
        else:
            raise ValueError(f"profile không hợp lệ: {profile!r}")
        frames: list[FrameResult] = []
        pending: list[tuple[FrameResult, np.ndarray]] = []
        for i, data in enumerate(images):
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
            if img is None:
                frames.append(FrameResult(i, False, RejectCode.INVALID_IMAGE))
                continue
            code, det = check_detections(self.detector.detect(img, s.det_count_thresh), s, min_face_px, bg_ratio)
            if code is not None:
                frames.append(FrameResult(i, False, code))
                continue
            fr = FrameResult(i, True, None, det_score=det.score)
            frames.append(fr)
            pending.append((fr, to_model_input(align_face(img, det.kps))))

        if pending:
            raw = self.embedder.embed(np.stack([x for _, x in pending]))
            for (fr, _), e in zip(pending, raw):
                norm = float(np.linalg.norm(e))
                fr.norm = norm
                if norm < s.min_norm or norm == 0.0:
                    fr.ok, fr.reason = False, RejectCode.LOW_QUALITY
                else:
                    fr.embedding = (e / norm).astype(np.float32)
        return ProcessResult(frames, aggregate(frames, s.top_k_frames, min_good))
