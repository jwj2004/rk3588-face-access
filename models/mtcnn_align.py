"""MTCNN 三级级联检测 + 5 点关键点仿射对齐。"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import torch

from configs.config import FACE_SIZE, MATCH

# 标准对齐模板（112x112 ArcFace 常用五点）
_DEST = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


class FaceAligner:
    def __init__(self, device: str | None = None, min_face_size: int = 40):
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.min_face_size = min_face_size
        self._mtcnn = None

    def _get_mtcnn(self):
        if self._mtcnn is None:
            from facenet_pytorch import MTCNN

            self._mtcnn = MTCNN(
                image_size=FACE_SIZE,
                margin=0,
                min_face_size=self.min_face_size,
                thresholds=[0.6, 0.7, 0.7],
                factor=0.709,
                keep_all=True,
                device=self.device,
                post_process=False,
            )
        return self._mtcnn

    @staticmethod
    def sharpness(gray: np.ndarray) -> float:
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    def detect_and_align(
        self,
        image_bgr: np.ndarray,
        max_faces: int = 5,
    ) -> list[dict[str, Any]]:
        """返回 [{box, landmarks, face, quality, center}, ...]。"""
        if image_bgr is None or image_bgr.size == 0:
            return []
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        mtcnn = self._get_mtcnn()
        boxes, probs, landmarks = mtcnn.detect(rgb, landmarks=True)
        if boxes is None or landmarks is None:
            return []

        h, w = image_bgr.shape[:2]
        results = []
        for box, prob, lm in zip(boxes, probs, landmarks):
            if prob is None or float(prob) < 0.85:
                continue
            x1, y1, x2, y2 = [int(v) for v in box]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)
            if x2 - x1 < self.min_face_size or y2 - y1 < self.min_face_size:
                continue

            src = np.asarray(lm, dtype=np.float32)
            M = self._similarity_transform(src, _DEST)
            aligned = cv2.warpAffine(image_bgr, M, (FACE_SIZE, FACE_SIZE), flags=cv2.INTER_CUBIC)
            gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
            quality = self.sharpness(gray)
            if quality < MATCH["quality_min"]:
                continue

            results.append(
                {
                    "box": [x1, y1, x2, y2],
                    "score": float(prob),
                    "landmarks": src.tolist(),
                    "face": aligned,
                    "quality": quality,
                    "center": [(x1 + x2) / 2.0, (y1 + y2) / 2.0],
                }
            )

        results.sort(key=lambda x: (x["box"][2] - x["box"][0]) * (x["box"][3] - x["box"][1]), reverse=True)
        return results[:max_faces]

    @staticmethod
    def _similarity_transform(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
        """用 OpenCV estimateAffinePartial2D 做相似变换。"""
        M, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
        if M is None:
            # 退化：仅裁剪缩放
            return np.array([[1.0, 0, 0], [0, 1.0, 0]], dtype=np.float32)
        return M.astype(np.float32)
