"""检测对齐 → ECA-ResNet18 特征 → 1:N 比对。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torchvision import transforms

from configs.config import DEFAULT_WEIGHTS, FACE_SIZE, FEATURE_DIM, MATCH
from models.factory import build_model, load_backbone
from models.mtcnn_align import FaceAligner
from recognition.matcher import match_1n


class FacePipeline:
    def __init__(self, weights_path: str | Path | None = None, device: str | None = None):
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.weights_path = Path(weights_path) if weights_path else DEFAULT_WEIGHTS
        self.aligner = FaceAligner(device=str(self.device))
        self.model = None
        self.ready = False
        self.transform = transforms.Compose(
            [
                transforms.ToPILImage(),
                transforms.Resize((FACE_SIZE, FACE_SIZE)),
                transforms.ToTensor(),
                transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
            ]
        )
        self._load()

    def _load(self):
        if self.weights_path.exists():
            self.model = load_backbone(self.weights_path, map_location=self.device)
            self.ready = True
        else:
            # 未微调时用 ImageNet 初始化骨干，便于先打通业务链路
            self.model = build_model(num_classes=None, pretrained=True)
            self.ready = False
        self.model.to(self.device).eval()

    @torch.no_grad()
    def embed(self, face_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        tensor = self.transform(rgb).unsqueeze(0).to(self.device)
        feat = self.model(tensor, return_feat=True)
        if isinstance(feat, tuple):
            feat = feat[0]
        vec = feat.squeeze(0).detach().cpu().numpy().astype(np.float32)
        if vec.shape[0] != FEATURE_DIM:
            raise RuntimeError(f"特征维度异常: {vec.shape}")
        return vec

    def analyze(
        self,
        image_bgr: np.ndarray,
        gallery_features: list[np.ndarray],
        gallery_meta: list[dict[str, Any]],
        threshold: float | None = None,
        max_faces: int = 3,
    ) -> dict[str, Any]:
        faces = self.aligner.detect_and_align(image_bgr, max_faces=max_faces)
        detections = []
        for face in faces:
            feat = self.embed(face["face"])
            match = match_1n(
                feat,
                gallery_features,
                gallery_meta,
                threshold=threshold or MATCH["threshold"],
            )
            detections.append(
                {
                    "box": face["box"],
                    "det_score": face["score"],
                    "quality": face["quality"],
                    "center": face["center"],
                    "feature": feat,
                    **match,
                }
            )
        return {
            "model_ready": self.ready,
            "face_count": len(detections),
            "detections": detections,
        }


_pipeline: FacePipeline | None = None


def get_pipeline(weights_path: str | Path | None = None) -> FacePipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = FacePipeline(weights_path=weights_path)
    return _pipeline
