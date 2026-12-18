"""facenet-pytorch InceptionResnetV1 (VGGFace2) + ArcFace 微调头。"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from facenet_pytorch import InceptionResnetV1

from models.arcface import ArcMarginProduct


class FaceNetArcFace(nn.Module):
    """预训练人脸骨干 → L2 特征；训练时接 ArcFace。"""

    def __init__(
        self,
        embedding_dim: int = 512,
        num_classes: int | None = None,
        pretrained: bool = True,
        head: str = "arcface",
        arcface_s: float = 30.0,
        arcface_m: float = 0.50,
        freeze_backbone: bool = False,
    ):
        super().__init__()
        self.head_type = head
        self.embedding_dim = embedding_dim
        weights = "vggface2" if pretrained else None
        self.backbone = InceptionResnetV1(pretrained=weights, classify=False)
        # facenet 输出 512；若目标维度不同则投影
        self.proj = (
            nn.Identity()
            if embedding_dim == 512
            else nn.Sequential(nn.Linear(512, embedding_dim), nn.BatchNorm1d(embedding_dim))
        )
        self.classifier = None
        if num_classes:
            if head == "arcface":
                self.classifier = ArcMarginProduct(
                    embedding_dim, num_classes, s=arcface_s, m=arcface_m
                )
            else:
                self.classifier = nn.Linear(embedding_dim, num_classes)
        if freeze_backbone:
            self.set_backbone_frozen(True)

    def set_backbone_frozen(self, frozen: bool = True):
        for p in self.backbone.parameters():
            p.requires_grad = not frozen
        self.backbone.eval() if frozen else self.backbone.train()

    def forward(self, x, labels=None, return_feat: bool = True):
        feat = self.backbone(x)
        feat = self.proj(feat)
        feat = F.normalize(feat, p=2, dim=1)
        if self.classifier is not None:
            if isinstance(self.classifier, ArcMarginProduct):
                logits = self.classifier(feat, labels)
            else:
                logits = self.classifier(feat)
            if return_feat:
                return feat, logits
            return logits
        return feat


def build_facenet_model(
    num_classes: int | None = None,
    embedding_dim: int = 512,
    pretrained: bool = True,
    head: str = "arcface",
    arcface_s: float = 30.0,
    arcface_m: float = 0.50,
    freeze_backbone: bool = False,
) -> FaceNetArcFace:
    return FaceNetArcFace(
        embedding_dim=embedding_dim,
        num_classes=num_classes,
        pretrained=pretrained,
        head=head,
        arcface_s=arcface_s,
        arcface_m=arcface_m,
        freeze_backbone=freeze_backbone,
    )


def load_facenet_backbone(weights_path: str | Path, map_location="cpu") -> FaceNetArcFace:
    path = Path(weights_path)
    ckpt = torch.load(str(path), map_location=map_location)
    num_classes = ckpt.get("num_classes") if isinstance(ckpt, dict) else None
    head = ckpt.get("head", "arcface") if isinstance(ckpt, dict) else "arcface"
    emb = int(ckpt.get("embedding_dim", 512)) if isinstance(ckpt, dict) else 512
    model = build_facenet_model(
        num_classes=num_classes, embedding_dim=emb, pretrained=False, head=head
    )
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state, strict=False)
    return model
