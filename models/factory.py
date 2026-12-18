"""统一构建 / 加载人脸识别骨干。"""

from __future__ import annotations

from pathlib import Path

import torch

from models.eca_resnet import build_model as build_eca
from models.eca_resnet import load_backbone as load_eca
from models.facenet_arc import build_facenet_model, load_facenet_backbone


def build_model(
    backbone: str = "eca",
    num_classes: int | None = None,
    embedding_dim: int | None = None,
    pretrained: bool = True,
    head: str = "arcface",
    arcface_s: float = 30.0,
    arcface_m: float = 0.50,
    freeze_backbone: bool = False,
):
    backbone = (backbone or "eca").lower()
    if backbone in {"facenet", "facenet_vggface2", "vggface2"}:
        emb = 512 if embedding_dim is None else embedding_dim
        return build_facenet_model(
            num_classes=num_classes,
            embedding_dim=emb,
            pretrained=pretrained,
            head=head,
            arcface_s=arcface_s,
            arcface_m=arcface_m,
            freeze_backbone=freeze_backbone,
        )
    emb = 128 if embedding_dim is None else embedding_dim
    return build_eca(
        num_classes=num_classes,
        embedding_dim=emb,
        pretrained=pretrained,
        head=head,
        arcface_s=arcface_s,
        arcface_m=arcface_m,
    )


def load_backbone(weights_path: str | Path, map_location="cpu"):
    path = Path(weights_path)
    ckpt = torch.load(str(path), map_location=map_location)
    backbone = "eca"
    if isinstance(ckpt, dict):
        backbone = str(ckpt.get("backbone", "eca")).lower()
    if backbone in {"facenet", "facenet_vggface2", "vggface2"}:
        return load_facenet_backbone(path, map_location=map_location)
    return load_eca(path, map_location=map_location)
