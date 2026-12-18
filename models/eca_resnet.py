"""嵌入 ECA 通道注意力的 ResNet18，输出 128 维人脸特征。"""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights

from models.arcface import ArcMarginProduct


class ECALayer(nn.Module):
    """Efficient Channel Attention (Wang et al., CVPR 2020)."""

    def __init__(self, channels: int, gamma: int = 2, b: int = 1):
        super().__init__()
        t = int(abs((math.log2(channels) + b) / gamma))
        k = t if t % 2 else t + 1
        k = max(3, k)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=(k - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.avg_pool(x)
        y = self.conv(y.squeeze(-1).transpose(-1, -2))
        y = self.sigmoid(y.transpose(-1, -2).unsqueeze(-1))
        return x * y.expand_as(x)


class ECABasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.eca = ECALayer(planes)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.eca(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out = self.relu(out + identity)
        return out


class ECAResNet18(nn.Module):
    """ResNet18 + ECA，embedding_dim 默认 128。"""

    def __init__(
        self,
        embedding_dim: int = 128,
        num_classes: int | None = None,
        pretrained: bool = True,
        head: str = "arcface",
        arcface_s: float = 30.0,
        arcface_m: float = 0.50,
    ):
        super().__init__()
        self.head_type = head
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        try:
            backbone = resnet18(weights=weights)
        except TypeError:
            backbone = resnet18(pretrained=pretrained)

        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
        )
        # 用带 ECA 的 block 替换 layer1-4（从预训练权重拷贝卷积参数）
        self.layer1 = self._make_layer(64, 64, 2, stride=1)
        self.layer2 = self._make_layer(64, 128, 2, stride=2)
        self.layer3 = self._make_layer(128, 256, 2, stride=2)
        self.layer4 = self._make_layer(256, 512, 2, stride=2)
        self._copy_layer_weights(backbone.layer1, self.layer1)
        self._copy_layer_weights(backbone.layer2, self.layer2)
        self._copy_layer_weights(backbone.layer3, self.layer3)
        self._copy_layer_weights(backbone.layer4, self.layer4)

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.embedding = nn.Sequential(
            nn.Linear(512, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
        )
        self.classifier = None
        if num_classes:
            if head == "arcface":
                self.classifier = ArcMarginProduct(
                    embedding_dim, num_classes, s=arcface_s, m=arcface_m
                )
            else:
                self.classifier = nn.Linear(embedding_dim, num_classes)

    def _make_layer(self, inplanes, planes, blocks, stride):
        downsample = None
        if stride != 1 or inplanes != planes:
            downsample = nn.Sequential(
                nn.Conv2d(inplanes, planes, 1, stride=stride, bias=False),
                nn.BatchNorm2d(planes),
            )
        layers = [ECABasicBlock(inplanes, planes, stride, downsample)]
        for _ in range(1, blocks):
            layers.append(ECABasicBlock(planes, planes))
        return nn.Sequential(*layers)

    @staticmethod
    def _copy_layer_weights(src: nn.Module, dst: nn.Module):
        src_sd = src.state_dict()
        dst_sd = dst.state_dict()
        mapped = {}
        for k, v in src_sd.items():
            if k in dst_sd and dst_sd[k].shape == v.shape:
                mapped[k] = v
        dst.load_state_dict(mapped, strict=False)

    def forward(self, x, labels=None, return_feat: bool = True):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.pool(x).flatten(1)
        feat = self.embedding(x)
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


def build_model(
    num_classes: int | None = None,
    embedding_dim: int = 128,
    pretrained: bool = True,
    head: str = "arcface",
    arcface_s: float = 30.0,
    arcface_m: float = 0.50,
) -> ECAResNet18:
    return ECAResNet18(
        embedding_dim=embedding_dim,
        num_classes=num_classes,
        pretrained=pretrained,
        head=head,
        arcface_s=arcface_s,
        arcface_m=arcface_m,
    )


def load_backbone(weights_path: str | Path, map_location="cpu") -> ECAResNet18:
    path = Path(weights_path)
    ckpt = torch.load(str(path), map_location=map_location)
    num_classes = ckpt.get("num_classes") if isinstance(ckpt, dict) else None
    head = ckpt.get("head", "arcface") if isinstance(ckpt, dict) else "arcface"
    model = build_model(num_classes=num_classes, pretrained=False, head=head)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    # 推理时可不需要 classifier
    model.load_state_dict(state, strict=False)
    return model
