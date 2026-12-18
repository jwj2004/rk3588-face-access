"""ImageFolder 风格人脸数据集（每人一文件夹）。"""

from __future__ import annotations

import random
import zlib
from pathlib import Path

import cv2
import numpy as np
from torch.utils.data import Dataset
from torchvision import transforms

from configs.config import FACE_SIZE
from utils.io_utils import imread_unicode


def build_transform(train: bool = True, image_size: int = FACE_SIZE):
    if train:
        # 中等增强：过强擦除/几何扰动在欠拟合时会拖慢 ArcFace 收敛
        return transforms.Compose(
            [
                transforms.ToPILImage(),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),
                transforms.RandomAffine(degrees=8, translate=(0.04, 0.04), scale=(0.96, 1.04), fill=0),
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.RandomErasing(p=0.1, scale=(0.02, 0.08), value=0),
                transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
            ]
        )
    return transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ]
    )


class FaceFolderDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        transform=None,
        min_images: int = 1,
        max_classes: int = 0,
        max_images: int = 0,
        seed: int = 42,
    ):
        """
        min_images: 每人至少多少张才纳入（LFW 大量仅 1 张，分类训练建议 >=2）
        max_classes: >0 时限制身份数；优先保留样本更多的人
        max_images: >0 时限制总图片数（简历项目建议 2万~5万）
        seed: 子集抽样可复现
        """
        self.root = Path(root)
        self.transform = transform or build_transform(True)
        self.min_images = max(1, int(min_images))
        self.max_classes = max(0, int(max_classes))
        self.max_images = max(0, int(max_images))
        self.seed = int(seed)
        self.samples: list[tuple[Path, int]] = []
        self.classes: list[str] = []

        if not self.root.exists():
            raise FileNotFoundError(f"数据集目录不存在: {self.root}")

        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        persons = sorted([p for p in self.root.iterdir() if p.is_dir()])
        kept: list[tuple[str, list[Path]]] = []
        for person in persons:
            imgs = [f for f in person.iterdir() if f.is_file() and f.suffix.lower() in exts]
            if len(imgs) >= self.min_images:
                kept.append((person.name, sorted(imgs)))

        # 样本多的身份优先，同数量按名字稳定排序
        kept.sort(key=lambda x: (-len(x[1]), x[0]))

        if self.max_classes > 0 and len(kept) > self.max_classes:
            # 在“样本多”的前 2*max_classes 候选里按 seed 抽，兼顾质量与可复现
            pool = kept[: min(len(kept), max(self.max_classes * 2, self.max_classes))]
            rng = random.Random(self.seed)
            kept = rng.sample(pool, self.max_classes)
            kept.sort(key=lambda x: (-len(x[1]), x[0]))

        # 按身份均匀限流，避免被少数“超多样本”身份占满额度
        if self.max_images > 0:
            total = sum(len(imgs) for _, imgs in kept)
            if total > self.max_images:
                n = len(kept)
                base = max(self.min_images, self.max_images // n)
                selected: list[tuple[str, list[Path]]] = []
                used = 0
                for i, (name, imgs) in enumerate(kept):
                    remain_slots = n - i
                    remain_budget = self.max_images - used
                    # 给后面身份预留至少 min_images
                    reserve = self.min_images * max(0, remain_slots - 1)
                    allow = max(self.min_images, min(len(imgs), base, remain_budget - reserve))
                    if remain_slots == 1:
                        allow = min(len(imgs), remain_budget)
                    allow = max(0, min(len(imgs), allow, remain_budget))
                    if allow < self.min_images:
                        continue
                    if allow < len(imgs):
                        rng = random.Random(self.seed + (zlib.adler32(name.encode("utf-8")) % 100000))
                        imgs = sorted(rng.sample(imgs, allow))
                    selected.append((name, imgs))
                    used += len(imgs)
                    if used >= self.max_images:
                        break
                kept = selected

        self.classes = [n for n, _ in kept]
        class_to_idx = {n: i for i, n in enumerate(self.classes)}
        for name, imgs in kept:
            for img in imgs:
                self.samples.append((img, class_to_idx[name]))

        if not self.samples:
            raise RuntimeError(
                f"未找到图像: {self.root} "
                f"(min_images={self.min_images}, max_classes={self.max_classes}, max_images={self.max_images})"
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        img = imread_unicode(path)
        if img is None:
            img = np.zeros((FACE_SIZE, FACE_SIZE, 3), dtype=np.uint8)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        tensor = self.transform(rgb)
        return tensor, label


class FaceSamplesView(Dataset):
    """同一批 samples，换 transform（训练增强 / 验证无增强）。"""

    def __init__(self, base: FaceFolderDataset, indices, transform):
        self.base = base
        self.indices = list(indices)
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index: int):
        path, label = self.base.samples[self.indices[index]]
        img = imread_unicode(path)
        if img is None:
            img = np.zeros((FACE_SIZE, FACE_SIZE, 3), dtype=np.uint8)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return self.transform(rgb), label
