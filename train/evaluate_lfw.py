"""LFW pairs 验证准确率（简历中的 1:1 测试口径）。

pairs.txt 格式：
  第一行: n_folds n_pairs_per_fold
  同人: name idx1 idx2
  异人: name1 idx1 name2 idx2
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision import transforms
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from configs.config import DEFAULT_WEIGHTS, FACE_SIZE, FEATURE_DIM, LFW_DIR
from models.factory import load_backbone
from utils.io_utils import imread_unicode


def parse_pairs(pairs_path: Path, root: Path):
    lines = [ln.strip() for ln in pairs_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    header = lines[0].split()
    n_folds, n_pp = int(header[0]), int(header[1])
    pairs = []
    i = 1
    for _ in range(n_folds):
        # same
        for _ in range(n_pp):
            name, a, b = lines[i].split()
            i += 1
            p1 = root / name / f"{name}_{int(a):04d}.jpg"
            p2 = root / name / f"{name}_{int(b):04d}.jpg"
            pairs.append((p1, p2, 1))
        # diff
        for _ in range(n_pp):
            n1, a, n2, b = lines[i].split()
            i += 1
            p1 = root / n1 / f"{n1}_{int(a):04d}.jpg"
            p2 = root / n2 / f"{n2}_{int(b):04d}.jpg"
            pairs.append((p1, p2, 0))
    return pairs


def embed_image(model, path: Path, transform, device, cache: dict):
    key = str(path)
    if key in cache:
        return cache[key]
    img = imread_unicode(path)
    if img is None:
        feat = np.zeros((FEATURE_DIM,), dtype=np.float32)
        cache[key] = feat
        return feat
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    tensor = transform(rgb).unsqueeze(0).to(device)
    with torch.no_grad():
        feat = model(tensor, return_feat=True)
        if isinstance(feat, tuple):
            feat = feat[0]
    vec = feat.squeeze(0).detach().cpu().numpy().astype(np.float32)
    cache[key] = vec
    return vec


def best_accuracy(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """扫描阈值，返回最佳准确率与阈值。"""
    thresholds = np.unique(np.round(scores, 4))
    best_acc, best_t = 0.0, 0.0
    for t in thresholds:
        pred = (scores >= t).astype(np.int32)
        acc = float((pred == labels).mean())
        if acc > best_acc:
            best_acc, best_t = acc, float(t)
    return best_acc, best_t


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default=str(LFW_DIR))
    parser.add_argument("--pairs", type=str, default="")
    parser.add_argument("--weights", type=str, default=str(DEFAULT_WEIGHTS))
    args = parser.parse_args()

    root = Path(args.data)
    pairs_path = Path(args.pairs) if args.pairs else root / "pairs.txt"
    if not pairs_path.exists():
        raise SystemExit(f"找不到 pairs.txt: {pairs_path}")
    if not Path(args.weights).exists():
        raise SystemExit(f"找不到权重: {args.weights}，请先训练")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_backbone(args.weights, map_location=device).to(device).eval()
    transform = transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.Resize((FACE_SIZE, FACE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ]
    )

    pairs = parse_pairs(pairs_path, root)
    cache = {}
    scores, labels = [], []
    missing = 0
    for p1, p2, y in tqdm(pairs, desc="LFW pairs"):
        if not p1.exists() or not p2.exists():
            missing += 1
            continue
        f1 = embed_image(model, p1, transform, device, cache)
        f2 = embed_image(model, p2, transform, device, cache)
        s = float(np.dot(f1, f2) / ((np.linalg.norm(f1) + 1e-10) * (np.linalg.norm(f2) + 1e-10)))
        scores.append(s)
        labels.append(y)

    scores = np.asarray(scores, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int32)
    acc, thr = best_accuracy(scores, labels)
    print(f"pairs={len(labels)} missing={missing}")
    print(f"LFW best accuracy={acc*100:.2f}% @ threshold={thr:.4f}")


if __name__ == "__main__":
    main()
