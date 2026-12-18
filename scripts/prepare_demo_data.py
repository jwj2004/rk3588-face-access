"""生成小规模演示人脸目录（随机几何脸），用于先跑通训练/业务链路。

正式实验请改用 CASIA-WebFace 对齐数据。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from configs.config import DEMO_DIR, FACE_SIZE


def synth_face(seed: int, size: int = FACE_SIZE) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((size, size, 3), 180, dtype=np.uint8)
    img[:] = rng.integers(60, 200, size=3, dtype=np.uint8)
    # 脸椭圆
    color = tuple(int(x) for x in rng.integers(80, 220, size=3))
    cv2.ellipse(img, (size // 2, size // 2), (size // 3, size // 2 - 8), 0, 0, 360, color, -1)
    # 眼睛嘴巴
    cv2.circle(img, (size // 2 - 18, size // 2 - 10), 5, (20, 20, 20), -1)
    cv2.circle(img, (size // 2 + 18, size // 2 - 10), 5, (20, 20, 20), -1)
    cv2.ellipse(img, (size // 2, size // 2 + 22), (14, 8), 0, 0, 180, (40, 40, 40), 2)
    noise = rng.normal(0, 8, img.shape).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return img


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--persons", type=int, default=20)
    parser.add_argument("--images-per-person", type=int, default=30)
    parser.add_argument("--out", type=str, default=str(DEMO_DIR))
    args = parser.parse_args()

    out = Path(args.out)
    if out.exists():
        # 清空旧演示数据
        for p in out.glob("*"):
            if p.is_dir():
                for f in p.glob("*"):
                    f.unlink()
                p.rmdir()

    out.mkdir(parents=True, exist_ok=True)
    idx = 0
    for i in range(args.persons):
        name = f"person_{i:03d}"
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        for j in range(args.images_per_person):
            img = synth_face(seed=i * 1000 + j)
            path = d / f"{j:03d}.jpg"
            cv2.imencode(".jpg", img)[1].tofile(str(path))
            idx += 1
    print(f"演示集已生成: {out} | persons={args.persons} images={idx}")
    print("训练: python train/train.py --data data/demo --epochs 5 --batch-size 32")


if __name__ == "__main__":
    main()
