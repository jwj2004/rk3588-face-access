"""在 OpenCV 图上绘制中文（Pillow + 系统字体）。"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

_FONT_CANDIDATES = [
    Path(r"C:\Windows\Fonts\msyh.ttc"),
    Path(r"C:\Windows\Fonts\msyhbd.ttc"),
    Path(r"C:\Windows\Fonts\simhei.ttf"),
    Path(r"C:\Windows\Fonts\simsun.ttc"),
]
_font_cache: dict[int, ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}


def _font(size: int = 22):
    size = int(size)
    if size in _font_cache:
        return _font_cache[size]
    for path in _FONT_CANDIDATES:
        if path.exists():
            try:
                font = ImageFont.truetype(str(path), size=size)
                _font_cache[size] = font
                return font
            except Exception:
                continue
    font = ImageFont.load_default()
    _font_cache[size] = font
    return font


def put_text_cn(
    image_bgr: np.ndarray,
    text: str,
    org: tuple[int, int],
    color: tuple[int, int, int] = (0, 255, 160),
    size: int = 22,
    stroke: int = 2,
) -> np.ndarray:
    """org 为左下角基准（贴近 cv2.putText 习惯）。"""
    if image_bgr is None or not text:
        return image_bgr
    x, y = int(org[0]), int(org[1])
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil)
    font = _font(size)
    # Pillow 用左上角；按文字高度上移
    bbox = draw.textbbox((0, 0), text, font=font, stroke_width=stroke)
    th = bbox[3] - bbox[1]
    draw.text(
        (x, max(0, y - th)),
        text,
        font=font,
        fill=(int(color[2]), int(color[1]), int(color[0])),
        stroke_width=stroke,
        stroke_fill=(0, 0, 0),
    )
    image_bgr[:, :, :] = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
    return image_bgr
