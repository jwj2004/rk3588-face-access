"""全局配置。"""

from __future__ import annotations

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
CASIA_DIR = DATA_DIR / "casia_webface"
# 已下载的完整 CASIA-WebFace（身份文件夹结构）
CASIA_WEBFACE_DIR = ROOT_DIR / "CASIA-WebFace"
DEMO_DIR = DATA_DIR / "demo"
LFW_DIR = ROOT_DIR / "lfw_funneled"  # LFW Funneled
CHECKPOINT_DIR = ROOT_DIR / "outputs" / "checkpoints"
OUTPUT_DIR = ROOT_DIR / "outputs"
UPLOAD_DIR = ROOT_DIR / "uploads"
LOG_DIR = ROOT_DIR / "logs"
CASIA_REPORT = OUTPUT_DIR / "casia_report.json"
CASIA_COUNTS = OUTPUT_DIR / "casia_counts.json"

for d in (CASIA_DIR, DEMO_DIR, CHECKPOINT_DIR, UPLOAD_DIR, LOG_DIR, OUTPUT_DIR):
    d.mkdir(parents=True, exist_ok=True)

FEATURE_DIM = 512  # FaceNet(VGGFace2) 默认特征维；旧 128 维库需重新注册
FACE_SIZE = 160  # FaceNet 预训练输入尺寸
DEFAULT_WEIGHTS = CHECKPOINT_DIR / "eca_resnet18_best.pth"

# 比对
MATCH = {
    "threshold": 0.55,       # 余弦相似度阈值
    "margin": 0.08,          # top1-top2 间隔过滤
    "quality_min": 40.0,     # 拉普拉斯清晰度下限
}

# 多帧简易活体 / 稳定性过滤
LIVENESS = {
    "window": 5,             # 连续帧窗口
    "min_hits": 3,           # 至少命中次数
    "max_center_jitter": 35, # 人脸中心抖动上限（像素）
}

TRAIN = {
    # FaceNet(VGGFace2) 预训练微调：先冻骨干再解冻，主看 LFW
    "backbone": "facenet",
    "epochs": 12,
    "batch_size": 32,
    "lr": 1e-3,              # ArcFace 头
    "backbone_lr": 1e-4,     # 骨干低学习率
    "weight_decay": 5e-4,
    "momentum": 0.9,
    "num_workers": 2,
    "embedding_dim": FEATURE_DIM,
    "image_size": FACE_SIZE,
    "min_images": 15,
    "max_classes": 800,
    "max_images": 30000,
    "seed": 42,
    "head": "arcface",
    "arcface_s": 30.0,
    "arcface_m": 0.40,
    "optim": "adamw",
    "warmup_epochs": 1,
    "freeze_epochs": 3,
    "label_smoothing": 0.05,
    "grad_clip": 5.0,
    "amp": True,
    "tag": "vggface2",
}

DB = {
    "dialect": os.getenv("FACE_DB_DIALECT", "sqlite"),
    "sqlite_path": str(ROOT_DIR / "face_access.db"),
    "mysql_host": os.getenv("MYSQL_HOST", "127.0.0.1"),
    "mysql_port": int(os.getenv("MYSQL_PORT", "3306")),
    "mysql_user": os.getenv("MYSQL_USER", "face"),
    "mysql_password": os.getenv("MYSQL_PASSWORD", "face123456"),
    "mysql_database": os.getenv("MYSQL_DATABASE", "face_access"),
}

MQTT = {
    "enabled": os.getenv("FACE_MQTT_ENABLED", "0") == "1",
    "host": os.getenv("MQTT_HOST", "127.0.0.1"),
    "port": int(os.getenv("MQTT_PORT", "1883")),
    "topic_door": os.getenv("MQTT_TOPIC_DOOR", "access/door/open"),
    "client_id": "face_cnn_access",
}

API = {
    "host": "0.0.0.0",
    "port": int(os.getenv("FACE_API_PORT", "8002")),
    "title": "人脸识别门禁系统",
}

# InsightFace 对齐版 CASIA-WebFace（112x112, mxnet .rec）
CASIA_GDRIVE_ID = "1KxNCrXzln0lal3N4JiYl9cFOIhT78y1l"
CASIA_ZIP_NAME = "faces_webface_112x112.zip"
