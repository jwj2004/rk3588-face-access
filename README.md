# 项目3：基于 RK3588 的企业智能门禁与身份核验系统

面向企业办公区域的人员身份核验与通行管理：端侧人脸检测对齐 + ArcFace/改进 CNN 特征提取完成本地 1:N 核验，服务端负责人员与权限集中管理，MQTT 联动门禁。

> 对应简历「项目3：基于 RK3588 的企业智能门禁与身份核验系统（2025.08—2025.12）」  
> 本目录为 `face_CNN` 的联接；训练好的权重在 `outputs/checkpoints/`。

## 已训练人脸模型（可直接用于核验）

| 权重文件 | 说明 |
|---------|------|
| `outputs/checkpoints/facenet_vggface2_best.pth` | FaceNet(VGGFace2) 微调最佳（推荐） |
| `outputs/checkpoints/eca_resnet18_best.pth` | ECA-ResNet18 最佳 |
| `outputs/checkpoints/eca_resnet18_1000v2_best.pth` | 1000 类增强版最佳 |
| `outputs/checkpoints/eca_resnet18_2000_best.pth` | 2000 类版本最佳 |

默认配置见 `configs/config.py` 的 `DEFAULT_WEIGHTS`。

MTCNN 检测对齐 + ECA-ResNet18 / FaceNet 特征 + 余弦/间隔 1:N 比对，打通注册、权限、RFID 双因子、MQTT 开门、日志查询。

## 数据集

### 已接入：LFW Funneled（推荐当前使用）

路径：`lfw_funneled/`（约 5749 人 / 13233 张，含 `pairs.txt`）

```bash
# 训练（自动过滤仅 1 张图的身份，默认 min_images=2）
python train/train.py --data lfw_funneled --epochs 20 --batch-size 32

# LFW pairs 验证准确率
python train/evaluate_lfw.py --weights outputs/checkpoints/eca_resnet18_best.pth
```

### CASIA-WebFace

**不能官网无门槛一键直下。** 可用 `scripts/download_casia.py` 试 InsightFace 网盘镜像；失败则手动下载。  
无 CASIA 时，用 LFW 训练 + pairs 评测即可支撑简历项目演示。

## 快速开始

```bash
cd face_CNN
pip install -r requirements.txt
set PYTHONPATH=%cd%

# 1) 用已放入的 LFW 训练
python train/train.py --data lfw_funneled --epochs 20 --batch-size 32

# 2) 启动服务
set FACE_DB_DIALECT=sqlite
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8002
```

浏览器：http://127.0.0.1:8002

## 核心模块

1. `models/mtcnn_align.py` — MTCNN 三级级联 + 5 点仿射对齐 + 清晰度过滤  
2. `models/eca_resnet.py` — ResNet18 + ECA，输出 128 维 L2 特征  
3. `recognition/matcher.py` — 余弦相似度 1:N + 阈值/间隔  
4. `backend/liveness.py` — 多帧一致性简易活体/防抖  
5. `backend/mqtt_client.py` — MQTT 开门（无 broker 时写本地日志）  
6. `backend/app.py` — 注册/核验/RFID 双因子/日志  

## Docker

```bash
docker compose up -d --build
```

API: `8002`，MySQL: `3307`，MQTT: `1883`
