"""数据集分析 + 训练监控（不占 GPU），默认端口 8003。"""

from __future__ import annotations

import json
import os
import random
import re
import sys
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs.config import (
    CASIA_COUNTS,
    CASIA_REPORT,
    CASIA_WEBFACE_DIR,
    CHECKPOINT_DIR,
)

FRONTEND_DIR = ROOT / "frontend"
TERMINALS_DIR = Path(r"C:\Users\86133\.cursor\projects\e-materials\terminals")

ITER_RE = re.compile(
    r"Epoch\s*\[(\d+)\]\s*Iter\s*\[(\d+)/(\d+)\]\s*loss=([\d.]+)\s*acc=([\d.]+)"
)
EPOCH_RE = re.compile(
    r"Epoch\s+(\d+)/(\d+)\s+train_loss=([\d.]+)\s+acc=([\d.]+)\s+val_loss=([\d.]+)\s+acc=([\d.]+)"
)
BEST_RE = re.compile(r"best\s*->|best_acc=", re.I)
DONE_RE = re.compile(r"训练完成")
DEVICE_RE = re.compile(r"Device:\s*(\S+)")
DATA_RE = re.compile(r"Data:\s*(\S+)")
CLASS_RE = re.compile(r"classes=(\d+)\s+images=(\d+)")

app = FastAPI(title="Face CNN Studio", version="1.1.0")


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return ""


def _find_log() -> Path | None:
    if not TERMINALS_DIR.exists():
        return None
    cands = []
    for p in TERMINALS_DIR.glob("*.txt"):
        try:
            text = _read(p)
        except Exception:
            continue
        head = text[:8000]
        if "train.py" not in head:
            continue
        if not any(k in head for k in ("CASIA-WebFace", "casia", "lfw_funneled", "face_CNN")):
            continue
        if "status: failed" in head or "status: succeeded" in head:
            continue
        if "Traceback (most recent call last):" in text and "status: running" not in head:
            continue
        running = "status: running" in head
        has_progress = "Epoch [" in text or "train_loss=" in text
        # 更偏好 CASIA 训练日志
        prefer = 1 if ("CASIA-WebFace" in head or "CASIA" in head) else 0
        cands.append((running, prefer, has_progress, p.stat().st_mtime, p))
    if not cands:
        return None
    cands.sort(key=lambda x: (x[0], x[1], x[2], x[3]), reverse=True)
    return cands[0][4]


def _parse(text: str) -> dict:
    body = []
    for ln in text.splitlines():
        s = ln.strip()
        if not s:
            continue
        if s.startswith(
            (
                "---",
                "pid:",
                "cwd:",
                "command:",
                "title:",
                "status:",
                "started_at:",
                "running_for_ms:",
                "exit_code:",
                "elapsed_ms:",
                "ended_at:",
            )
        ):
            continue
        body.append(s)

    device = data = None
    classes = images = None
    iters, epochs = [], []
    best_hits = 0
    done = False

    for ln in body:
        m = DEVICE_RE.search(ln)
        if m:
            device = m.group(1)
        m = DATA_RE.search(ln)
        if m:
            data = m.group(1)
        m = CLASS_RE.search(ln)
        if m:
            classes, images = int(m.group(1)), int(m.group(2))
        m = ITER_RE.search(ln)
        if m:
            iters.append(
                {
                    "epoch": int(m.group(1)),
                    "iter": int(m.group(2)),
                    "iters_per_epoch": int(m.group(3)),
                    "loss": float(m.group(4)),
                    "acc": float(m.group(5)),
                    "raw": ln,
                }
            )
        m = EPOCH_RE.search(ln)
        if m:
            epochs.append(
                {
                    "epoch": int(m.group(1)),
                    "total_epochs": int(m.group(2)),
                    "train_loss": float(m.group(3)),
                    "train_acc": float(m.group(4)),
                    "val_loss": float(m.group(5)),
                    "val_acc": float(m.group(6)),
                    "raw": ln,
                }
            )
        if BEST_RE.search(ln):
            best_hits += 1
        if DONE_RE.search(ln):
            done = True

    latest_iter = iters[-1] if iters else None
    latest_epoch = epochs[-1] if epochs else None
    total_epochs = latest_epoch["total_epochs"] if latest_epoch else 10

    if latest_iter:
        epoch = latest_iter["epoch"]
        it = latest_iter["iter"]
        ip = latest_iter["iters_per_epoch"]
        percent = round(
            min(100.0, ((epoch - 1) + it / max(ip, 1)) / max(total_epochs, 1) * 100), 2
        )
    elif latest_epoch:
        percent = round(latest_epoch["epoch"] / max(total_epochs, 1) * 100, 2)
        epoch = latest_epoch["epoch"]
        it = ip = None
    else:
        percent = 0.0
        epoch = it = ip = None

    return {
        "device": device,
        "data": data,
        "classes": classes,
        "images": images,
        "epoch": epoch,
        "iter": it,
        "iters_per_epoch": ip,
        "total_epochs": total_epochs,
        "percent": percent,
        "latest_loss": latest_iter["loss"] if latest_iter else None,
        "latest_acc": latest_iter["acc"] if latest_iter else None,
        "latest_train_loss": latest_epoch["train_loss"] if latest_epoch else None,
        "latest_train_acc": latest_epoch["train_acc"] if latest_epoch else None,
        "latest_val_loss": latest_epoch["val_loss"] if latest_epoch else None,
        "latest_val_acc": latest_epoch["val_acc"] if latest_epoch else None,
        "best_updates": best_hits,
        "done": done,
        "loss_series": [
            {
                "step": i,
                "epoch": x["epoch"],
                "iter": x["iter"],
                "loss": x["loss"],
                "acc": x["acc"],
            }
            for i, x in enumerate(iters[-200:])
        ],
        "recent_logs": body[-60:],
    }


def _ckpt():
    best = CHECKPOINT_DIR / "eca_resnet18_best.pth"
    last = CHECKPOINT_DIR / "eca_resnet18_last.pth"
    out = {}
    for name, path in (("best", best), ("last", last)):
        if path.exists() and path.stat().st_size > 0:
            out[name] = {
                "size_mb": round(path.stat().st_size / 1024 / 1024, 2),
                "mtime": datetime.fromtimestamp(path.stat().st_mtime).isoformat(
                    timespec="seconds"
                ),
            }
        else:
            out[name] = None
    return out


@app.get("/api/train/status")
def status():
    log = _find_log()
    text = _read(log) if log else ""
    parsed = _parse(text)
    running = bool(log) and ("status: running" in _read(log)[:8000]) and not parsed["done"]
    parsed.update(
        {
            "source": str(log) if log else None,
            "running": running or (parsed["latest_loss"] is not None and not parsed["done"]),
            "checkpoints": _ckpt(),
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        }
    )
    return parsed


@app.get("/api/dataset/report")
def dataset_report():
    if not CASIA_REPORT.exists():
        raise HTTPException(404, "尚未生成 casia_report.json，请先运行分析脚本")
    data = json.loads(CASIA_REPORT.read_text(encoding="utf-8"))
    # 附带可访问的样例 URL
    gallery = []
    root = Path(data.get("root") or CASIA_WEBFACE_DIR)
    rng = random.Random(7)
    # 从 top / bottom / 随机身份各抽若干张
    pick_ids = []
    for item in data.get("top_identities", [])[:6]:
        pick_ids.append(item["id"])
    for item in data.get("bottom_identities", [])[:4]:
        pick_ids.append(item["id"])
    # 再随机补一些
    if root.exists():
        dirs = [p.name for p in root.iterdir() if p.is_dir()]
        if dirs:
            pick_ids.extend(rng.sample(dirs, min(12, len(dirs))))
    seen = set()
    for pid in pick_ids:
        if pid in seen:
            continue
        seen.add(pid)
        d = root / pid
        if not d.is_dir():
            continue
        imgs = [f for f in d.iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        if not imgs:
            continue
        f = rng.choice(imgs)
        gallery.append(
            {
                "id": pid,
                "count": len(imgs),
                "url": f"/media/casia/{pid}/{f.name}",
            }
        )
        if len(gallery) >= 24:
            break
    data["gallery"] = gallery
    data["verdict"] = (
        "可用"
        if data.get("num_identities", 0) >= 10000 and data.get("num_images", 0) >= 400000
        else "需复核"
    )
    return data


@app.get("/api/dataset/counts")
def dataset_counts():
    if not CASIA_COUNTS.exists():
        raise HTTPException(404, "缺少 casia_counts.json")
    return json.loads(CASIA_COUNTS.read_text(encoding="utf-8"))


@app.get("/media/casia/{person_id}/{filename}")
def media_casia(person_id: str, filename: str):
    # 防止路径穿越
    if "/" in person_id or "\\" in person_id or ".." in person_id or ".." in filename:
        raise HTTPException(400, "非法路径")
    path = CASIA_WEBFACE_DIR / person_id / filename
    if not path.exists():
        raise HTTPException(404, "图片不存在")
    return FileResponse(path)


@app.get("/")
def home():
    return FileResponse(FRONTEND_DIR / "dataset.html")


@app.get("/dataset")
def dataset_page():
    return FileResponse(FRONTEND_DIR / "dataset.html")


@app.get("/train")
def train_page():
    return FileResponse(FRONTEND_DIR / "train.html")


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


def run():
    import uvicorn

    port = int(os.getenv("FACE_TRAIN_PORT", "8003"))
    uvicorn.run("backend.train_monitor:app", host="127.0.0.1", port=port, reload=False)


if __name__ == "__main__":
    run()
