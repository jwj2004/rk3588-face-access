"""FastAPI：注册、识别、权限、RFID 双因子、开门日志。"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import database as db
from backend.liveness import MultiFrameFilter
from backend.mqtt_client import get_door
from configs.config import API, MATCH, UPLOAD_DIR
from recognition.pipeline import get_pipeline
from utils.io_utils import imwrite_unicode
from utils.draw_text import put_text_cn

FRONTEND_DIR = ROOT / "frontend"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

db.init_db()
app = FastAPI(title=API["title"], version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_liveness = MultiFrameFilter()


def _decode(data: bytes) -> np.ndarray:
    if not data:
        raise HTTPException(400, "图片为空")
    img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "无法解析图片")
    return img


def _largest(dets):
    return max(dets, key=lambda d: (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1]))


@app.get("/api/health")
def health():
    p = get_pipeline()
    users = db.list_users()
    return {
        "status": "ok",
        "model_ready": p.ready,
        "device": str(p.device),
        "users": len(users),
        "threshold": MATCH["threshold"],
    }


@app.post("/api/detect")
async def detect(
    file: UploadFile = File(...),
    max_faces: int = Form(8),
    min_score: float = Form(0.70),
    show_rejected: bool = Form(True),
    recognize: bool = Form(True),
    threshold: float = Form(MATCH["threshold"]),
):
    """人脸检测 + 可选 1:N 识别，返回框/置信度/清晰度/身份。"""
    image = _decode(await file.read())
    h, w = image.shape[:2]
    pipe = get_pipeline()
    max_faces = max(1, min(int(max_faces), 20))
    min_score = float(min_score)
    quality_min = float(MATCH.get("quality_min", 40.0))
    threshold = float(threshold)

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    mtcnn = pipe.aligner._get_mtcnn()
    boxes, probs, landmarks = mtcnn.detect(rgb, landmarks=True)

    canvas = image.copy()
    items = []
    if boxes is not None and probs is not None:
        ranked = sorted(
            zip(boxes, probs, landmarks if landmarks is not None else [None] * len(boxes)),
            key=lambda t: float(t[1] or 0.0),
            reverse=True,
        )
        for box, prob, lm in ranked:
            if prob is None or float(prob) < min_score:
                continue
            x1, y1, x2, y2 = [int(v) for v in box]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)
            if x2 - x1 < 20 or y2 - y1 < 20:
                continue

            score = float(prob)
            quality = 0.0
            crop = image[y1:y2, x1:x2]
            if crop.size:
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                quality = float(cv2.Laplacian(gray, cv2.CV_64F).var())

            reject_reason = None
            passed = True
            if score < 0.85:
                passed = False
                reject_reason = "low_score"
            elif quality < quality_min:
                passed = False
                reject_reason = "low_quality"

            if (not passed) and (not show_rejected):
                continue

            color = (0, 200, 120) if passed else (0, 140, 255)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            label = f"#{len(items)+1} {score:.2f} q={quality:.0f}"
            if reject_reason:
                label += f" !{reject_reason}"
            put_text_cn(canvas, label, (x1, max(22, y1 - 8)), color=color, size=20)
            if lm is not None:
                for pt in np.asarray(lm).reshape(-1, 2):
                    cv2.circle(canvas, (int(pt[0]), int(pt[1])), 2, color, -1)

            items.append(
                {
                    "index": len(items) + 1,
                    "box": [x1, y1, x2, y2],
                    "score": score,
                    "quality": quality,
                    "passed": passed,
                    "reject_reason": reject_reason,
                    "center": [(x1 + x2) / 2.0, (y1 + y2) / 2.0],
                    "width": x2 - x1,
                    "height": y2 - y1,
                    "matched": False,
                    "name": None,
                    "user_id": None,
                    "match_score": 0.0,
                    "match_reason": None,
                }
            )
            if len(items) >= max_faces:
                break

    identity = {
        "matched": False,
        "name": None,
        "user_id": None,
        "score": 0.0,
        "reason": "disabled" if not recognize else "no_face",
        "gallery_size": 0,
        "model_ready": pipe.ready,
    }

    if recognize and items:
        feats, meta = db.get_gallery()
        identity["gallery_size"] = len(feats)
        if not feats:
            identity["reason"] = "empty_gallery"
        else:
            analysis = pipe.analyze(image, feats, meta, threshold=threshold, max_faces=max_faces)
            # 按框中心距离把识别结果贴回检测项
            for det in analysis.get("detections") or []:
                dx1, dy1, dx2, dy2 = [int(v) for v in det["box"]]
                dcx, dcy = (dx1 + dx2) / 2.0, (dy1 + dy2) / 2.0
                best_i, best_d = None, 1e18
                for i, it in enumerate(items):
                    cx, cy = it["center"]
                    dist = (cx - dcx) ** 2 + (cy - dcy) ** 2
                    if dist < best_d:
                        best_d, best_i = dist, i
                if best_i is None:
                    continue
                it = items[best_i]
                it["matched"] = bool(det.get("matched"))
                it["name"] = det.get("name") or det.get("candidate")
                it["user_id"] = det.get("user_id")
                it["match_score"] = float(det.get("score") or 0.0)
                it["match_reason"] = det.get("reason")
                if it["matched"]:
                    x1, y1, x2, y2 = it["box"]
                    name = str(it["name"] or "user")
                    tag = f"{name} {it['match_score']:.2f}"
                    put_text_cn(
                        canvas, tag, (x1, min(h - 8, y2 + 22)), color=(0, 255, 160), size=24
                    )

            matched = [it for it in items if it.get("matched")]
            if matched:
                top = max(matched, key=lambda x: x.get("match_score", 0.0))
                identity.update(
                    {
                        "matched": True,
                        "name": top.get("name"),
                        "user_id": top.get("user_id"),
                        "score": float(top.get("match_score") or 0.0),
                        "reason": None,
                    }
                )
            else:
                # 取相似度最高的候选
                cands = [it for it in items if it.get("match_score", 0) > 0]
                if cands:
                    top = max(cands, key=lambda x: x.get("match_score", 0.0))
                    identity.update(
                        {
                            "matched": False,
                            "name": top.get("name"),
                            "user_id": None,
                            "score": float(top.get("match_score") or 0.0),
                            "reason": top.get("match_reason") or "low_score",
                        }
                    )
                else:
                    identity["reason"] = "no_match"

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out = UPLOAD_DIR / f"detect_{stamp}.jpg"
    imwrite_unicode(out, canvas)
    return {
        "ok": True,
        "model_ready": pipe.ready,
        "device": str(pipe.device),
        "image_size": [w, h],
        "face_count": len(items),
        "passed_count": sum(1 for x in items if x["passed"]),
        "faces": items,
        "identity": identity,
        "annotated_url": f"/files/{out.name}",
        "quality_min": quality_min,
        "min_score": min_score,
        "threshold": threshold,
    }


@app.post("/api/enroll")
async def enroll(
    name: str = Form(...),
    file: UploadFile = File(...),
    rfid: str = Form(""),
    role: str = Form("employee"),
):
    image = _decode(await file.read())
    pipe = get_pipeline()
    faces = pipe.aligner.detect_and_align(image, max_faces=1)
    if not faces:
        raise HTTPException(400, "未检测到有效人脸，请重拍")
    feat = pipe.embed(faces[0]["face"])
    user = db.upsert_user(name=name.strip(), feature=feat, rfid=rfid.strip() or None, role=role)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = UPLOAD_DIR / f"enroll_{user.id}_{stamp}.jpg"
    imwrite_unicode(path, faces[0]["face"])
    return {
        "ok": True,
        "user_id": user.id,
        "name": user.name,
        "rfid": user.rfid,
        "model_ready": pipe.ready,
        "face_url": f"/files/{path.name}",
    }


@app.post("/api/verify")
async def verify(
    file: UploadFile = File(...),
    rfid: str = Form(""),
    threshold: float = Form(MATCH["threshold"]),
    session_id: str = Form("default"),
    require_liveness: bool = Form(True),
):
    image = _decode(await file.read())
    pipe = get_pipeline()
    feats, meta = db.get_gallery()
    result = pipe.analyze(image, feats, meta, threshold=threshold, max_faces=3)

    best = _largest(result["detections"]) if result["detections"] else None
    method = "face"
    dual_ok = True
    rfid = rfid.strip()

    # 人脸 + RFID 双因子
    if rfid:
        method = "face+rfid"
        card_user = db.get_user_by_rfid(rfid)
        if card_user is None:
            dual_ok = False
        elif best and best.get("matched") and best.get("user_id") != card_user.id:
            dual_ok = False

    live = {"passed": True, "reason": None}
    if require_liveness:
        live = _liveness.update(session_id, best if (best and best.get("matched") and dual_ok) else None)
    else:
        _liveness.reset(session_id)

    open_door = False
    log_result = "deny"
    name = best.get("name") if best else None
    user_id = best.get("user_id") if best else None
    score = float(best.get("score", 0.0)) if best else 0.0

    if best and best.get("matched") and dual_ok and live.get("passed", True):
        # 权限校验
        users = {u.id: u for u in db.list_users()}
        u = users.get(user_id)
        if u and u.allowed:
            open_door = True
            log_result = "open"
            get_door().open_door(user_id=user_id, name=name or "", source=method)
        else:
            log_result = "deny"
            name = name or "unknown"
    elif best is None or not best.get("matched"):
        log_result = "stranger"
    else:
        log_result = "deny"

    db.add_log(
        result=log_result,
        user_id=user_id,
        name=name,
        score=score,
        method=method,
        detail={
            "dual_ok": dual_ok,
            "liveness": live,
            "reason": None if open_door else (best or {}).get("reason") or live.get("reason"),
            "model_ready": result["model_ready"],
        },
    )

    # 可视化
    canvas = image.copy()
    for d in result["detections"]:
        x1, y1, x2, y2 = d["box"]
        color = (0, 200, 0) if d.get("matched") else (0, 0, 220)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        label = f"{d.get('name') or 'unknown'} {d.get('score', 0):.2f}"
        put_text_cn(canvas, label, (x1, max(20, y1 - 8)), color=color, size=22)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out = UPLOAD_DIR / f"verify_{stamp}.jpg"
    imwrite_unicode(out, canvas)

    return {
        "open": open_door,
        "result": log_result,
        "method": method,
        "model_ready": result["model_ready"],
        "face_count": result["face_count"],
        "best": {
            "name": name,
            "user_id": user_id,
            "score": score,
            "matched": bool(best and best.get("matched")),
        }
        if best
        else None,
        "liveness": live,
        "dual_ok": dual_ok,
        "annotated_url": f"/files/{out.name}",
        "warning": None if result["model_ready"] else "尚未加载微调权重，请先训练 ECA-ResNet18",
    }


@app.get("/api/users")
def users():
    rows = db.list_users()
    return {
        "items": [
            {
                "id": u.id,
                "name": u.name,
                "rfid": u.rfid,
                "role": u.role,
                "allowed": u.allowed,
                "created_at": u.created_at.isoformat() if u.created_at else None,
            }
            for u in rows
        ]
    }


@app.delete("/api/users/{user_id}")
def remove_user(user_id: int):
    if not db.delete_user(user_id):
        raise HTTPException(404, "用户不存在")
    return {"ok": True}


@app.get("/api/logs")
def logs(limit: int = 50, offset: int = 0):
    total, rows = db.list_logs(limit=limit, offset=offset)
    return {
        "total": total,
        "items": [
            {
                "id": r.id,
                "user_id": r.user_id,
                "name": r.name,
                "result": r.result,
                "score": r.score,
                "method": r.method,
                "detail": r.detail,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in rows
        ],
    }


@app.get("/files/{name}")
def files(name: str):
    path = UPLOAD_DIR / name
    if not path.exists():
        raise HTTPException(404, "文件不存在")
    return FileResponse(path)


if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.app:app", host=API["host"], port=API["port"], reload=False)
