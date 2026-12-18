from pathlib import Path

NEW = r'''@app.post("/api/detect")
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
            cv2.putText(
                canvas,
                label,
                (x1, max(22, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
            )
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
                    cv2.putText(
                        canvas,
                        tag,
                        (x1, min(h - 8, y2 + 22)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 160),
                        2,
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


'''

p = Path(r"e:/materials/项目/face_CNN/backend/app.py")
text = p.read_text(encoding="utf-8")
start = text.index('@app.post("/api/detect")')
end = text.index('@app.post("/api/enroll")')
p.write_text(text[:start] + NEW + text[end:], encoding="utf-8")
print("patched ok")
