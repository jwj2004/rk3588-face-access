const $ = (id) => document.getElementById(id);

const state = {
  mode: "camera",
  stream: null,
  lastBlob: null,
  busy: false,
  live: false,
  liveToken: 0,
  toastTimer: null,
  lastPassKey: "",
};

$("minScore").oninput = () => {
  $("minScoreVal").textContent = Number($("minScore").value).toFixed(2);
};

async function health() {
  try {
    const d = await (await fetch("/api/health")).json();
    $("health").textContent = d.model_ready
      ? `READY · ${String(d.device).toUpperCase()}`
      : `DETECT OK · ${String(d.device).toUpperCase()}`;
    $("health").className = "status-pill " + (d.model_ready ? "ok" : "warn");
  } catch {
    $("health").textContent = "OFFLINE";
    $("health").className = "status-pill";
  }
}

function setMode(mode) {
  state.mode = mode;
  document.querySelectorAll(".mode").forEach((el) => {
    el.classList.toggle("on", el.dataset.mode === mode);
  });
  if (mode === "upload") stopCamera();
}

document.querySelectorAll(".mode").forEach((el) => {
  el.onclick = () => setMode(el.dataset.mode);
});

function syncLiveButton() {
  const btn = $("btnLive");
  if (!btn) return;
  btn.textContent = state.live ? "停止实时检测" : "开始实时检测";
  btn.classList.toggle("primary", !state.live);
  btn.classList.toggle("quiet", state.live);
  $("liveTag").textContent = state.live ? "LIVE · DETECT" : "LIVE";
  $("liveTag").classList.toggle("detecting", state.live);
}

async function startCamera({ autoLive = true } = {}) {
  setMode("camera");
  try {
    if (state.stream) stopCamera({ keepMode: true });
    state.stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });
    const video = $("video");
    video.srcObject = state.stream;
    await video.play();
    $("preview").hidden = true;
    $("hint").style.display = "none";
    $("liveTag").hidden = false;
    fitOverlay();
    if (autoLive) startLiveDetect();
    else syncLiveButton();
  } catch (e) {
    $("raw").textContent = "无法打开摄像头: " + (e.message || e);
  }
}

function stopCamera({ keepMode = false } = {}) {
  stopLiveDetect();
  if (state.stream) {
    state.stream.getTracks().forEach((t) => t.stop());
    state.stream = null;
  }
  $("video").srcObject = null;
  $("liveTag").hidden = true;
  if (!keepMode) syncLiveButton();
}

function fitOverlay() {
  const vp = $("viewport");
  const canvas = $("overlay");
  canvas.width = vp.clientWidth * devicePixelRatio;
  canvas.height = vp.clientHeight * devicePixelRatio;
  canvas.style.width = vp.clientWidth + "px";
  canvas.style.height = vp.clientHeight + "px";
  const ctx = canvas.getContext("2d");
  ctx.setTransform(devicePixelRatio, 0, 0, devicePixelRatio, 0, 0);
}

function captureFromVideo(quality = 0.72) {
  const video = $("video");
  if (!video.videoWidth) throw new Error("摄像头尚未就绪");
  const c = document.createElement("canvas");
  // 缩小分辨率加快实时上传与推理
  const maxSide = 960;
  const scale = Math.min(1, maxSide / Math.max(video.videoWidth, video.videoHeight));
  c.width = Math.round(video.videoWidth * scale);
  c.height = Math.round(video.videoHeight * scale);
  c.getContext("2d").drawImage(video, 0, 0, c.width, c.height);
  return new Promise((resolve, reject) => {
    c.toBlob((b) => (b ? resolve(b) : reject(new Error("截帧失败"))), "image/jpeg", quality);
  });
}

async function detectBlob(blob) {
  if (!blob || state.busy) return null;
  state.busy = true;
  state.lastBlob = blob;
  const t0 = performance.now();
  try {
    const fd = new FormData();
    fd.append("file", blob, "frame.jpg");
    fd.append("max_faces", "8");
    fd.append("min_score", $("minScore").value);
    fd.append("show_rejected", $("showRejected").checked ? "true" : "false");
    fd.append("recognize", $("doRecognize").checked ? "true" : "false");
    fd.append("threshold", "0.55");
    const res = await fetch("/api/detect", { method: "POST", body: fd });
    const d = await res.json();
    if (!res.ok) throw new Error(d.detail || "检测失败");
    renderResult(d, Math.round(performance.now() - t0));
    return d;
  } catch (e) {
    $("raw").textContent = String(e.message || e);
    return null;
  } finally {
    state.busy = false;
  }
}

function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

function startLiveDetect() {
  if (state.live) {
    syncLiveButton();
    return;
  }
  if (!state.stream) {
    startCamera({ autoLive: true });
    return;
  }
  state.live = true;
  const token = ++state.liveToken;
  syncLiveButton();
  (async () => {
    while (state.live && token === state.liveToken && state.stream) {
      try {
        await detectBlob(await captureFromVideo());
      } catch (_) {
        /* 单帧失败不中断循环 */
      }
      // 上一帧返回后再抽下一帧，留极短间隔避免打满带宽
      if (state.live && token === state.liveToken) await sleep(80);
    }
  })();
}

function stopLiveDetect() {
  state.live = false;
  state.liveToken += 1;
  syncLiveButton();
}

function toggleLiveDetect() {
  if (state.live) stopLiveDetect();
  else startLiveDetect();
}

function showPassToast(name, score, userId) {
  const key = `${userId || ""}:${name}`;
  const now = Date.now();
  // 实时检测下同一人短时间内不重复弹窗
  if (key === state.lastPassKey && now - (state.lastPassAt || 0) < 4000) return;
  state.lastPassKey = key;
  state.lastPassAt = now;
  $("passName").textContent = name || "已注册用户";
  $("passMeta").textContent = `相似度 ${Number(score).toFixed(3)} · ID ${userId ?? "-"}`;
  $("passToast").hidden = false;
  if (state.toastTimer) clearTimeout(state.toastTimer);
  state.toastTimer = setTimeout(() => {
    $("passToast").hidden = true;
  }, 1800);
}

function renderIdentity(identity) {
  const card = $("idCard");
  if (!identity) {
    card.className = "id-card";
    $("idName").textContent = "未识别";
    $("idMeta").textContent = "等待检测";
    return;
  }
  if (identity.matched) {
    card.className = "id-card matched";
    $("idName").textContent = identity.name || "已注册用户";
    $("idMeta").textContent = `通过 · 相似度 ${Number(identity.score || 0).toFixed(3)} · 库 ${identity.gallery_size || 0}`;
    showPassToast(identity.name, identity.score, identity.user_id);
  } else {
    card.className = "id-card miss";
    const tip =
      identity.reason === "empty_gallery"
        ? "底库为空，请先注册"
        : identity.reason === "disabled"
          ? "已关闭身份识别"
          : `未通过 · ${identity.reason || "no_match"} · top ${Number(identity.score || 0).toFixed(3)}`;
    $("idName").textContent = identity.name ? `候选：${identity.name}` : "未识别";
    $("idMeta").textContent = tip;
  }
}

function renderResult(d, ms) {
  $("faceCount").textContent = d.face_count ?? 0;
  $("passCount").textContent = d.passed_count ?? 0;
  $("latency").textContent = ms + "ms";
  if (d.annotated_url) {
    $("ann").src = d.annotated_url + "?t=" + Date.now();
  }
  // 摄像头实时模式不要用静态标注图盖住画面
  if (state.mode === "camera" && state.stream) {
    $("preview").hidden = true;
    $("hint").style.display = "none";
  } else if (d.annotated_url) {
    $("preview").src = d.annotated_url + "?t=" + Date.now();
    $("preview").hidden = false;
    $("hint").style.display = "none";
  }
  drawOverlay(d);
  renderIdentity(d.identity);
  $("faceList").innerHTML = (d.faces || [])
    .map((f) => {
      const cls = f.matched ? "pass" : f.passed ? "pass" : "reject";
      const who = f.matched
        ? `${f.name} · ${Number(f.match_score || 0).toFixed(3)}`
        : f.reject_reason
          ? f.reject_reason
          : f.name
            ? `候选 ${f.name}`
            : "未匹配";
      return `<li class="${cls}">
        <div class="title-line">
          <span>#${f.index} ${who}</span>
          <span class="tag ${f.matched ? "pass" : f.passed ? "pass" : "reject"}">${
            f.matched ? "USER" : f.passed ? "FACE" : "FILTER"
          }</span>
        </div>
        <div class="meta">det ${f.score.toFixed(3)} · quality ${f.quality.toFixed(1)}</div>
        <div class="meta">${f.width}×${f.height} · [${f.box.join(", ")}]</div>
      </li>`;
    })
    .join("") || `<li><div class="title-line"><span>未检测到人脸</span></div></li>`;

  $("raw").textContent = JSON.stringify(
    {
      face_count: d.face_count,
      passed_count: d.passed_count,
      identity: d.identity,
      image_size: d.image_size,
      faces: d.faces,
    },
    null,
    2
  );
}

function drawOverlay(d) {
  const canvas = $("overlay");
  const ctx = canvas.getContext("2d");
  fitOverlay();
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  ctx.clearRect(0, 0, w, h);
  if (!d.faces || !d.image_size) return;

  const [iw, ih] = d.image_size;
  const scale = Math.min(w / iw, h / ih);
  const dw = iw * scale;
  const dh = ih * scale;
  const ox = (w - dw) / 2;
  const oy = (h - dh) / 2;

  d.faces.forEach((f) => {
    const [x1, y1, x2, y2] = f.box;
    const rx = ox + x1 * scale;
    const ry = oy + y1 * scale;
    const rw = (x2 - x1) * scale;
    const rh = (y2 - y1) * scale;
    ctx.strokeStyle = f.matched ? "#7dffb3" : f.passed ? "#7dffb3" : "#ffb454";
    ctx.lineWidth = 2.5;
    ctx.strokeRect(rx, ry, rw, rh);
    const tick = Math.min(14, rw * 0.2, rh * 0.2);
    ctx.beginPath();
    ctx.moveTo(rx, ry + tick); ctx.lineTo(rx, ry); ctx.lineTo(rx + tick, ry);
    ctx.moveTo(rx + rw - tick, ry); ctx.lineTo(rx + rw, ry); ctx.lineTo(rx + rw, ry + tick);
    ctx.moveTo(rx, ry + rh - tick); ctx.lineTo(rx, ry + rh); ctx.lineTo(rx + tick, ry + rh);
    ctx.moveTo(rx + rw - tick, ry + rh); ctx.lineTo(rx + rw, ry + rh); ctx.lineTo(rx + rw, ry + rh - tick);
    ctx.stroke();
    ctx.fillStyle = ctx.strokeStyle;
    ctx.font = "600 13px IBM Plex Sans, sans-serif";
    const label = f.matched
      ? `${f.name || "user"} ${Number(f.match_score || 0).toFixed(2)}`
      : `#${f.index} det ${f.score.toFixed(2)} q=${f.quality.toFixed(0)}`;
    ctx.fillText(label, rx + 6, Math.max(16, ry - 8));
  });
  ctx.fillStyle = "rgba(244,241,234,0.75)";
  ctx.font = "500 11px IBM Plex Mono, monospace";
  ctx.fillText(new Date().toLocaleTimeString(), w - 86, 18);
}

$("btnCamera").onclick = () => startCamera({ autoLive: true });
$("btnLive").onclick = toggleLiveDetect;

$("fileInput").onchange = async (e) => {
  const file = e.target.files && e.target.files[0];
  if (!file) return;
  setMode("upload");
  stopCamera();
  $("preview").src = URL.createObjectURL(file);
  $("preview").hidden = false;
  $("hint").style.display = "none";
  await detectBlob(file);
};

const vp = $("viewport");
["dragenter", "dragover"].forEach((ev) => {
  vp.addEventListener(ev, (e) => {
    e.preventDefault();
    vp.style.outline = "1px solid rgba(125,255,179,0.5)";
  });
});
["dragleave", "drop"].forEach((ev) => {
  vp.addEventListener(ev, (e) => {
    e.preventDefault();
    vp.style.outline = "";
  });
});
vp.addEventListener("drop", async (e) => {
  const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
  if (!file) return;
  setMode("upload");
  stopCamera();
  $("preview").src = URL.createObjectURL(file);
  $("preview").hidden = false;
  $("hint").style.display = "none";
  await detectBlob(file);
});

window.addEventListener("resize", () => fitOverlay());
window.addEventListener("beforeunload", () => stopCamera());
health();
fitOverlay();
syncLiveButton();
