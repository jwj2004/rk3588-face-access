const $ = (id) => document.getElementById(id);

$("thr").oninput = () => ($("thrVal").textContent = Number($("thr").value).toFixed(2));

const enrollState = {
  stream: null,
  blob: null,
};

async function health() {
  try {
    const d = await (await fetch("/api/health")).json();
    $("health").textContent = d.model_ready
      ? `模型就绪 · ${d.device} · 用户${d.users}`
      : `待训练权重 · ${d.device} · 用户${d.users}`;
    $("health").className = "badge " + (d.model_ready ? "ok" : "warn");
  } catch {
    $("health").textContent = "服务未连接";
  }
}

function stopEnrollCam() {
  if (enrollState.stream) {
    enrollState.stream.getTracks().forEach((t) => t.stop());
    enrollState.stream = null;
  }
  $("enrollVideo").srcObject = null;
}

async function startEnrollCam() {
  try {
    stopEnrollCam();
    enrollState.stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });
    const video = $("enrollVideo");
    video.srcObject = enrollState.stream;
    await video.play();
    $("enrollPreview").hidden = true;
    $("enrollMsg").textContent = "摄像头已打开，点击「拍照采集」";
  } catch (e) {
    $("enrollMsg").textContent = "无法打开摄像头: " + (e.message || e);
  }
}

function captureEnrollFrame() {
  const video = $("enrollVideo");
  if (!video.videoWidth) throw new Error("摄像头尚未就绪");
  const c = document.createElement("canvas");
  c.width = video.videoWidth;
  c.height = video.videoHeight;
  c.getContext("2d").drawImage(video, 0, 0);
  return new Promise((resolve) => c.toBlob((b) => resolve(b), "image/jpeg", 0.92));
}

$("enrollCamBtn").onclick = startEnrollCam;

$("enrollSnapBtn").onclick = async () => {
  try {
    if (!enrollState.stream) await startEnrollCam();
    const blob = await captureEnrollFrame();
    enrollState.blob = blob;
    $("enrollPreview").src = URL.createObjectURL(blob);
    $("enrollPreview").hidden = false;
    $("enrollFile").value = "";
    $("enrollMsg").textContent = "已采集一帧，可点击注册入库";
  } catch (e) {
    $("enrollMsg").textContent = String(e.message || e);
  }
};

$("enrollFile").onchange = () => {
  const file = $("enrollFile").files && $("enrollFile").files[0];
  if (!file) return;
  enrollState.blob = file;
  $("enrollPreview").src = URL.createObjectURL(file);
  $("enrollPreview").hidden = false;
  stopEnrollCam();
  $("enrollMsg").textContent = "已选择图片，可点击注册入库";
};

$("enrollBtn").onclick = async () => {
  const name = $("enrollName").value.trim();
  const file = enrollState.blob || ($("enrollFile").files && $("enrollFile").files[0]);
  if (!name || !file) {
    $("enrollMsg").textContent = "请填写姓名，并用摄像头拍照或选择图片";
    return;
  }
  const fd = new FormData();
  fd.append("name", name);
  fd.append("rfid", $("enrollRfid").value.trim());
  fd.append("file", file, file.name || "enroll.jpg");
  const res = await fetch("/api/enroll", { method: "POST", body: fd });
  const d = await res.json();
  $("enrollMsg").textContent = res.ok ? JSON.stringify(d, null, 2) : d.detail || "失败";
  if (res.ok) {
    enrollState.blob = null;
    stopEnrollCam();
  }
  refresh();
};

const verifyState = { stream: null, blob: null };

function stopVerifyCam() {
  if (verifyState.stream) {
    verifyState.stream.getTracks().forEach((t) => t.stop());
    verifyState.stream = null;
  }
  $("verifyVideo").srcObject = null;
}

async function startVerifyCam() {
  try {
    stopVerifyCam();
    verifyState.stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });
    const video = $("verifyVideo");
    video.srcObject = verifyState.stream;
    await video.play();
    $("verifyPreview").hidden = true;
    $("verifyMsg").textContent = "摄像头已打开，可拍照核验";
  } catch (e) {
    $("verifyMsg").textContent = "无法打开摄像头: " + (e.message || e);
  }
}

function captureVerifyFrame() {
  const video = $("verifyVideo");
  if (!video.videoWidth) throw new Error("摄像头尚未就绪");
  const c = document.createElement("canvas");
  c.width = video.videoWidth;
  c.height = video.videoHeight;
  c.getContext("2d").drawImage(video, 0, 0);
  return new Promise((resolve) => c.toBlob((b) => resolve(b), "image/jpeg", 0.92));
}

$("verifyCamBtn").onclick = startVerifyCam;

$("verifySnapBtn").onclick = async () => {
  try {
    if (!verifyState.stream) await startVerifyCam();
    verifyState.blob = await captureVerifyFrame();
    $("verifyPreview").src = URL.createObjectURL(verifyState.blob);
    $("verifyPreview").hidden = false;
    $("verifyFile").value = "";
    $("verifyMsg").textContent = "已拍照，点击开始核验";
  } catch (e) {
    $("verifyMsg").textContent = String(e.message || e);
  }
};

$("verifyFile").onchange = () => {
  const file = $("verifyFile").files && $("verifyFile").files[0];
  if (!file) return;
  verifyState.blob = file;
  $("verifyPreview").src = URL.createObjectURL(file);
  $("verifyPreview").hidden = false;
  stopVerifyCam();
};

$("verifyBtn").onclick = async () => {
  const file = verifyState.blob || ($("verifyFile").files && $("verifyFile").files[0]);
  if (!file) {
    $("verifyMsg").textContent = "请拍照或选择图片";
    return;
  }
  const fd = new FormData();
  fd.append("file", file, file.name || "verify.jpg");
  fd.append("rfid", $("verifyRfid").value.trim());
  fd.append("threshold", $("thr").value);
  fd.append("require_liveness", $("live").checked);
  fd.append("session_id", "web");
  const res = await fetch("/api/verify", { method: "POST", body: fd });
  const d = await res.json();
  if (!res.ok) {
    $("verifyMsg").textContent = d.detail || "失败";
    return;
  }
  $("verifyResult").textContent = d.open ? "OPEN" : String(d.result).toUpperCase();
  $("verifyResult").className = "result " + (d.open ? "open" : d.result);
  if (d.annotated_url) $("ann").src = d.annotated_url + "?t=" + Date.now();
  $("verifyMsg").textContent = JSON.stringify(d, null, 2);
  refresh();
};

async function refresh() {
  const users = await (await fetch("/api/users")).json();
  $("users").innerHTML = (users.items || [])
    .map((u) => `<li>#${u.id} ${u.name} · RFID=${u.rfid || "-"} · ${u.allowed ? "允许" : "禁用"}</li>`)
    .join("");
  const logs = await (await fetch("/api/logs?limit=30")).json();
  $("logs").innerHTML = (logs.items || [])
    .map((r) => `<li>#${r.id} ${r.result} · ${r.name || "-"} · ${Number(r.score).toFixed(3)} · ${r.method}</li>`)
    .join("");
}

$("refresh").onclick = refresh;
window.addEventListener("beforeunload", () => {
  stopEnrollCam();
  stopVerifyCam();
});
health();
refresh();
