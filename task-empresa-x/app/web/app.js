const state = {
  stream: null,
  socket: null,
  timer: null,
};

const elements = {
  camera: document.getElementById("camera"),
  canvas: document.getElementById("frameCanvas"),
  status: document.getElementById("connectionStatus"),
  decision: document.getElementById("decisionText"),
  score: document.getElementById("scoreText"),
  result: document.getElementById("result"),
  subjectId: document.getElementById("subjectId"),
  purpose: document.getElementById("purpose"),
  consent: document.getElementById("consent"),
  evidenceType: document.getElementById("evidenceType"),
  uploadFile: document.getElementById("uploadFile"),
  startCamera: document.getElementById("startCamera"),
  startRealtime: document.getElementById("startRealtime"),
  stopRealtime: document.getElementById("stopRealtime"),
  sendUpload: document.getElementById("sendUpload"),
  sendBatchJob: document.getElementById("sendBatchJob"),
  passiveStatus: document.getElementById("passiveStatus"),
  activeStatus: document.getElementById("activeStatus"),
  llmStatus: document.getElementById("llmStatus"),
  challengeText: document.getElementById("challengeText"),
  challengeProgress: document.getElementById("challengeProgress"),
};

function consentPayload() {
  return {
    accepted: elements.consent.checked,
    purpose: elements.purpose.value,
    data_subject_id: elements.subjectId.value,
  };
}

function metadataPayload() {
  const file = elements.uploadFile.files[0];
  return {
    evidence_type: elements.evidenceType.value,
    media_type: file ? file.type || "application/octet-stream" : "application/octet-stream",
    reference_subject_id: null,
    consent: consentPayload(),
  };
}

function setResult(payload) {
  elements.result.textContent = JSON.stringify(payload, null, 2);
}

function setStatus(value, label) {
  elements.status.className = `status ${value}`;
  elements.status.textContent = label;
}

async function openCamera() {
  if (state.stream) {
    return;
  }
  state.stream = await navigator.mediaDevices.getUserMedia({
    video: {
      facingMode: "user",
      width: { ideal: 640 },
      height: { ideal: 480 },
    },
    audio: false,
  });
  elements.camera.srcObject = state.stream;
  setStatus("connected", "camera aberta");
}

async function startRealtime() {
  await openCamera();
  stopRealtime();
  const protocol = window.location.protocol === "https:" ? "wss" : "ws";
  const url = `${protocol}://${window.location.host}/api/v1/validations/realtime`;
  state.socket = new WebSocket(url);
  state.socket.binaryType = "arraybuffer";
  state.socket.onopen = () => {
    setStatus("connected", "validando");
    state.socket.send(JSON.stringify(consentPayload()));
    state.timer = window.setInterval(sendFrame, 700);
  };
  state.socket.onmessage = (event) => {
    const payload = JSON.parse(event.data);
    const decision = payload.decision || {};
    const faceguard = payload.faceguard || {};
    elements.decision.textContent = decision.status || "sem decisão";
    elements.score.textContent = `Score: ${decision.fraud_score ?? "N/A"}`;
    updateFaceguard(faceguard);
    setStatus(decision.status || "connected", decision.status || "validando");
    setResult(payload);
  };
  state.socket.onclose = () => {
    setStatus("idle", "desconectado");
  };
}

function sendFrame() {
  if (!state.socket || state.socket.readyState !== WebSocket.OPEN) {
    return;
  }
  const canvas = elements.canvas;
  const video = elements.camera;
  const context = canvas.getContext("2d");
  canvas.width = 320;
  canvas.height = 240;
  context.drawImage(video, 0, 0, canvas.width, canvas.height);
  canvas.toBlob((blob) => {
    if (blob && state.socket && state.socket.readyState === WebSocket.OPEN) {
      state.socket.send(blob);
    }
  }, "image/jpeg", 0.82);
}

function stopRealtime() {
  if (state.timer) {
    window.clearInterval(state.timer);
    state.timer = null;
  }
  if (state.socket) {
    state.socket.close();
    state.socket = null;
  }
}

function updateFaceguard(faceguard) {
  const passive = faceguard.passive || {};
  const active = faceguard.active || {};
  const llm = faceguard.llm || {};
  elements.passiveStatus.textContent = passive.ok
    ? `OK ${Math.round((passive.score || 0) * 100)}%`
    : `Falhou ${Math.round((passive.score || 0) * 100)}%`;
  elements.activeStatus.textContent = active.ok
    ? "4 desafios confirmados"
    : `${(active.done || []).length || 0}/4 desafios`;
  elements.llmStatus.textContent = llm.provider === "pending"
    ? "Aguardando desafios"
    : `${llm.approved ? "OK" : "Recusou"} ${Math.round((llm.confidence || 0) * 100)}%`;
  elements.challengeText.textContent = faceguard.message || active.message || "Aguardando";
  elements.challengeProgress.value = faceguard.progress || 0;
}

async function sendUpload(asJob) {
  const file = elements.uploadFile.files[0];
  if (!file) {
    setResult({ error: "Selecione um arquivo para upload." });
    return;
  }
  const form = new FormData();
  form.append("metadata", JSON.stringify(metadataPayload()));
  form.append("file", file);
  const path = asJob ? "/api/v1/validations/offline/jobs" : "/api/v1/validations/offline";
  const response = await fetch(path, {
    method: "POST",
    body: form,
  });
  const payload = await response.json();
  setResult(payload);
  if (payload.decision) {
    elements.decision.textContent = payload.decision.status;
    elements.score.textContent = `Score: ${payload.decision.fraud_score}`;
    setStatus(payload.decision.status, payload.decision.status);
  }
}

elements.startCamera.addEventListener("click", () => openCamera().catch((error) => setResult({ error: error.message })));
elements.startRealtime.addEventListener("click", () => startRealtime().catch((error) => setResult({ error: error.message })));
elements.stopRealtime.addEventListener("click", stopRealtime);
elements.sendUpload.addEventListener("click", () => sendUpload(false).catch((error) => setResult({ error: error.message })));
elements.sendBatchJob.addEventListener("click", () => sendUpload(true).catch((error) => setResult({ error: error.message })));

window.addEventListener("load", () => {
  if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
    openCamera().catch(() => setStatus("idle", "permissão pendente"));
  }
});
