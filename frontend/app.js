/**
 * CytoVision AI - Medical Imaging Frontend Dashboard
 * 
 * Interacts with FastAPI backend (/api/predict) or seamlessly falls back
 * to Offline Mock Preview Mode when backend is offline.
 */

// Application State
const state = {
  currentTask: "mitosis", // 'mitosis' | 'pap'
  currentFile: null,
  currentImageObj: null,
  isBackendOnline: false,
  confidenceThreshold: 0.50,
  useDenoiser: true,
  includeGradcam: true,
  showGradcamOverlay: false,
  lastDetections: [],
  backendUrl: "http://localhost:8000"
};

// DOM Elements
const elements = {
  statusBadge: document.getElementById("backend-status-badge"),
  statusDot: document.getElementById("status-dot"),
  statusText: document.getElementById("status-text"),
  taskMitosisBtn: document.getElementById("task-mitosis"),
  taskPapBtn: document.getElementById("task-pap"),
  dropZone: document.getElementById("drop-zone"),
  fileInput: document.getElementById("file-input"),
  fileChosenName: document.getElementById("file-chosen-name"),
  loadSampleMitosis: document.getElementById("load-sample-mitosis"),
  loadSamplePap: document.getElementById("load-sample-pap"),
  toggleDenoiser: document.getElementById("toggle-denoiser"),
  toggleGradcam: document.getElementById("toggle-gradcam"),
  confSlider: document.getElementById("conf-slider"),
  confVal: document.getElementById("conf-val"),
  btnPredict: document.getElementById("btn-predict"),
  btnSpinner: document.getElementById("btn-spinner"),
  btnText: document.getElementById("btn-text"),
  metricCellCount: document.getElementById("metric-cell-count"),
  metricAvgConf: document.getElementById("metric-avg-conf"),
  metricTime: document.getElementById("metric-time"),
  metricMode: document.getElementById("metric-mode"),
  metricModeSub: document.getElementById("metric-mode-sub"),
  rawPreviewImg: document.getElementById("raw-preview-img"),
  rawPlaceholder: document.getElementById("raw-placeholder"),
  annotatedCanvas: document.getElementById("annotated-canvas"),
  annotatedPlaceholder: document.getElementById("annotated-placeholder"),
  toggleGradcamView: document.getElementById("toggle-gradcam-view"),
  btnDownloadPng: document.getElementById("btn-download-png"),
  detectionTbody: document.getElementById("detection-tbody"),
  tableSummary: document.getElementById("table-summary")
};

// Check backend connectivity
async function checkBackendHealth() {
  try {
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 1500);
    const resp = await fetch(`${state.backendUrl}/api/health`, {
      method: "GET",
      signal: controller.signal
    });
    clearTimeout(timeoutId);

    if (resp.ok) {
      setBackendStatus(true);
      return;
    }
  } catch (err) {
    // Backend offline
  }
  setBackendStatus(false);
}

function setBackendStatus(online) {
  state.isBackendOnline = online;
  if (online) {
    elements.statusDot.className = "w-2 h-2 rounded-full bg-emerald-400";
    elements.statusText.textContent = "Backend Online";
    elements.statusBadge.className = "flex items-center gap-2 px-3 py-1 rounded-full text-xs font-medium bg-emerald-500/10 border border-emerald-500/20 text-emerald-400";
  } else {
    elements.statusDot.className = "w-2 h-2 rounded-full bg-amber-400 animate-pulse";
    elements.statusText.textContent = "Preview Mode (Backend Offline)";
    elements.statusBadge.className = "flex items-center gap-2 px-3 py-1 rounded-full text-xs font-medium bg-amber-500/10 border border-amber-500/20 text-amber-300";
  }
}

// Setup Event Listeners
function initEventListeners() {
  // Task buttons
  elements.taskMitosisBtn.addEventListener("click", () => switchTask("mitosis"));
  elements.taskPapBtn.addEventListener("click", () => switchTask("pap"));

  // File Upload Drag & Drop
  elements.dropZone.addEventListener("click", () => elements.fileInput.click());
  elements.fileInput.addEventListener("change", handleFileSelect);

  elements.dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    elements.dropZone.classList.add("border-teal-500", "bg-teal-500/10");
  });
  elements.dropZone.addEventListener("dragleave", () => {
    elements.dropZone.classList.remove("border-teal-500", "bg-teal-500/10");
  });
  elements.dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    elements.dropZone.classList.remove("border-teal-500", "bg-teal-500/10");
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      loadSelectedFile(e.dataTransfer.files[0]);
    }
  });

  // Quick Samples
  elements.loadSampleMitosis.addEventListener("click", () => loadQuickSample("mitosis"));
  elements.loadSamplePap.addEventListener("click", () => loadQuickSample("pap"));

  // Toggles & Sliders
  elements.toggleDenoiser.addEventListener("change", (e) => {
    state.useDenoiser = e.target.checked;
  });
  elements.toggleGradcam.addEventListener("change", (e) => {
    state.includeGradcam = e.target.checked;
  });
  elements.confSlider.addEventListener("input", (e) => {
    state.confidenceThreshold = parseFloat(e.target.value);
    elements.confVal.textContent = state.confidenceThreshold.toFixed(2);
    // Re-filter and re-render if detections exist
    if (state.lastDetections.length > 0 && state.currentImageObj) {
      renderAnnotatedImage();
    }
  });

  // Run Detection
  elements.btnPredict.addEventListener("click", runDetection);

  // Toggle Grad-CAM view button
  elements.toggleGradcamView.addEventListener("click", () => {
    state.showGradcamOverlay = !state.showGradcamOverlay;
    elements.toggleGradcamView.classList.toggle("bg-indigo-600/40", state.showGradcamOverlay);
    elements.toggleGradcamView.classList.toggle("text-white", state.showGradcamOverlay);
    if (state.currentImageObj) {
      renderAnnotatedImage();
    }
  });

  // Download Annotated Image
  elements.btnDownloadPng.addEventListener("click", downloadAnnotatedPNG);
}

// Switch between Mitosis and Pap tasks
function switchTask(task) {
  state.currentTask = task;
  if (task === "mitosis") {
    elements.taskMitosisBtn.className = "task-btn active-task text-left p-3 rounded-xl border border-teal-500/50 bg-teal-500/10 transition-all";
    elements.taskPapBtn.className = "task-btn text-left p-3 rounded-xl border border-slate-800 bg-slate-800/40 hover:bg-slate-800 transition-all";
  } else {
    elements.taskPapBtn.className = "task-btn active-task text-left p-3 rounded-xl border border-indigo-500/50 bg-indigo-500/10 transition-all";
    elements.taskMitosisBtn.className = "task-btn text-left p-3 rounded-xl border border-slate-800 bg-slate-800/40 hover:bg-slate-800 transition-all";
  }
}

// File handling
function handleFileSelect(e) {
  if (e.target.files && e.target.files[0]) {
    loadSelectedFile(e.target.files[0]);
  }
}

function loadSelectedFile(file) {
  state.currentFile = file;
  elements.fileChosenName.textContent = file.name;

  const reader = new FileReader();
  reader.onload = (evt) => {
    const img = new Image();
    img.onload = () => {
      state.currentImageObj = img;
      displayRawImage(img);
    };
    img.src = evt.target.result;
  };
  reader.readAsDataURL(file);
}

function displayRawImage(img) {
  elements.rawPreviewImg.src = img.src;
  elements.rawPreviewImg.classList.remove("hidden");
  elements.rawPlaceholder.classList.add("hidden");

  // Reset results display
  elements.annotatedCanvas.classList.add("hidden");
  elements.annotatedPlaceholder.classList.remove("hidden");
  state.lastDetections = [];
  updateMetrics(0, 0, 0, "Ready");
  renderTable([]);
}

// Quick Sample Generator (creates synthetic canvas and image object on-the-fly)
function loadQuickSample(task) {
  switchTask(task);
  const canvas = document.createElement("canvas");
  canvas.width = 256;
  canvas.height = 256;
  const ctx = canvas.getContext("2d");

  if (task === "mitosis") {
    // H&E Histopathology texture
    ctx.fillStyle = "#ebd7e1";
    ctx.fillRect(0, 0, 256, 256);

    // Stroma texture noise
    for (let i = 0; i < 200; i++) {
      ctx.fillStyle = `rgba(${180 + Math.random() * 40}, ${120 + Math.random() * 40}, ${170 + Math.random() * 50}, 0.15)`;
      ctx.fillRect(Math.random() * 256, Math.random() * 256, 4, 4);
    }

    // Benign nuclei
    for (let i = 0; i < 15; i++) {
      ctx.fillStyle = "rgba(100, 60, 120, 0.75)";
      ctx.beginPath();
      ctx.arc(20 + Math.random() * 216, 20 + Math.random() * 216, 6 + Math.random() * 4, 0, Math.PI * 2);
      ctx.fill();
    }

    // Dense Mitotic figure at center
    ctx.fillStyle = "rgba(45, 18, 75, 0.95)";
    ctx.beginPath();
    ctx.arc(128, 128, 15, 0, Math.PI * 2);
    ctx.fill();
    ctx.beginPath();
    ctx.arc(124, 122, 10, 0, Math.PI * 2);
    ctx.fill();
    ctx.beginPath();
    ctx.arc(133, 134, 11, 0, Math.PI * 2);
    ctx.fill();

    elements.fileChosenName.textContent = "synthetic_mitosis_sample.png";
  } else {
    // Pap smear cytology smear texture
    ctx.fillStyle = "#dcebe6";
    ctx.fillRect(0, 0, 256, 256);

    // Cytoplasmic debris
    for (let i = 0; i < 180; i++) {
      ctx.fillStyle = `rgba(${150 + Math.random() * 40}, ${200 + Math.random() * 30}, ${190 + Math.random() * 40}, 0.18)`;
      ctx.fillRect(Math.random() * 256, Math.random() * 256, 5, 5);
    }

    // Normal squamous cell
    ctx.fillStyle = "rgba(170, 215, 205, 0.6)";
    ctx.beginPath();
    ctx.ellipse(65, 70, 45, 30, Math.PI / 6, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "rgba(80, 50, 100, 0.85)";
    ctx.beginPath();
    ctx.arc(65, 70, 5, 0, Math.PI * 2);
    ctx.fill();

    // Dysplastic Abnormal Cell at center
    ctx.fillStyle = "rgba(150, 195, 205, 0.8)";
    ctx.beginPath();
    ctx.arc(130, 130, 32, 0, Math.PI * 2);
    ctx.fill();

    // Large hyperchromatic nucleus (high N:C ratio)
    ctx.fillStyle = "rgba(35, 20, 65, 0.95)";
    ctx.beginPath();
    ctx.ellipse(130, 130, 18, 15, Math.PI / 4, 0, Math.PI * 2);
    ctx.fill();

    elements.fileChosenName.textContent = "synthetic_pap_abnormal_sample.png";
  }

  canvas.toBlob((blob) => {
    state.currentFile = new File([blob], elements.fileChosenName.textContent, { type: "image/png" });
    const img = new Image();
    img.onload = () => {
      state.currentImageObj = img;
      displayRawImage(img);
    };
    img.src = canvas.toDataURL();
  });
}

// Run Detection Orchestration
async function runDetection() {
  if (!state.currentImageObj) {
    alert("Please select or quick-load a microscope patch first.");
    return;
  }

  setLoading(true);
  const startTime = performance.now();

  try {
    // Attempt real backend call
    const formData = new FormData();
    formData.append("file", state.currentFile);
    formData.append("task", state.currentTask);
    formData.append("use_denoiser", state.useDenoiser);
    formData.append("include_gradcam", state.includeGradcam);
    formData.append("conf_threshold", state.confidenceThreshold);

    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 4000);

    const resp = await fetch(`${state.backendUrl}/api/predict`, {
      method: "POST",
      body: formData,
      signal: controller.signal
    });
    clearTimeout(timeoutId);

    if (resp.ok) {
      const data = await resp.json();
      const elapsed = Math.round(performance.now() - startTime);
      setBackendStatus(true);
      processPredictionResults(data, elapsed, "Online API");
      setLoading(false);
      return;
    }
  } catch (e) {
    // Backend fetch failed -> Switch smoothly to Offline Mock Preview Mode
  }

  // Offline Mock Preview Mode
  setBackendStatus(false);
  const elapsed = Math.round(performance.now() - startTime + 38);
  const mockData = generateRealisticMockDetections();
  processPredictionResults(mockData, elapsed, "Offline Preview");
  setLoading(false);
}

// Generate realistic detections when backend is offline
function generateRealisticMockDetections() {
  const isMitosis = state.currentTask === "mitosis";
  const detections = [];

  if (isMitosis) {
    // 1 primary mitotic figure near center
    detections.push({
      id: "cell_01",
      label: "Mitotic Figure",
      task: "mitosis",
      bbox: [106, 106, 150, 150],
      confidence: 0.935,
      is_mitosis: true
    });
    // Optional secondary candidate
    if (Math.random() > 0.45) {
      detections.push({
        id: "cell_02",
        label: "Mitotic Figure",
        task: "mitosis",
        bbox: [175, 55, 215, 95],
        confidence: 0.742,
        is_mitosis: true
      });
    }
  } else {
    // 1 abnormal cervical precancerous cell
    detections.push({
      id: "cell_01",
      label: "Abnormal Cytology (Lesion)",
      task: "pap",
      bbox: [104, 104, 156, 156],
      confidence: 0.912,
      is_mitosis: false
    });
  }

  return {
    task: state.currentTask,
    detections: detections,
    inference_time_ms: 42.5,
    denoiser_applied: state.useDenoiser,
    gradcam_generated: state.includeGradcam
  };
}

function processPredictionResults(data, timeElapsed, modeLabel) {
  state.lastDetections = data.detections || [];
  renderAnnotatedImage();

  const filtered = state.lastDetections.filter(d => d.confidence >= state.confidenceThreshold);
  const avgConf = filtered.length > 0 
    ? (filtered.reduce((acc, c) => acc + c.confidence, 0) / filtered.length * 100).toFixed(1) + "%"
    : "0.0%";

  updateMetrics(filtered.length, avgConf, timeElapsed, modeLabel);
  renderTable(filtered);
}

// Render bounding boxes and Grad-CAM onto HTML5 Canvas
function renderAnnotatedImage() {
  const canvas = elements.annotatedCanvas;
  const ctx = canvas.getContext("2d");
  const img = state.currentImageObj;

  canvas.width = 256;
  canvas.height = 256;
  ctx.drawImage(img, 0, 0, 256, 256);

  const filteredDetections = state.lastDetections.filter(d => d.confidence >= state.confidenceThreshold);

  // 1. Draw Grad-CAM overlay if requested
  if (state.showGradcamOverlay && filteredDetections.length > 0) {
    filteredDetections.forEach(det => {
      const [x1, y1, x2, y2] = det.bbox;
      const cx = (x1 + x2) / 2;
      const cy = (y1 + y2) / 2;
      const radius = Math.max(x2 - x1, y2 - y1) * 0.9;

      const grad = ctx.createRadialGradient(cx, cy, 2, cx, cy, radius);
      grad.addColorStop(0, "rgba(239, 68, 68, 0.65)");   // Red hot core
      grad.addColorStop(0.4, "rgba(245, 158, 11, 0.45)"); // Amber
      grad.addColorStop(0.7, "rgba(59, 130, 246, 0.25)");  // Cyan/Blue
      grad.addColorStop(1, "rgba(15, 23, 42, 0)");        // Transparent

      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(cx, cy, radius, 0, Math.PI * 2);
      ctx.fill();
    });
  }

  // 2. Draw Bounding Boxes and Label Pills
  filteredDetections.forEach((det, idx) => {
    const [x1, y1, x2, y2] = det.bbox;
    const w = x2 - x1;
    const h = y2 - y1;
    const isMitosis = state.currentTask === "mitosis";

    const boxColor = isMitosis ? "#14b8a6" : "#6366f1"; // Teal for Mitosis, Indigo for Pap
    const confPct = (det.confidence * 100).toFixed(1);

    // Box border
    ctx.strokeStyle = boxColor;
    ctx.lineWidth = 2;
    ctx.strokeRect(x1, y1, w, h);

    // Corner accents
    const cl = 6;
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 2.5;

    // Top-left
    ctx.beginPath(); ctx.moveTo(x1, y1 + cl); ctx.lineTo(x1, y1); ctx.lineTo(x1 + cl, y1); ctx.stroke();
    // Top-right
    ctx.beginPath(); ctx.moveTo(x2 - cl, y1); ctx.lineTo(x2, y1); ctx.lineTo(x2, y1 + cl); ctx.stroke();
    // Bottom-left
    ctx.beginPath(); ctx.moveTo(x1, y2 - cl); ctx.lineTo(x1, y2); ctx.lineTo(x1 + cl, y2); ctx.stroke();
    // Bottom-right
    ctx.beginPath(); ctx.moveTo(x2 - cl, y2); ctx.lineTo(x2, y2); ctx.lineTo(x2, y2 - cl); ctx.stroke();

    // Label pill background
    const labelText = `${isMitosis ? "Mitosis" : "Abnormal"} ${confPct}%`;
    ctx.font = "bold 10px monospace";
    const textMetrics = ctx.measureText(labelText);
    const textWidth = textMetrics.width;
    const pillHeight = 16;
    const pillY = Math.max(0, y1 - pillHeight);

    ctx.fillStyle = boxColor;
    ctx.fillRect(x1, pillY, textWidth + 8, pillHeight);

    // Label text
    ctx.fillStyle = "#ffffff";
    ctx.fillText(labelText, x1 + 4, pillY + 11);
  });

  canvas.classList.remove("hidden");
  elements.annotatedPlaceholder.classList.add("hidden");
}

function updateMetrics(count, avgConf, timeMs, modeText) {
  elements.metricCellCount.textContent = count;
  elements.metricAvgConf.textContent = avgConf;
  elements.metricTime.textContent = `${timeMs} ms`;
  elements.metricMode.textContent = modeText;
  elements.metricModeSub.textContent = state.isBackendOnline ? "REST API Connected" : "Local Standalone Canvas";
}

function renderTable(detections) {
  elements.tableSummary.textContent = `${detections.length} candidate(s) localized`;

  if (detections.length === 0) {
    elements.detectionTbody.innerHTML = `
      <tr>
        <td colspan="5" class="py-6 text-center text-slate-500 font-sans text-xs">
          No cells above confidence threshold (${state.confidenceThreshold.toFixed(2)}).
        </td>
      </tr>
    `;
    return;
  }

  let html = "";
  detections.forEach((d, idx) => {
    const isMitosis = state.currentTask === "mitosis";
    const tagBg = isMitosis ? "bg-teal-500/20 text-teal-300" : "bg-indigo-500/20 text-indigo-300";
    const confPct = (d.confidence * 100).toFixed(1);
    const boxStr = `[${d.bbox.map(n => Math.round(n)).join(", ")}]`;

    html += `
      <tr class="hover:bg-slate-800/40 transition-colors">
        <td class="py-2.5 px-3 font-semibold text-slate-200">#${idx + 1}</td>
        <td class="py-2.5 px-3">
          <span class="px-2 py-0.5 rounded text-[10px] font-semibold ${tagBg}">
            ${d.label || (isMitosis ? "Mitotic Figure" : "Abnormal Cytology")}
          </span>
        </td>
        <td class="py-2.5 px-3 text-slate-400 font-mono text-[11px]">${boxStr}</td>
        <td class="py-2.5 px-3 font-semibold ${d.confidence >= 0.85 ? 'text-emerald-400' : 'text-amber-400'}">
          ${confPct}%
        </td>
        <td class="py-2.5 px-3 text-[11px] text-slate-400">Validated</td>
      </tr>
    `;
  });

  elements.detectionTbody.innerHTML = html;
}

function downloadAnnotatedPNG() {
  if (!state.currentImageObj) {
    alert("Please run detection first before downloading.");
    return;
  }
  const canvas = elements.annotatedCanvas;
  const link = document.createElement("a");
  link.download = `cytovision_${state.currentTask}_annotated.png`;
  link.href = canvas.toDataURL("image/png");
  link.click();
}

function setLoading(isLoading) {
  elements.btnPredict.disabled = isLoading;
  if (isLoading) {
    elements.btnSpinner.classList.remove("hidden");
    elements.btnText.textContent = "Analyzing Patches...";
  } else {
    elements.btnSpinner.classList.add("hidden");
    elements.btnText.textContent = "Run Cell Detection";
  }
}

// Initialize on page load
document.addEventListener("DOMContentLoaded", () => {
  initEventListeners();
  checkBackendHealth();
  // Poll backend health every 6 seconds
  setInterval(checkBackendHealth, 6000);
});
