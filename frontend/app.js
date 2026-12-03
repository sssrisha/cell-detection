(() => {
  "use strict";

  const API_BASE =
    window.location.protocol === "file:" ? "http://127.0.0.1:8000" : "";
  const PREDICT_TIMEOUT_MS = 25000;
  const BORDERLINE_UPPER = 0.75;
  const MIN_ZOOM = 0.5;
  const MAX_ZOOM = 5.0;

  const state = {
    task: "mitosis",
    file: null,
    fileName: "",
    originalImage: null,
    denoisedImage: null,
    gradcamImage: null,
    sourceLayer: "original",
    showDetections: true,
    showGradcam: true,
    gradcamOpacity: 0.55,
    threshold: 0.50,
    useDenoiser: true,
    includeGradcam: true,
    detections: [],
    adjudications: {}, // id -> "confirm" | "mimicker" | "ignore"
    selectedId: null,
    lastResult: null,
    zoom: 1,
    panX: 0,
    panY: 0,
    isPanning: false,
    panStartX: 0,
    panStartY: 0,
    apiOnline: false,
  };

  // DOM References
  const el = {
    pillApi: document.getElementById("pill-api"),
    pillDenoiser: document.getElementById("pill-denoiser"),
    pillUnet: document.getElementById("pill-unet"),
    pillClassifier: document.getElementById("pill-classifier"),
    taskMitosis: document.getElementById("task-mitosis"),
    taskPap: document.getElementById("task-pap"),
    taskDescription: document.getElementById("task-description"),
    dropzone: document.getElementById("dropzone"),
    fileInput: document.getElementById("file-input"),
    fileName: document.getElementById("file-name"),
    fileDims: document.getElementById("file-dims"),
    btnSampleMitosis: document.getElementById("btn-sample-mitosis"),
    btnSamplePap: document.getElementById("btn-sample-pap"),
    toggleDenoiser: document.getElementById("toggle-denoiser"),
    toggleGradcam: document.getElementById("toggle-gradcam"),
    thresholdSlider: document.getElementById("threshold-slider"),
    thresholdValue: document.getElementById("threshold-value"),
    btnAnalyze: document.getElementById("btn-analyze"),
    btnExportNote: document.getElementById("btn-export-note"),
    errorBanner: document.getElementById("error-banner"),
    layerDetections: document.getElementById("layer-detections"),
    layerGradcam: document.getElementById("layer-gradcam"),
    gradcamOpacity: document.getElementById("gradcam-opacity"),
    srcOriginal: document.getElementById("src-original"),
    srcDenoised: document.getElementById("src-denoised"),
    zoomReadout: document.getElementById("zoom-readout"),
    btnZoomFit: document.getElementById("btn-zoom-fit"),
    btnExportPng: document.getElementById("btn-export-png"),
    viewport: document.getElementById("viewport"),
    canvas: document.getElementById("slide-canvas"),
    viewportEmpty: document.getElementById("viewport-empty"),
    clinicalSummary: document.getElementById("clinical-summary"),
    statTotal: document.getElementById("stat-total"),
    statHigh: document.getElementById("stat-high"),
    statBorderline: document.getElementById("stat-borderline"),
    statLatency: document.getElementById("stat-latency"),
    candidateList: document.getElementById("candidate-list"),
    adjudicationProgress: document.getElementById("adjudication-progress"),
  };

  const ctx = el.canvas.getContext("2d");

  function setError(message) {
    if (!message) {
      el.errorBanner.hidden = true;
      el.errorBanner.textContent = "";
      return;
    }
    el.errorBanner.hidden = false;
    el.errorBanner.textContent = message;
  }

  function setPill(pillEl, statusClass, text) {
    pillEl.classList.remove("ready", "offline", "error");
    if (statusClass) {
      pillEl.classList.add(statusClass);
    }
    pillEl.querySelector(".pill-state").textContent = text;
  }

  async function fetchSystemStatus() {
    try {
      const healthRes = await fetch(`${API_BASE}/api/health`, {
        signal: AbortSignal.timeout(4000),
      });
      if (!healthRes.ok) {
        throw new Error(`HTTP ${healthRes.status}`);
      }
      state.apiOnline = true;
      setPill(el.pillApi, "ready", "Online");

      const statusRes = await fetch(`${API_BASE}/api/models/status`, {
        signal: AbortSignal.timeout(4000),
      });
      if (!statusRes.ok) {
        throw new Error(`Status HTTP ${statusRes.status}`);
      }
      const data = await statusRes.json();

      const mapModel = (pill, info) => {
        if (info && info.loaded) {
          setPill(pill, "ready", "Ready");
        } else {
          setPill(pill, "error", "Missing");
        }
      };

      mapModel(el.pillDenoiser, data.denoiser);
      mapModel(el.pillUnet, data.unet);
      mapModel(el.pillClassifier, data.classifier);
    } catch (_err) {
      state.apiOnline = false;
      setPill(el.pillApi, "offline", "Offline");
      setPill(el.pillDenoiser, "offline", "--");
      setPill(el.pillUnet, "offline", "--");
      setPill(el.pillClassifier, "offline", "--");
    }
  }

  function updateTaskUI(task) {
    state.task = task;
    el.taskMitosis.classList.toggle("active", task === "mitosis");
    el.taskPap.classList.toggle("active", task === "pap");
    el.taskMitosis.setAttribute("aria-selected", String(task === "mitosis"));
    el.taskPap.setAttribute("aria-selected", String(task === "pap"));
    el.taskDescription.textContent =
      task === "mitosis"
        ? "Screens 256\u00d7256 H&E high-power fields for mitotic figures."
        : "Screens 256\u00d7256 Pap cytology fields for abnormal epithelial cells.";
    if (state.file && !state.lastResult) {
      resetSummary();
    } else if (state.lastResult) {
      updateSummaryAndMetrics();
    }
  }

  function loadImageElement(src) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error("Could not decode image"));
      img.src = src;
    });
  }

  async function setActiveFile(file, displayName) {
    setError("");
    const url = URL.createObjectURL(file);
    try {
      const img = await loadImageElement(url);
      const resolvedName = displayName || file.name || "patch.png";
      const lowerName = resolvedName.toLowerCase();
      if (lowerName.includes("pap") || lowerName.includes("sipak")) {
        updateTaskUI("pap");
      } else {
        updateTaskUI("mitosis");
      }

      state.file = file;
      state.fileName = resolvedName;
      state.originalImage = img;
      state.denoisedImage = null;
      state.gradcamImage = null;
      state.sourceLayer = "original";
      state.detections = [];
      state.adjudications = {};
      state.selectedId = null;
      state.lastResult = null;

      el.srcOriginal.classList.add("active");
      el.srcDenoised.classList.remove("active");
      el.srcDenoised.disabled = true;

      el.fileName.textContent = state.fileName;
      el.fileDims.textContent = `${img.naturalWidth}\u00d7${img.naturalHeight}`;
      el.viewportEmpty.hidden = true;
      el.viewportEmpty.style.display = "none";
      el.btnAnalyze.disabled = false;
      el.btnExportNote.disabled = true;
      el.btnExportPng.disabled = false;

      resetSummary();
      renderCandidateList();
      fitViewport();
    } catch (err) {
      setError(`Unable to load image: ${err.message}`);
    } finally {
      URL.revokeObjectURL(url);
    }
  }

  function createSyntheticSample(task) {
    const off = document.createElement("canvas");
    off.width = 256;
    off.height = 256;
    const octx = off.getContext("2d");

    if (task === "mitosis") {
      octx.fillStyle = "#ecd9e6";
      octx.fillRect(0, 0, 256, 256);
      for (let i = 0; i < 18; i++) {
        const x = (i * 53 + 29) % 230 + 12;
        const y = (i * 71 + 41) % 230 + 12;
        octx.fillStyle = "rgba(182, 128, 170, 0.45)";
        octx.beginPath();
        octx.ellipse(x, y, 16, 12, i * 0.4, 0, Math.PI * 2);
        octx.fill();
        octx.fillStyle = "rgba(92, 54, 118, 0.72)";
        octx.beginPath();
        octx.arc(x, y, 6, 0, Math.PI * 2);
        octx.fill();
      }
      octx.fillStyle = "#3b175c";
      octx.beginPath();
      octx.ellipse(128, 126, 7, 4, 0.35, 0, Math.PI * 2);
      octx.fill();
      octx.beginPath();
      octx.ellipse(134, 132, 6, 3.5, -0.45, 0, Math.PI * 2);
      octx.fill();
    } else {
      octx.fillStyle = "#eef2f5";
      octx.fillRect(0, 0, 256, 256);
      for (let i = 0; i < 10; i++) {
        const x = (i * 61 + 37) % 210 + 22;
        const y = (i * 83 + 23) % 210 + 22;
        octx.fillStyle = "rgba(155, 195, 214, 0.42)";
        octx.beginPath();
        octx.ellipse(x, y, 22, 16, i * 0.5, 0, Math.PI * 2);
        octx.fill();
        octx.fillStyle = "rgba(74, 85, 118, 0.75)";
        octx.beginPath();
        octx.arc(x, y, 5, 0, Math.PI * 2);
        octx.fill();
      }
      octx.fillStyle = "rgba(196, 148, 166, 0.55)";
      octx.beginPath();
      octx.ellipse(142, 118, 24, 19, 0.2, 0, Math.PI * 2);
      octx.fill();
      octx.fillStyle = "#3f2659";
      octx.beginPath();
      octx.ellipse(142, 118, 11, 9, 0.2, 0, Math.PI * 2);
      octx.fill();
    }

    off.toBlob(async (blob) => {
      if (!blob) return;
      const name =
        task === "mitosis"
          ? "synthetic_he_mitosis_256.png"
          : "synthetic_pap_cytology_256.png";
      const file = new File([blob], name, { type: "image/png" });
      updateTaskUI(task);
      await setActiveFile(file, name);
    }, "image/png");
  }

  function resizeCanvasToViewport() {
    const rect = el.viewport.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const width = Math.max(1, Math.floor(rect.width));
    const height = Math.max(1, Math.floor(rect.height));
    if (el.canvas.width !== Math.floor(width * dpr) || el.canvas.height !== Math.floor(height * dpr)) {
      el.canvas.width = Math.floor(width * dpr);
      el.canvas.height = Math.floor(height * dpr);
    }
    return { width, height, dpr };
  }

  function fitViewport() {
    const { width, height } = resizeCanvasToViewport();
    if (!state.originalImage) {
      drawCanvas();
      return;
    }
    const iw = state.originalImage.naturalWidth || 256;
    const ih = state.originalImage.naturalHeight || 256;
    const fitScale = Math.min((width - 48) / iw, (height - 48) / ih);
    state.zoom = Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, fitScale));
    state.panX = (width - iw * state.zoom) / 2;
    state.panY = (height - ih * state.zoom) / 2;
    updateZoomReadout();
    drawCanvas();
  }

  function centerOnBox(bbox) {
    const { width, height } = resizeCanvasToViewport();
    const [x1, y1, x2, y2] = bbox;
    const cx = (x1 + x2) / 2;
    const cy = (y1 + y2) / 2;
    if (state.zoom < 1.8) {
      state.zoom = 2.0;
    }
    state.panX = width / 2 - cx * state.zoom;
    state.panY = height / 2 - cy * state.zoom;
    updateZoomReadout();
    drawCanvas();
  }

  function updateZoomReadout() {
    el.zoomReadout.textContent = `${Math.round(state.zoom * 100)}%`;
  }

  function drawScene(targetCtx, width, height, dpr) {
    targetCtx.save();
    targetCtx.scale(dpr, dpr);
    targetCtx.fillStyle = "#dde1e6";
    targetCtx.fillRect(0, 0, width, height);

    const baseImg =
      state.sourceLayer === "denoised" && state.denoisedImage
        ? state.denoisedImage
        : state.originalImage;

    if (!baseImg) {
      targetCtx.restore();
      return;
    }

    const iw = baseImg.naturalWidth || 256;
    const ih = baseImg.naturalHeight || 256;

    targetCtx.translate(state.panX, state.panY);
    targetCtx.scale(state.zoom, state.zoom);

    targetCtx.imageSmoothingEnabled = state.zoom < 2.2;
    targetCtx.drawImage(baseImg, 0, 0, iw, ih);

    // Subtle 1px frame around slide patch
    targetCtx.strokeStyle = "rgba(28, 36, 48, 0.25)";
    targetCtx.lineWidth = 1 / state.zoom;
    targetCtx.strokeRect(0, 0, iw, ih);

    // Draw Grad-CAM beneath bounding boxes when enabled
    if (state.showGradcam && state.gradcamImage && state.gradcamOpacity > 0) {
      targetCtx.save();
      targetCtx.globalAlpha = state.gradcamOpacity;
      targetCtx.drawImage(state.gradcamImage, 0, 0, iw, ih);
      targetCtx.restore();
    }

    // Draw bounding boxes
    if (state.showDetections && state.detections.length > 0) {
      const scaleX = iw / 256;
      const scaleY = ih / 256;

      for (const det of state.detections) {
        const adj = state.adjudications[det.id];
        const isIgnored = adj === "ignore";
        const isSelected = det.id === state.selectedId;
        const [bx1, by1, bx2, by2] = det.bbox;
        const x = bx1 * scaleX;
        const y = by1 * scaleY;
        const w = Math.max(4, (bx2 - bx1) * scaleX);
        const h = Math.max(4, (by2 - by1) * scaleY);

        const baseColor = det.task === "mitosis" ? "#b91c1c" : "#b45309";
        targetCtx.save();
        if (isIgnored) {
          targetCtx.globalAlpha = 0.35;
        }
        targetCtx.strokeStyle = isSelected ? "#1d4ed8" : baseColor;
        targetCtx.lineWidth = (isSelected ? 2.2 : 1.35) / state.zoom;
        if (det.confidence < BORDERLINE_UPPER) {
          targetCtx.setLineDash([4 / state.zoom, 3 / state.zoom]);
        }
        targetCtx.strokeRect(x, y, w, h);

        // Subtle compact label tag above box
        const tag = `${det.id} ${(det.confidence * 100).toFixed(0)}%`;
        const fontSize = Math.max(9, 10.5 / state.zoom);
        targetCtx.font = `600 ${fontSize}px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif`;
        const textW = targetCtx.measureText(tag).width;
        const padX = 4 / state.zoom;
        const padY = 2 / state.zoom;
        const labelH = fontSize + padY * 2;
        const labelY = y - labelH - 2 / state.zoom >= 0 ? y - labelH - 2 / state.zoom : y + h + 2 / state.zoom;

        targetCtx.setLineDash([]);
        targetCtx.fillStyle = isSelected ? "rgba(29, 78, 216, 0.92)" : "rgba(28, 36, 48, 0.84)";
        targetCtx.fillRect(x, labelY, textW + padX * 2, labelH);
        targetCtx.fillStyle = "#ffffff";
        targetCtx.textBaseline = "top";
        targetCtx.fillText(tag, x + padX, labelY + padY);
        targetCtx.restore();
      }
    }

    targetCtx.restore();
  }

  function drawCanvas() {
    const { width, height, dpr } = resizeCanvasToViewport();
    drawScene(ctx, width, height, dpr);
  }

  function resetSummary() {
    el.statTotal.textContent = "--";
    el.statHigh.textContent = "--";
    el.statBorderline.textContent = "--";
    el.statLatency.textContent = "--";
    el.adjudicationProgress.textContent = "0 reviewed";
    el.clinicalSummary.innerHTML = `
      <p class="summary-lead">Patch loaded &mdash; ready for analysis.</p>
      <p class="summary-detail">Click <strong>Analyze Slide Patch</strong> to localize candidate cells and compute Grad-CAM saliency.</p>
    `;
  }

  function updateSummaryAndMetrics() {
    const total = state.detections.length;
    const highCount = state.detections.filter((d) => d.confidence >= BORDERLINE_UPPER).length;
    const borderlineCount = total - highCount;
    const latency = state.lastResult ? `${Math.round(state.lastResult.inference_time_ms)} ms` : "--";

    el.statTotal.textContent = String(total);
    el.statHigh.textContent = String(highCount);
    el.statBorderline.textContent = String(borderlineCount);
    el.statLatency.textContent = latency;

    const reviewedCount = state.detections.filter((d) => Boolean(state.adjudications[d.id])).length;
    el.adjudicationProgress.textContent = `${reviewedCount}/${total} reviewed`;

    const domainName = state.task === "mitosis" ? "mitotic figure" : "abnormal cytology";
    if (total === 0) {
      el.clinicalSummary.innerHTML = `
        <p class="summary-lead">No ${domainName} candidates above ${state.threshold.toFixed(2)}.</p>
        <p class="summary-detail">
          Completed in ${latency}. Consider lowering the review threshold if weak chromatin figures are suspected.
        </p>
      `;
    } else {
      const parts = [];
      if (highCount > 0) parts.push(`${highCount} high-confidence (&ge;0.75)`);
      if (borderlineCount > 0) parts.push(`${borderlineCount} borderline (${state.threshold.toFixed(2)}&ndash;0.74)`);
      el.clinicalSummary.innerHTML = `
        <p class="summary-lead">${total} ${domainName} candidate${total > 1 ? "s" : ""} localized.</p>
        <p class="summary-detail">
          Breakdown: ${parts.join(", ")}. Completed in ${latency}. Inspect borderline candidates for mimickers before sign-off.
        </p>
      `;
    }
  }

  function renderCandidateList() {
    if (!state.detections.length) {
      el.candidateList.innerHTML = `<p class="empty-candidates">No candidates above threshold.</p>`;
      return;
    }

    el.candidateList.innerHTML = "";
    for (const det of state.detections) {
      const mimickerProb = typeof det.mimicker_prob === "number" ? det.mimicker_prob : 0.0;
      const isHigh =
        det.review_flag === "high_confidence" ||
        (det.confidence >= BORDERLINE_UPPER && mimickerProb < 0.35);
      const adj = state.adjudications[det.id] || "";
      const card = document.createElement("div");
      card.className = `candidate-card${det.id === state.selectedId ? " selected" : ""}`;
      card.innerHTML = `
        <div class="card-top">
          <span class="card-id">${det.id} &middot; ${det.label}</span>
          <span class="conf-badge ${isHigh ? "high" : "borderline"}">
            ${isHigh ? "High Confidence" : "Borderline / Mimicker"}
          </span>
        </div>
        <div class="card-meta">
          <span>Target Conf: <strong>${(det.confidence * 100).toFixed(1)}%</strong></span>
          <span>Mimicker Risk: <strong>${(mimickerProb * 100).toFixed(1)}%</strong></span>
        </div>
        <div class="card-coords">bbox [${det.bbox.join(", ")}] &middot; Heatmap ${(det.heatmap_score * 100).toFixed(0)}%</div>
        <div class="adj-actions">
          <button type="button" class="adj-btn ${adj === "confirm" ? "active-confirm" : ""}" data-adj="confirm">Confirm</button>
          <button type="button" class="adj-btn ${adj === "mimicker" ? "active-mimicker" : ""}" data-adj="mimicker">Mimicker</button>
          <button type="button" class="adj-btn ${adj === "ignore" ? "active-ignore" : ""}" data-adj="ignore">Ignore</button>
        </div>
      `;

      card.addEventListener("click", (evt) => {
        const btn = evt.target.closest("[data-adj]");
        if (btn) {
          evt.stopPropagation();
          const chosen = btn.dataset.adj;
          state.adjudications[det.id] = state.adjudications[det.id] === chosen ? "" : chosen;
          updateSummaryAndMetrics();
          renderCandidateList();
          drawCanvas();
          return;
        }
        state.selectedId = det.id;
        centerOnBox(det.bbox);
        renderCandidateList();
      });

      el.candidateList.appendChild(card);
    }
  }

  async function runAnalysis() {
    if (!state.file) return;
    setError("");
    el.btnAnalyze.disabled = true;
    el.btnAnalyze.textContent = "Analyzing...";

    const form = new FormData();
    form.append("file", state.file, state.fileName);
    form.append("task", state.task);
    form.append("use_denoiser", String(state.useDenoiser));
    form.append("include_gradcam", String(state.includeGradcam));
    form.append("conf_threshold", state.threshold.toFixed(2));
    form.append("use_tta", "true");

    try {
      const res = await fetch(`${API_BASE}/api/predict`, {
        method: "POST",
        body: form,
        signal: AbortSignal.timeout(PREDICT_TIMEOUT_MS),
      });

      if (!res.ok) {
        let detail = `Server returned HTTP ${res.status}`;
        try {
          const errJson = await res.json();
          if (errJson.detail) detail = errJson.detail;
        } catch (_ignored) {}
        throw new Error(detail);
      }

      const data = await res.json();
      state.lastResult = data;
      state.detections = Array.isArray(data.detections) ? data.detections : [];
      state.adjudications = {};
      state.selectedId = state.detections.length ? state.detections[0].id : null;

      if (data.denoised_image) {
        state.denoisedImage = await loadImageElement(data.denoised_image);
        el.srcDenoised.disabled = false;
      } else {
        state.denoisedImage = null;
        state.sourceLayer = "original";
        el.srcOriginal.classList.add("active");
        el.srcDenoised.classList.remove("active");
        el.srcDenoised.disabled = true;
      }

      if (data.gradcam_image) {
        state.gradcamImage = await loadImageElement(data.gradcam_image);
      } else {
        state.gradcamImage = null;
      }

      el.btnExportNote.disabled = false;
      updateSummaryAndMetrics();
      renderCandidateList();
      drawCanvas();
    } catch (err) {
      if (err.name === "TimeoutError" || err.name === "AbortError") {
        setError("Inference timed out after 25 seconds on CPU.");
      } else {
        setError(`Analysis failed: ${err.message}`);
      }
    } finally {
      el.btnAnalyze.disabled = !state.file;
      el.btnAnalyze.textContent = "Analyze Slide Patch";
    }
  }

  function exportClinicalNote() {
    if (!state.lastResult) return;
    const now = new Date().toISOString();
    const lines = [
      "PATHOLOGY REVIEW WORKSTATION - PATCH REVIEW NOTE",
      "=================================================",
      `Timestamp (UTC): ${now}`,
      `Patch Filename:  ${state.fileName}`,
      `Analysis Task:   ${state.task === "mitosis" ? "H&E Mitosis" : "Pap Cytology"}`,
      `Review Threshold:${state.threshold.toFixed(2)} (Borderline < ${BORDERLINE_UPPER.toFixed(2)})`,
      `Denoiser Applied:${state.lastResult.denoiser_applied ? "Yes" : "No"}`,
      `Grad-CAM Active: ${state.lastResult.gradcam_generated ? "Yes" : "No"}`,
      `Inference Time:  ${state.lastResult.inference_time_ms} ms`,
      `Total Candidates:${state.detections.length}`,
      "",
      "CANDIDATE ADJUDICATION",
      "----------------------",
    ];

    if (!state.detections.length) {
      lines.push("No candidates detected above configured threshold.");
    } else {
      for (const det of state.detections) {
        const tier = det.confidence >= BORDERLINE_UPPER ? "High Confidence" : "Borderline";
        const adj = state.adjudications[det.id] ? state.adjudications[det.id].toUpperCase() : "UNREVIEWED";
        lines.push(
          `${det.id} | ${det.label} | Conf: ${(det.confidence * 100).toFixed(1)}% (${tier}) | ` +
          `Heatmap: ${(det.heatmap_score * 100).toFixed(1)}% | BBox: [${det.bbox.join(", ")}] | Decision: ${adj}`
        );
      }
    }

    const blob = new Blob([lines.join("\n") + "\n"], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${state.fileName.replace(/\.[^.]+$/, "")}_review_note.txt`;
    a.click();
    URL.revokeObjectURL(url);
  }

  function exportAnnotatedPng() {
    if (!state.originalImage) return;
    const off = document.createElement("canvas");
    const iw = state.originalImage.naturalWidth || 256;
    const ih = state.originalImage.naturalHeight || 256;
    off.width = iw;
    off.height = ih;
    const octx = off.getContext("2d");

    const saved = { zoom: state.zoom, panX: state.panX, panY: state.panY };
    state.zoom = 1;
    state.panX = 0;
    state.panY = 0;
    drawScene(octx, iw, ih, 1);
    state.zoom = saved.zoom;
    state.panX = saved.panX;
    state.panY = saved.panY;

    const a = document.createElement("a");
    a.href = off.toDataURL("image/png");
    a.download = `${state.fileName.replace(/\.[^.]+$/, "")}_annotated.png`;
    a.click();
  }

  function bindEvents() {
    el.taskMitosis.addEventListener("click", () => updateTaskUI("mitosis"));
    el.taskPap.addEventListener("click", () => updateTaskUI("pap"));

    el.dropzone.addEventListener("click", () => el.fileInput.click());
    el.dropzone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        el.fileInput.click();
      }
    });

    el.fileInput.addEventListener("change", async (e) => {
      const f = e.target.files && e.target.files[0];
      if (f) await setActiveFile(f, f.name);
      el.fileInput.value = "";
    });

    el.dropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      el.dropzone.classList.add("drag-over");
    });
    el.dropzone.addEventListener("dragleave", () => {
      el.dropzone.classList.remove("drag-over");
    });
    el.dropzone.addEventListener("drop", async (e) => {
      e.preventDefault();
      el.dropzone.classList.remove("drag-over");
      const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      if (f) await setActiveFile(f, f.name);
    });

    el.btnSampleMitosis.addEventListener("click", () => createSyntheticSample("mitosis"));
    el.btnSamplePap.addEventListener("click", () => createSyntheticSample("pap"));

    el.toggleDenoiser.addEventListener("change", () => {
      state.useDenoiser = el.toggleDenoiser.checked;
    });
    el.toggleGradcam.addEventListener("change", () => {
      state.includeGradcam = el.toggleGradcam.checked;
    });
    el.thresholdSlider.addEventListener("input", () => {
      state.threshold = parseFloat(el.thresholdSlider.value);
      el.thresholdValue.textContent = state.threshold.toFixed(2);
    });

    el.btnAnalyze.addEventListener("click", runAnalysis);
    el.btnExportNote.addEventListener("click", exportClinicalNote);
    el.btnExportPng.addEventListener("click", exportAnnotatedPng);

    el.layerDetections.addEventListener("change", () => {
      state.showDetections = el.layerDetections.checked;
      drawCanvas();
    });
    el.layerGradcam.addEventListener("change", () => {
      state.showGradcam = el.layerGradcam.checked;
      drawCanvas();
    });
    el.gradcamOpacity.addEventListener("input", () => {
      state.gradcamOpacity = parseInt(el.gradcamOpacity.value, 10) / 100;
      drawCanvas();
    });

    el.srcOriginal.addEventListener("click", () => {
      state.sourceLayer = "original";
      el.srcOriginal.classList.add("active");
      el.srcDenoised.classList.remove("active");
      drawCanvas();
    });
    el.srcDenoised.addEventListener("click", () => {
      if (!state.denoisedImage) return;
      state.sourceLayer = "denoised";
      el.srcDenoised.classList.add("active");
      el.srcOriginal.classList.remove("active");
      drawCanvas();
    });

    el.btnZoomFit.addEventListener("click", fitViewport);

    // Zoom with mouse wheel around cursor
    el.viewport.addEventListener(
      "wheel",
      (e) => {
        if (!state.originalImage) return;
        e.preventDefault();
        const rect = el.viewport.getBoundingClientRect();
        const mx = e.clientX - rect.left;
        const my = e.clientY - rect.top;
        const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
        const nextZoom = Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, state.zoom * factor));
        const ratio = nextZoom / state.zoom;
        state.panX = mx - (mx - state.panX) * ratio;
        state.panY = my - (my - state.panY) * ratio;
        state.zoom = nextZoom;
        updateZoomReadout();
        drawCanvas();
      },
      { passive: false }
    );

    // Pan with click-and-drag
    el.viewport.addEventListener("mousedown", (e) => {
      if (!state.originalImage) return;
      state.isPanning = true;
      state.panStartX = e.clientX - state.panX;
      state.panStartY = e.clientY - state.panY;
      el.viewport.classList.add("panning");
    });

    window.addEventListener("mousemove", (e) => {
      if (!state.isPanning) return;
      state.panX = e.clientX - state.panStartX;
      state.panY = e.clientY - state.panStartY;
      drawCanvas();
    });

    window.addEventListener("mouseup", () => {
      if (!state.isPanning) return;
      state.isPanning = false;
      el.viewport.classList.remove("panning");
    });

    window.addEventListener("resize", () => {
      drawCanvas();
    });
  }

  bindEvents();
  fetchSystemStatus();
  drawCanvas();
})();
