const fileInput = document.getElementById("file-input");
const modeSelect = document.getElementById("mode-select");
const dropzone = document.getElementById("dropzone");
const loadingPill = document.getElementById("loading-pill");
const loadingText = document.getElementById("loading-text");
const presetsGrid = document.getElementById("presets-grid");
const workspace = document.getElementById("workspace");

const verdictBanner = document.getElementById("verdict-banner");
const verdictBadge = document.getElementById("verdict-badge");
const resultFilename = document.getElementById("result-filename");
const resultMode = document.getElementById("result-mode");
const resultLatency = document.getElementById("result-latency");
const verdictSummary = document.getElementById("verdict-summary");
const trustScore = document.getElementById("trust-score");
const trustBar = document.getElementById("trust-bar");

const stageImg = document.getElementById("stage-img");
const stageCaption = document.getElementById("stage-caption");
const metricsGrid = document.getElementById("metrics-grid");
const findingsList = document.getElementById("findings-list");
const findingsCount = document.getElementById("findings-count");
const ocrConfBadge = document.getElementById("ocr-conf-badge");
const crosscheckTbody = document.getElementById("crosscheck-tbody");
const registryBox = document.getElementById("registry-box");
const rawOcrBox = document.getElementById("raw-ocr-box");

const enrollBtn = document.getElementById("enroll-btn");
const enrollModal = document.getElementById("enroll-modal");
const closeEnroll = document.getElementById("close-enroll");
const enrollForm = document.getElementById("enroll-form");
const enrollName = document.getElementById("enroll-name");
const enrollFile = document.getElementById("enroll-file");

const batchBtn = document.getElementById("batch-btn");
const batchSection = document.getElementById("batch-section");
const batchKpis = document.getElementById("batch-kpis");
const batchTbody = document.getElementById("batch-tbody");

const webcamBtn = document.getElementById("webcam-btn");
const webcamModal = document.getElementById("webcam-modal");
const closeWebcam = document.getElementById("close-webcam");
const webcamVideo = document.getElementById("webcam-video");
const webcamCanvas = document.getElementById("webcam-canvas");
const captureBtn = document.getElementById("capture-btn");

const registryBtn = document.getElementById("registry-btn");
const registryModal = document.getElementById("registry-modal");
const closeRegistry = document.getElementById("close-registry");
const registryTbody = document.getElementById("registry-tbody");

let currentResult = null;
let currentView = "annotated";
let webcamStream = null;
const sessionHistory = [];

function setLoading(active, msg = "Running 5-layer verification...") {
  loadingText.textContent = msg;
  loadingPill.classList.toggle("hidden", !active);
}

function escapeHtml(str) {
  if (str == null) return "";
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function renderStageImage() {
  if (!currentResult) return;
  const captions = {
    annotated: "Annotated Detections — Red boxes highlight tampered regions; amber marks warnings; green confirms verified zones.",
    ela: "Error Level Analysis (ELA) Heatmap — Bright orange/yellow hotspots reveal spliced portraits or overwritten text with mismatched JPEG compression.",
    aligned: "Rectified Card Scan — Perspective-corrected 856x540 card normalized to standard CR80 geometry.",
  };
  if (currentView === "ela") {
    stageImg.src = currentResult.ela_heatmap_b64;
  } else if (currentView === "aligned") {
    stageImg.src = currentResult.aligned_image_b64;
  } else {
    stageImg.src = currentResult.annotated_image_b64;
  }
  stageCaption.textContent = captions[currentView];
}

function renderResult(res, pushHistory = true) {
  currentResult = res;
  workspace.classList.remove("hidden");

  verdictBanner.className = `verdict-banner ${res.verdict}`;
  verdictBadge.className = `verdict-badge ${res.verdict}`;
  verdictBadge.textContent = res.verdict;
  resultFilename.textContent = res.filename;
  resultMode.textContent = res.metrics.matched_template
    ? `Template: ${res.metrics.matched_template}`
    : "Mode: Universal Any-ID";
  resultLatency.textContent = `${res.scan_time_ms} ms`;
  verdictSummary.textContent = res.summary;

  trustScore.textContent = `${res.trust_score}/100`;
  trustBar.style.width = `${res.trust_score}%`;
  const barColors = { GENUINE: "#10b981", SUSPICIOUS: "#f59e0b", FAKE: "#ef4444" };
  trustBar.style.background = barColors[res.verdict] || "#3b82f6";

  renderStageImage();

  // Metrics tiles
  const m = res.metrics;
  const tplVal = m.verification_mode === "universal" ? "Universal" : `${Math.round(m.template_similarity * 100)}%`;
  const tplWarn = m.verification_mode !== "universal" && m.template_similarity < 0.7;
  const tiles = [
    ["Sharpness (Blur)", m.blur_score.toFixed(0), m.blur_score < 160 ? "warn" : ""],
    ["Photo ELA Ratio", `${m.photo_ela_ratio.toFixed(2)}x`, m.photo_ela_ratio >= 2.4 ? "fail" : ""],
    ["Text ELA Variance", `${m.text_ela_ratio.toFixed(2)}x`, m.text_ela_ratio >= 1.85 ? "fail" : ""],
    ["Splice Edge Score", m.photo_border_anomaly.toFixed(2), m.photo_border_anomaly >= 0.72 ? "fail" : ""],
    ["Template Match", tplVal, tplWarn ? "fail" : ""],
    ["Auto-Rectified", m.perspective_warped ? "Yes (Warped)" : "Direct", ""],
  ];
  metricsGrid.innerHTML = tiles
    .map(
      ([label, val, cls]) => `
      <div class="metric-tile">
        <div class="metric-name">${escapeHtml(label)}</div>
        <div class="metric-val mono ${cls ? "match-bad" : ""}">${escapeHtml(val)}</div>
      </div>`
    )
    .join("");

  // Findings list
  const fails = res.findings.filter((f) => f.status === "fail").length;
  const warns = res.findings.filter((f) => f.status === "warn").length;
  const passes = res.findings.filter((f) => f.status === "pass").length;
  findingsCount.textContent = `${fails} fail · ${warns} warn · ${passes} pass`;

  findingsList.innerHTML = res.findings
    .map(
      (f) => `
      <li class="finding-item ${f.status}">
        <span class="status-pill ${f.status}">${escapeHtml(f.status)}</span>
        <div class="finding-body">
          <div class="finding-top">
            <span class="finding-title">${escapeHtml(f.title)}</span>
            <span class="layer-tag">${escapeHtml(f.layer)}</span>
          </div>
          <p class="finding-detail">${escapeHtml(f.detail)}</p>
        </div>
      </li>`
    )
    .join("");

  // OCR vs QR Cross-Check Table
  const ext = res.extracted;
  const qr = res.qr_comparison;
  ocrConfBadge.textContent = `OCR Conf: ${Math.round((ext.ocr_confidence || 0) * 100)}%`;

  const norm = (v) => (v || "").toUpperCase().replace(/[^A-Z0-9]/g, "");
  const rows = [
    ["Full Name", ext.name, qr.qr_name, norm(ext.name) && norm(qr.qr_name) ? norm(ext.name) === norm(qr.qr_name) : null],
    ["ID Number", ext.card_id, qr.qr_id, norm(ext.card_id) && norm(qr.qr_id) ? norm(ext.card_id) === norm(qr.qr_id) : null],
    ["Expiry Date", ext.expiry_date, qr.qr_exp, norm(ext.expiry_date) && norm(qr.qr_exp) ? norm(ext.expiry_date) === norm(qr.qr_exp) : null],
    ["Department", ext.department, "—", null],
    ["Issue Date", ext.issue_date, "—", null],
  ];

  crosscheckTbody.innerHTML = rows
    .map(([field, ocrVal, qrVal, ok]) => {
      let statusHtml = '<span class="match-na">N/A</span>';
      if (!qr.qr_found && field !== "Department" && field !== "Issue Date") {
        statusHtml = '<span class="match-na">No QR</span>';
      } else if (ok === true) {
        statusHtml = '<span class="match-ok">MATCH</span>';
      } else if (ok === false) {
        statusHtml = '<span class="match-bad">MISMATCH</span>';
      }
      return `
        <tr>
          <td><strong>${escapeHtml(field)}</strong></td>
          <td class="mono">${escapeHtml(ocrVal || "—")}</td>
          <td class="mono">${escapeHtml(qrVal || (qr.qr_found ? "Unparsed" : "Unreadable"))}</td>
          <td>${statusHtml}</td>
        </tr>`;
    })
    .join("");

  const reg = res.registry_match;
  const regColor = !reg.checked
    ? "#94a3b8"
    : reg.found && reg.matches_fields && reg.registry_status === "ACTIVE"
      ? "#34d399"
      : reg.found
        ? "#fbbf24"
        : "#f87171";
  registryBox.innerHTML = `
    <strong style="color:${regColor}">Campus Registry:</strong>
    <span>${escapeHtml(reg.details)}</span>
  `;

  const lines = ext.raw_lines || [];
  rawOcrBox.innerHTML = lines.length
    ? `<strong>Extracted OCR Lines (${lines.length}):</strong><div style="margin-top:4px">${lines
        .map((l) => `<span class="ocr-chip">${escapeHtml(l)}</span>`)
        .join("")}</div>`
    : `<strong>Extracted OCR Lines:</strong> None detected.`;

  if (pushHistory) {
    sessionHistory.unshift(res);
    if (sessionHistory.length > 15) sessionHistory.pop();
    renderBatchTable(sessionHistory);
  }
}

function renderBatchTable(results, summaryStats = null) {
  if (!results.length) return;
  batchSection.classList.remove("hidden");

  const counts = summaryStats
    ? summaryStats.counts
    : {
        GENUINE: results.filter((r) => r.verdict === "GENUINE").length,
        SUSPICIOUS: results.filter((r) => r.verdict === "SUSPICIOUS").length,
        FAKE: results.filter((r) => r.verdict === "FAKE").length,
      };
  const avgMs = summaryStats
    ? summaryStats.avg_scan_time_ms
    : Math.round(results.reduce((s, r) => s + r.scan_time_ms, 0) / results.length);

  batchKpis.innerHTML = `
    <span class="kpi-chip">Total: ${results.length}</span>
    <span class="kpi-chip" style="color:#34d399">Genuine: ${counts.GENUINE || 0}</span>
    <span class="kpi-chip" style="color:#fbbf24">Suspicious: ${counts.SUSPICIOUS || 0}</span>
    <span class="kpi-chip" style="color:#f87171">Fake: ${counts.FAKE || 0}</span>
    <span class="kpi-chip mono">Avg: ${avgMs} ms</span>
  `;

  batchTbody.innerHTML = "";
  results.forEach((r) => {
    const primary = r.findings.find((f) => f.status !== "pass") || r.findings[0];
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td class="mono">${escapeHtml(r.filename)}</td>
      <td>${escapeHtml(r.extracted.name || "Unreadable")}</td>
      <td class="mono">${escapeHtml(r.extracted.card_id || "—")}</td>
      <td><span class="mini-badge ${r.verdict}">${r.verdict}</span></td>
      <td class="mono">${r.trust_score}</td>
      <td class="mono">${r.scan_time_ms} ms</td>
      <td>${escapeHtml(primary ? primary.title : "All checks passed")}</td>
    `;
    tr.addEventListener("click", () => {
      renderResult(r, false);
      workspace.scrollIntoView({ behavior: "smooth", block: "start" });
    });
    batchTbody.appendChild(tr);
  });
}

async function loadTemplatesDropdown() {
  const resp = await fetch("/api/templates");
  const templates = await resp.json();
  const prev = modeSelect.value;
  modeSelect.innerHTML = `
    <option value="auto">Mode: Auto (Campus or Any-ID)</option>
    <option value="universal">Mode: Universal Any-ID</option>
  `;
  templates.forEach((t) => {
    const opt = document.createElement("option");
    opt.value = t.id;
    opt.textContent = `Template: ${t.name}`;
    modeSelect.appendChild(opt);
  });
  if ([...modeSelect.options].some((o) => o.value === prev)) {
    modeSelect.value = prev;
  }
}

async function analyzeFile(file) {
  setLoading(true, `Analyzing ${file.name}...`);
  try {
    const fd = new FormData();
    fd.append("file", file);
    fd.append("mode", modeSelect.value || "auto");
    const resp = await fetch("/api/analyze", { method: "POST", body: fd });
    if (!resp.ok) {
      const err = await resp.json().catch(() => ({}));
      throw new Error(err.detail || "Analysis failed");
    }
    const data = await resp.json();
    document.querySelectorAll(".preset-card").forEach((c) => c.classList.remove("active"));
    renderResult(data, true);
  } catch (err) {
    alert(err.message);
  } finally {
    setLoading(false);
  }
}

async function analyzeSample(filename, cardEl) {
  setLoading(true, `Verifying ${filename}...`);
  document.querySelectorAll(".preset-card").forEach((c) => c.classList.remove("active"));
  if (cardEl) cardEl.classList.add("active");
  try {
    const mode = encodeURIComponent(modeSelect.value || "auto");
    const resp = await fetch(`/api/analyze-sample/${encodeURIComponent(filename)}?mode=${mode}`, { method: "POST" });
    if (!resp.ok) throw new Error("Failed to analyze sample");
    const data = await resp.json();
    renderResult(data, true);
  } catch (err) {
    alert(err.message);
  } finally {
    setLoading(false);
  }
}

async function loadPresets() {
  const resp = await fetch("/api/samples");
  const samples = await resp.json();
  presetsGrid.innerHTML = "";
  samples.forEach((s, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "preset-card";
    btn.title = s.description;
    btn.innerHTML = `
      <img src="${escapeHtml(s.preview_url)}" alt="${escapeHtml(s.label)}" loading="lazy" />
      <div class="preset-title">${escapeHtml(s.label)}</div>
      <div class="preset-tag">${escapeHtml(s.tag)}</div>
    `;
    btn.addEventListener("click", () => analyzeSample(s.filename, btn));
    presetsGrid.appendChild(btn);

    if (idx === 0) {
      analyzeSample(s.filename, btn);
    }
  });
}

// Event Listeners
fileInput.addEventListener("change", (e) => {
  if (e.target.files?.[0]) analyzeFile(e.target.files[0]);
  fileInput.value = "";
});

dropzone.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("dragover");
});
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  if (e.dataTransfer.files?.[0]) analyzeFile(e.dataTransfer.files[0]);
});

document.querySelectorAll(".tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
    tab.classList.add("active");
    currentView = tab.dataset.view;
    renderStageImage();
  });
});

batchBtn.addEventListener("click", async () => {
  setLoading(true, "Running Morning Gate Batch across all sample IDs...");
  try {
    const resp = await fetch("/api/batch-scan", { method: "POST" });
    const data = await resp.json();
    renderBatchTable(data.results, data);
    if (data.results?.length) renderResult(data.results[0], false);
    batchSection.scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (err) {
    alert("Batch scan failed: " + err.message);
  } finally {
    setLoading(false);
  }
});

// Webcam modal
async function stopWebcam() {
  if (webcamStream) {
    webcamStream.getTracks().forEach((t) => t.stop());
    webcamStream = null;
  }
  webcamModal.classList.add("hidden");
}

webcamBtn.addEventListener("click", async () => {
  webcamModal.classList.remove("hidden");
  try {
    webcamStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" } });
    webcamVideo.srcObject = webcamStream;
  } catch (err) {
    alert("Could not access webcam: " + err.message);
    stopWebcam();
  }
});

closeWebcam.addEventListener("click", stopWebcam);

captureBtn.addEventListener("click", () => {
  if (!webcamVideo.videoWidth) return;
  webcamCanvas.width = webcamVideo.videoWidth;
  webcamCanvas.height = webcamVideo.videoHeight;
  webcamCanvas.getContext("2d").drawImage(webcamVideo, 0, 0);
  webcamCanvas.toBlob(
    (blob) => {
      if (blob) {
        const file = new File([blob], "webcam_gate_capture.jpg", { type: "image/jpeg" });
        stopWebcam();
        analyzeFile(file);
      }
    },
    "image/jpeg",
    0.92
  );
});

// Enroll reference modal
enrollBtn.addEventListener("click", () => enrollModal.classList.remove("hidden"));
closeEnroll.addEventListener("click", () => enrollModal.classList.add("hidden"));
enrollForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const file = enrollFile.files?.[0];
  const name = enrollName.value.trim();
  if (!file || !name) return;
  setLoading(true, `Enrolling template "${name}"...`);
  try {
    const fd = new FormData();
    fd.append("name", name);
    fd.append("file", file);
    const resp = await fetch("/api/templates/enroll", { method: "POST", body: fd });
    if (!resp.ok) {
      const err = await resp.json().catch(() => ({}));
      throw new Error(err.detail || "Failed to enroll template");
    }
    const data = await resp.json();
    await loadTemplatesDropdown();
    modeSelect.value = data.template.id;
    enrollModal.classList.add("hidden");
    enrollForm.reset();
    alert(`Enrolled "${data.template.name}". Future uploads matching this card will be verified against it.`);
  } catch (err) {
    alert(err.message);
  } finally {
    setLoading(false);
  }
});

// Registry modal
registryBtn.addEventListener("click", async () => {
  const resp = await fetch("/api/registry");
  const reg = await resp.json();
  registryTbody.innerHTML = Object.entries(reg)
    .map(
      ([id, info]) => `
      <tr>
        <td class="mono">${escapeHtml(id)}</td>
        <td>${escapeHtml(info.name)}</td>
        <td>${escapeHtml(info.department)}</td>
        <td class="mono">${escapeHtml(info.issue_date)}</td>
        <td class="mono">${escapeHtml(info.expiry_date)}</td>
        <td><span class="mini-badge ${info.status === "ACTIVE" ? "GENUINE" : "SUSPICIOUS"}">${escapeHtml(info.status)}</span></td>
      </tr>`
    )
    .join("");
  registryModal.classList.remove("hidden");
});

closeRegistry.addEventListener("click", () => registryModal.classList.add("hidden"));

loadTemplatesDropdown();
loadPresets();

