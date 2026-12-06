# GateShield AI — Fake ID Card Detector

A working web prototype built for campus gates, exam halls, and event check-ins that inspects a photo or scan of an ID card and classifies it as **`GENUINE`**, **`SUSPICIOUS`**, or **`FAKE`** — along with clear, explainable reasons, visual tampering heatmaps, and OCR/QR cross-verification.

---

## Problem Statement

Campus gates, exam halls, and event check-ins receive hundreds of ID cards every morning. Forged or tampered IDs slip through when security staff only glance at the photo. **GateShield AI** solves this with an automated, explainable multi-layer verification pipeline designed for both high-throughput morning check-ins and deep forensic review.

---

## Key Features

- **3-Way Verdict with Explainable Reasons**: Clearly distinguishes **`GENUINE`**, **`SUSPICIOUS`** (blur/glare, expired ID, or inconclusive scan requiring re-scan), and **`FAKE`** (portrait splice, overwritten text, QR contradiction, template forgery, or editing software traces), paired with a `0–100` Trust Score.
- **Visual Forensics Inspector**: Interactive tabs to toggle between **Annotated Detections** (red/amber/green bounding boxes over exact flagged zones), **Error Level Analysis (ELA) Heatmap**, and **Perspective-Aligned Scan**.
- **Dual Verification Modes (`Auto`, `Universal Any-ID`, & Enrolled Templates)**:
  - **Enrolled Template Mode**: Verifies brand palette, institutional crest correlation, ID syntax, QR schema, and registry records (includes built-in *Crestwood Institute* demo template + one-click **Enroll Reference ID** for any custom organization/college card).
  - **Universal Any-ID Mode**: Dynamically locates the portrait box and OCR text bounding boxes on *any* arbitrary uploaded ID layout without false template rejections.
- **QR vs. Printed Text & Registry Cross-Check**: Extracts printed text via `RapidOCR`, decodes QR codes via `OpenCV`, and flags contradictions between printed fields, QR payloads, and the campus registry.
- **Live Webcam Capture & Morning Gate Batch Triage**: Supports drag-and-drop uploads, live webcam capture, 7 one-click demo presets, and a batch queue summary table for morning gate throughput.

---

## 5-Layer Verification Architecture

1. **Layer 1 — Card Detection & Quality Assessment** ([preprocess.py](backend/detector/preprocess.py))
   - Detects angled cards against desk/camera backgrounds and warps them to standard CR80 geometry (`856×540`).
   - Evaluates Laplacian sharpness (blur), specular glare ratio, and luminance.
2. **Layer 2 — Pixel & Metadata Forensics** ([forensics.py](backend/detector/forensics.py))
   - Generates an **Error Level Analysis (ELA)** heatmap (`cv2.COLORMAP_INFERNO`) by re-compressing at JPEG Q90 and measuring localized residual anomalies across the portrait box, individual OCR text lines, and surface tiles.
   - Detects portrait paste-border seams and noise floor mismatches (`photo_border_anomaly`).
   - Inspects EXIF/PNG metadata for editing software traces (`Photoshop`, `GIMP`, `Canva`, `Photopea`, etc.).
3. **Layer 3 — Template & Brand Verification** ([template_check.py](backend/detector/template_check.py))
   - Compares header/footer colors and emblem/crest correlation against enrolled reference templates, or seamlessly falls back to Universal Any-ID Mode.
4. **Layer 4 — OCR, QR Cross-Check & Registry Validation** ([ocr_barcode.py](backend/detector/ocr_barcode.py))
   - Runs `RapidOCR` and `OpenCV QRCodeDetector`, parses structured fields (`Name`, `ID`, `Department`, `Issued`, `Expires`), checks date logic/expiration, and cross-verifies printed text against QR data and `data/registry.json`.
5. **Layer 5 — Explainable Decision & Annotation Engine** ([scorer.py](backend/detector/scorer.py))
   - Aggregates all layer findings into `GENUINE`, `SUSPICIOUS`, or `FAKE`, computes the trust score, and renders annotated overlay visuals.

---

## Tech Stack

- **Backend**: Python 3.11, FastAPI, Uvicorn, Pydantic
- **Computer Vision & Forensics**: OpenCV, Pillow, NumPy, SciPy
- **OCR & QR**: `rapidocr-onnxruntime` (ONNX PaddleOCR), `cv2.QRCodeDetector`, `qrcode`
- **Frontend**: Vanilla HTML5, CSS3, JavaScript (REST API + WebRTC Webcam Capture)

---

## Project Structure

```text
Fake_id_detection/
├── backend/
│   ├── main.py                  # FastAPI server, REST endpoints, static UI serving
│   ├── models.py                # Pydantic response & telemetry schemas
│   └── detector/
│       ├── preprocess.py        # Card quad detection, perspective warp, blur/glare
│       ├── forensics.py         # ELA heatmap, splice seams, OCR-box ELA, EXIF check
│       ├── template_check.py    # Template matching, custom enrollment, auto-routing
│       ├── ocr_barcode.py       # RapidOCR extraction, QR decoding, registry lookup
│       └── scorer.py            # Scoring rules, verdict logic, visual annotations
├── frontend/
│   ├── index.html               # GateShield AI verification dashboard
│   ├── styles.css               # Security console UI theme
│   └── app.js                   # Upload, webcam, batch queue, forensics viewer
├── scripts/
│   └── generate_samples.py      # Generates 7 sample cards, reference template & registry
├── data/
│   ├── reference_template.png   # Built-in reference template
│   └── registry.json            # Mock institutional member registry
├── samples/                     # 7 ready-to-test Genuine / Suspicious / Fake IDs
├── tests/
│   └── test_pipeline.py         # End-to-end API & multi-mode test suite
├── requirements.txt
└── README.md
```

---

## Quickstart

```powershell
# 1. Clone the repository
git clone https://github.com/anaswar04/Fake-ID-Detection.git
cd Fake-ID-Detection

# 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) Regenerate sample dataset & reference assets
python scripts\generate_samples.py

# 5. Start the web server (API + Frontend)
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** in your browser.

---

## Sample Scenarios Included (`samples/`)

| Sample File | Attack / Condition | Expected Verdict | Primary Reasons Flagged |
| :--- | :--- | :--- | :--- |
| `01_genuine_arjun.jpg` | Clean valid student ID | **GENUINE** | Forensics clean, template/crest verified, QR & registry match |
| `02_genuine_angled_scan.jpg` | Tilted desk scan | **GENUINE** | Auto-rectified via perspective warp; all checks pass |
| `03_suspicious_blurry_glare.jpg` | Heavy blur + specular glare | **SUSPICIOUS** | Low sharpness & overexposure — rescan requested (not falsely Fake) |
| `04_suspicious_expired_card.jpg` | Valid card expired in 2024 | **SUSPICIOUS** | Authentic layout & QR, but expired date & registry `EXPIRED` |
| `05_fake_photo_swap.jpg` | Spliced portrait from another JPEG | **FAKE** | High portrait ELA discrepancy + boundary paste-seam anomaly |
| `06_fake_text_tamper.jpg` | Overwritten ID number & expiry | **FAKE** | Localized text ELA spike, QR contradiction, missing registry ID |
| `07_fake_forged_template.jpg` | Counterfeit design & bogus QR | **FAKE** | Header color mismatch, institution typo, invalid ID schema, non-official QR |

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Service health check |
| `GET` | `/api/samples` | List built-in demo sample presets |
| `POST` | `/api/analyze` | Analyze uploaded ID image (`file`, optional `mode`) |
| `POST` | `/api/analyze-sample/{filename}` | Run verification on a preset sample |
| `POST` | `/api/batch-scan` | Run Morning Gate Batch across all sample IDs |
| `GET` | `/api/templates` | List built-in and custom enrolled templates |
| `POST` | `/api/templates/enroll` | Enroll a new reference ID template (`name`, `file`) |
| `GET` | `/api/registry` | View mock campus registry records |

---

## Run Verification Tests

```powershell
.\.venv\Scripts\python.exe tests\test_pipeline.py
```
