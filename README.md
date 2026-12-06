# GateShield AI — Fake ID Card Detector

Working web prototype for detecting **Genuine**, **Suspicious**, and **Fake** campus/event ID cards with clear, explainable reasons.

## Architecture (5-Layer Verification Pipeline)

1. **Card Detection & Perspective Rectification** (`backend/detector/preprocess.py`)
   - Auto-detects angled IDs on desk/camera backgrounds and warps to standard CR80 geometry (`856x540`).
   - Measures Laplacian sharpness (blur), specular glare, and lighting quality.
2. **Visual & Pixel Forensics** (`backend/detector/forensics.py`)
   - Generates an **Error Level Analysis (ELA)** heatmap and compares photo & text-field compression residuals against the card baseline.
   - Detects portrait paste-border seams, noise discontinuities, and missing portraits.
3. **Template & Brand Verification** (`backend/detector/template_check.py`)
   - Compares header/footer brand colors and university crest correlation against `data/reference_template.png`.
4. **OCR, QR Cross-Check & Registry Validation** (`backend/detector/ocr_barcode.py`)
   - Extracts printed fields with `RapidOCR` and decodes QR codes with `OpenCV`.
   - Cross-verifies printed Name / ID / Expiry against the QR payload and `data/registry.json`, plus checks ID syntax and expiration dates.
5. **Explainable Decision Engine** (`backend/detector/scorer.py`)
   - Produces `GENUINE`, `SUSPICIOUS`, or `FAKE`, a 0–100 trust score, plain-English findings, and annotated bounding-box + ELA heatmap visuals.

## Quickstart

```powershell
# 1. Activate virtual environment
.\.venv\Scripts\Activate.ps1

# 2. (Optional) Regenerate sample dataset & reference template
python scripts\generate_samples.py

# 3. Start the web server (API + Frontend)
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

Open **http://127.0.0.1:8000** in your browser.

## Run Verification Tests

```powershell
.\.venv\Scripts\python.exe tests\test_pipeline.py
```

