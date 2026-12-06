"""FastAPI backend for GateShield AI — Fake ID Card Detector."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.detector.ocr_barcode import scan_ocr_and_qr_raw
from backend.detector.preprocess import preprocess_card
from backend.detector.scorer import analyze_id_card
from backend.detector.template_check import (
    enroll_custom_template,
    get_template_image_path,
    list_enrolled_templates,
)
from backend.models import AnalysisResult

ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = ROOT / "samples"
DATA_DIR = ROOT / "data"
FRONTEND_DIR = ROOT / "frontend"

SAMPLE_METADATA: dict[str, dict[str, str]] = {
    "01_genuine_arjun.jpg": {
        "label": "Genuine Student ID",
        "tag": "Clean Scan",
        "description": "Valid Crestwood ID with consistent compression, matching QR, and active registry record.",
    },
    "02_genuine_angled_scan.jpg": {
        "label": "Angled Desk Scan",
        "tag": "Perspective Warp",
        "description": "Tilted photo of a genuine card on a dark desk — auto-rectified before verification.",
    },
    "03_suspicious_blurry_glare.jpg": {
        "label": "Blurry + Glare Photo",
        "tag": "Low Quality",
        "description": "Genuine card photographed with heavy blur and specular glare — triggers rescan hold.",
    },
    "04_suspicious_expired_card.jpg": {
        "label": "Expired Authentic ID",
        "tag": "Expired",
        "description": "Authentic card & QR payload, but validity expired in 2024 — flagged for gate review.",
    },
    "05_fake_photo_swap.jpg": {
        "label": "Photo Swap Attack",
        "tag": "Face Splice",
        "description": "Portrait pasted from another JPEG source — caught by ELA & boundary splice forensics.",
    },
    "06_fake_text_tamper.jpg": {
        "label": "Edited ID & Expiry",
        "tag": "Text Forgery",
        "description": "ID number & expiry digitally overwritten — caught by ELA hotspot, QR contradiction & registry.",
    },
    "07_fake_forged_template.jpg": {
        "label": "Forged Counterfeit",
        "tag": "Fake Template",
        "description": "Wrong brand colors, header typo, invalid ID schema, and bogus QR link.",
    },
}

app = FastAPI(
    title="GateShield AI — Fake ID Card Detector",
    version="1.1.0",
    description="Multi-layer campus & universal ID verification prototype with pixel forensics, template matching, OCR, and QR cross-checking.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "GateShield AI"}


@app.get("/api/samples")
def list_samples() -> list[dict[str, str]]:
    if not SAMPLES_DIR.exists():
        return []
    items = []
    for p in sorted(SAMPLES_DIR.glob("*.jpg")):
        meta = SAMPLE_METADATA.get(
            p.name,
            {"label": p.stem, "tag": "Sample", "description": "Sample ID card image."},
        )
        items.append(
            {
                "filename": p.name,
                "label": meta["label"],
                "tag": meta["tag"],
                "description": meta["description"],
                "preview_url": f"/samples/{p.name}",
            }
        )
    return items


@app.get("/api/templates")
def get_templates() -> list[dict[str, Any]]:
    return list_enrolled_templates()


@app.get("/api/templates/{template_id}/preview")
def preview_template(template_id: str) -> FileResponse:
    p = get_template_image_path(template_id)
    if not p:
        raise HTTPException(status_code=404, detail="Template preview not found.")
    return FileResponse(p)


@app.post("/api/templates/enroll")
async def enroll_template(
    name: str = Form(...),
    file: UploadFile = File(...),
) -> dict[str, Any]:
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded reference image is empty.")
    try:
        prep = preprocess_card(content)
        raw_scan = scan_ocr_and_qr_raw(prep.aligned_bgr)
        header_hint = " ".join(
            it["text"] for it in raw_scan.items if it["cy"] < 120 and len(it["text"]) >= 4
        )[:60]
        record = enroll_custom_template(name=name, aligned_bgr=prep.aligned_bgr, header_hint=header_hint)
        return {"status": "enrolled", "template": record}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/analyze", response_model=AnalysisResult)
async def analyze_upload(
    file: UploadFile = File(...),
    mode: str = Form("auto"),
) -> AnalysisResult:
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    try:
        return analyze_id_card(content, filename=file.filename or "uploaded_card.jpg", mode=mode)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/analyze-sample/{filename}", response_model=AnalysisResult)
def analyze_sample(filename: str, mode: str = "auto") -> AnalysisResult:
    safe_name = Path(filename).name
    target = SAMPLES_DIR / safe_name
    if not target.exists():
        raise HTTPException(status_code=404, detail=f"Sample '{safe_name}' not found.")
    return analyze_id_card(target.read_bytes(), filename=safe_name, mode=mode)


@app.post("/api/batch-scan")
def batch_scan_samples() -> dict[str, Any]:
    if not SAMPLES_DIR.exists():
        raise HTTPException(status_code=404, detail="Samples directory not found.")
    results: list[AnalysisResult] = []
    for p in sorted(SAMPLES_DIR.glob("*.jpg")):
        results.append(analyze_id_card(p.read_bytes(), filename=p.name, mode="auto"))

    counts = {"GENUINE": 0, "SUSPICIOUS": 0, "FAKE": 0}
    for r in results:
        counts[r.verdict] = counts.get(r.verdict, 0) + 1

    avg_ms = int(sum(r.scan_time_ms for r in results) / max(len(results), 1))
    return {
        "total_scanned": len(results),
        "counts": counts,
        "avg_scan_time_ms": avg_ms,
        "results": [r.model_dump() for r in results],
    }


@app.get("/api/registry")
def get_registry() -> dict[str, Any]:
    reg_path = DATA_DIR / "registry.json"
    if not reg_path.exists():
        return {}
    return json.loads(reg_path.read_text(encoding="utf-8"))


if SAMPLES_DIR.exists():
    app.mount("/samples", StaticFiles(directory=str(SAMPLES_DIR)), name="samples")

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
def serve_index() -> FileResponse:
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(index_file)
