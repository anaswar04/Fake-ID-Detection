"""Layer 5: Explainable decision engine, trust scoring, and visual annotation."""

from __future__ import annotations

import base64
import time
import cv2
import numpy as np

from backend.detector.forensics import run_forensics
from backend.detector.ocr_barcode import evaluate_ocr_and_barcode, scan_ocr_and_qr_raw
from backend.detector.preprocess import preprocess_card
from backend.detector.template_check import run_template_check
from backend.models import AnalysisResult, Finding, ForensicMetrics

CRESTWOOD_PHOTO_BOX = [36, 144, 246, 394]
CRESTWOOD_FIELD_BOXES = [
    [272, 144, 635, 198],
    [272, 208, 635, 262],
    [272, 272, 635, 326],
    [272, 340, 445, 396],
    [454, 340, 635, 396],
]


def _to_data_url(bgr: np.ndarray, quality: int = 90) -> str:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to encode image output.")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _draw_annotations(
    aligned_bgr: np.ndarray,
    findings: list[Finding],
    detected_photo_box: list[int] | None,
    qr_box: list[int] | None,
) -> np.ndarray:
    canvas = aligned_bgr.copy()
    colors = {
        "pass": (64, 185, 82),
        "warn": (20, 175, 245),
        "fail": (48, 52, 238),
    }

    order = {"pass": 0, "warn": 1, "fail": 2}
    annotated_regions = [f for f in findings if f.region is not None]
    annotated_regions.sort(key=lambda f: order.get(f.status, 0))

    for f in annotated_regions:
        x1, y1, x2, y2 = f.region  # type: ignore[misc]
        col = colors.get(f.status, (200, 200, 200))
        thickness = 3 if f.status == "fail" else 2
        cv2.rectangle(canvas, (x1, y1), (x2, y2), col, thickness)

        tag = f"[{f.status.upper()}] {f.title[:34]}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        ty = max(y1 - 6, th + 6)
        cv2.rectangle(canvas, (x1, ty - th - 6), (min(x1 + tw + 10, 854), ty + 2), col, -1)
        cv2.putText(
            canvas,
            tag,
            (x1 + 5, ty - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    if not any(f.status in ("fail", "warn") for f in findings):
        boxes_to_mark = []
        if detected_photo_box:
            boxes_to_mark.append(("PHOTO VERIFIED", detected_photo_box))
        if qr_box:
            boxes_to_mark.append(("QR VERIFIED", qr_box))
        for label, (x1, y1, x2, y2) in boxes_to_mark:
            cv2.rectangle(canvas, (x1, y1), (x2, y2), colors["pass"], 2)
            ty = max(y1, 20)
            cv2.rectangle(canvas, (x1, ty - 20), (min(x1 + 130, 854), ty), colors["pass"], -1)
            cv2.putText(canvas, label, (x1 + 5, ty - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 1, cv2.LINE_AA)

    return canvas


def analyze_id_card(
    image_bytes: bytes,
    filename: str = "uploaded_card.jpg",
    mode: str = "auto",
) -> AnalysisResult:
    t0 = time.perf_counter()

    prep = preprocess_card(image_bytes)
    raw_scan = scan_ocr_and_qr_raw(prep.aligned_bgr)
    template = run_template_check(prep.aligned_bgr, ocr_lines=raw_scan.raw_lines, requested_mode=mode)

    is_crestwood = template.verification_mode == "crestwood"
    forensics = run_forensics(
        prep.aligned_bgr,
        image_bytes=image_bytes,
        text_boxes=raw_scan.text_boxes,
        qr_box=raw_scan.qr_box,
        known_photo_box=CRESTWOOD_PHOTO_BOX if is_crestwood else None,
        known_field_boxes=CRESTWOOD_FIELD_BOXES if is_crestwood else None,
        universal_mode=not is_crestwood,
    )
    ocr_qr = evaluate_ocr_and_barcode(raw_scan, verification_mode=template.verification_mode)

    all_findings: list[Finding] = []
    all_findings.extend(prep.findings)
    all_findings.extend(forensics.findings)
    all_findings.extend(template.findings)
    all_findings.extend(ocr_qr.findings)

    priority = {"fail": 0, "warn": 1, "pass": 2}
    all_findings.sort(key=lambda f: priority.get(f.status, 3))

    score = 100
    fail_count = 0
    warn_count = 0
    for f in all_findings:
        if f.status == "fail":
            fail_count += 1
            if f.layer in ("ocr_qr", "registry"):
                score -= 32
            elif f.layer == "forensics":
                score -= 30
            else:
                score -= 26
        elif f.status == "warn":
            warn_count += 1
            score -= 16

    trust_score = max(0, min(100, score))

    mode_label = (
        template.matched_template_name
        if template.matched_template_name
        else "Universal Any-ID Mode"
    )

    if fail_count >= 1:
        trust_score = min(trust_score, 48)
        verdict = "FAKE"
        top_reasons = [f.title for f in all_findings if f.status == "fail"][:2]
        summary = (
            f"REJECTED ({mode_label}) — Forgery or tampering indicators detected ({'; '.join(top_reasons)}). "
            "Do not grant access; escalate to security supervisor."
        )
    elif warn_count >= 1 or trust_score < 82:
        trust_score = max(trust_score, 45)
        verdict = "SUSPICIOUS"
        top_reasons = [f.title for f in all_findings if f.status == "warn"][:2]
        summary = (
            f"HOLD FOR REVIEW ({mode_label}) — Verification inconclusive or card flagged ({'; '.join(top_reasons)}). "
            "Request physical inspection or clearer re-scan."
        )
    else:
        verdict = "GENUINE"
        holder = ocr_qr.extracted.name or "Cardholder"
        cid = ocr_qr.extracted.card_id or "extracted ID"
        if is_crestwood:
            summary = (
                f"VERIFIED GENUINE — {holder} ({cid}) passed pixel forensics, template match, "
                "QR cross-check, and campus registry validation."
            )
        else:
            summary = (
                f"VERIFIED GENUINE ({mode_label}) — {holder} ({cid}) passed pixel forensics, "
                "metadata inspection, OCR consistency, and date checks."
            )

    annotated_bgr = _draw_annotations(
        prep.aligned_bgr,
        all_findings,
        detected_photo_box=forensics.detected_photo_box,
        qr_box=raw_scan.qr_box or ([658, 144, 820, 306] if is_crestwood else None),
    )
    elapsed_ms = max(1, int((time.perf_counter() - t0) * 1000))

    metrics = ForensicMetrics(
        verification_mode=template.verification_mode,
        matched_template=template.matched_template_name,
        perspective_warped=prep.perspective_warped,
        blur_score=prep.blur_score,
        glare_ratio=prep.glare_ratio,
        ela_mean=forensics.ela_mean,
        photo_ela_ratio=forensics.photo_ela_ratio,
        text_ela_ratio=forensics.text_ela_ratio,
        global_hotspot_ratio=forensics.global_hotspot_ratio,
        photo_border_anomaly=forensics.photo_border_anomaly,
        template_similarity=template.template_similarity,
        header_color_distance=template.header_color_distance,
        metadata_software=forensics.metadata_software,
    )

    return AnalysisResult(
        verdict=verdict,
        trust_score=trust_score,
        scan_time_ms=elapsed_ms,
        filename=filename,
        summary=summary,
        findings=all_findings,
        extracted=ocr_qr.extracted,
        qr_comparison=ocr_qr.qr_comparison,
        registry_match=ocr_qr.registry_match,
        metrics=metrics,
        aligned_image_b64=_to_data_url(prep.aligned_bgr),
        annotated_image_b64=_to_data_url(annotated_bgr),
        ela_heatmap_b64=_to_data_url(forensics.ela_heatmap_bgr),
    )
