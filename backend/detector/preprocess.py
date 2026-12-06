"""Layer 1: Card detection, perspective alignment, and image quality assessment."""

from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np

from backend.models import Finding

CARD_W = 856
CARD_H = 540
TARGET_ASPECT = CARD_W / CARD_H  # ~1.585


@dataclass
class PreprocessOutput:
    aligned_bgr: np.ndarray
    perspective_warped: bool
    blur_score: float
    glare_ratio: float
    brightness_mean: float
    findings: list[Finding]


def _order_points(pts: np.ndarray) -> np.ndarray:
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]  # top-left
    rect[2] = pts[np.argmax(s)]  # bottom-right
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]  # top-right
    rect[3] = pts[np.argmax(diff)]  # bottom-left
    return rect


def _detect_card_quad(image_bgr: np.ndarray) -> np.ndarray | None:
    h, w = image_bgr.shape[:2]
    total_area = float(h * w)

    # Sample thin outer border strip to estimate background color (when card sits on a desk/mat)
    border_pixels = np.concatenate(
        [
            image_bgr[:10, :, :].reshape(-1, 3),
            image_bgr[-10:, :, :].reshape(-1, 3),
            image_bgr[:, :10, :].reshape(-1, 3),
            image_bgr[:, -10:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_median = np.median(border_pixels, axis=0).astype(np.float32)
    border_std = float(border_pixels.std())

    candidate_masks: list[np.ndarray] = []

    # Method A: Color-distance foreground mask (works great even when navy header meets dark desk)
    if border_std < 35.0:
        dist = np.linalg.norm(image_bgr.astype(np.float32) - bg_median, axis=2)
        fg_mask = (dist > 22.0).astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
        candidate_masks.append(fg_mask)

    # Method B: Multi-channel Canny edge mask
    blurred = cv2.GaussianBlur(image_bgr, (5, 5), 0)
    edges = cv2.Canny(blurred, 35, 130)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
    candidate_masks.append(closed)

    for mask in candidate_masks:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:6]
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 0.22 * total_area or area > 0.90 * total_area:
                continue
            hull = cv2.convexHull(cnt)
            peri = cv2.arcLength(hull, True)
            for eps in (0.015, 0.02, 0.03, 0.04, 0.05):
                approx = cv2.approxPolyDP(hull, eps * peri, True)
                if len(approx) == 4 and cv2.isContourConvex(approx):
                    pts = approx.reshape(4, 2).astype(np.float32)
                    ordered = _order_points(pts)
                    top_w = np.linalg.norm(ordered[1] - ordered[0])
                    bot_w = np.linalg.norm(ordered[2] - ordered[3])
                    left_h = np.linalg.norm(ordered[3] - ordered[0])
                    right_h = np.linalg.norm(ordered[2] - ordered[1])
                    avg_w = 0.5 * (top_w + bot_w)
                    avg_h = 0.5 * (left_h + right_h)
                    if avg_h < 20:
                        continue
                    aspect = avg_w / avg_h
                    if 1.25 <= aspect <= 1.98:
                        return ordered
    return None


def preprocess_card(image_bytes: bytes) -> PreprocessOutput:
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Unable to decode image file. Please upload a valid JPG, PNG, or WEBP image.")

    quad = _detect_card_quad(bgr)
    warped = False
    if quad is not None:
        dst = np.array(
            [[0, 0], [CARD_W - 1, 0], [CARD_W - 1, CARD_H - 1], [0, CARD_H - 1]],
            dtype=np.float32,
        )
        M = cv2.getPerspectiveTransform(quad, dst)
        aligned = cv2.warpPerspective(bgr, M, (CARD_W, CARD_H), flags=cv2.INTER_CUBIC)
        warped = True
    else:
        aligned = cv2.resize(bgr, (CARD_W, CARD_H), interpolation=cv2.INTER_CUBIC)

    gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness_mean = float(gray.mean())

    # Measure glare as washed-out clipped highlights inside dark/content zones (photo + text + header)
    # Exclude QR white box [650:825, 140:315]
    roi_mask = np.zeros((CARD_H, CARD_W), dtype=bool)
    roi_mask[135:455, 30:640] = True
    clipped_pixels = (gray >= 253) & roi_mask
    glare_ratio = float(clipped_pixels.sum() / max(roi_mask.sum(), 1))

    findings: list[Finding] = []

    if warped:
        findings.append(
            Finding(
                layer="quality",
                status="pass",
                title="Card detected & perspective aligned",
                detail="Detected angled card contour and rectified to standard 856x540 ID geometry.",
            )
        )
    else:
        h, w = bgr.shape[:2]
        aspect = w / max(h, 1)
        if abs(aspect - TARGET_ASPECT) > 0.45:
            findings.append(
                Finding(
                    layer="quality",
                    status="warn",
                    title="Non-standard card aspect ratio",
                    detail=f"Input aspect ratio ({aspect:.2f}) differs from standard CR80 ID ({TARGET_ASPECT:.2f}); manual framing check advised.",
                )
            )

    if blur_score < 160.0:
        findings.append(
            Finding(
                layer="quality",
                status="warn",
                title="Significant image blur detected",
                detail=f"Sharpness score is low ({blur_score:.1f} < 160). Fine text and tamper artifacts may be obscured — request rescan.",
            )
        )
    else:
        findings.append(
            Finding(
                layer="quality",
                status="pass",
                title="Image sharpness acceptable",
                detail=f"Laplacian sharpness score {blur_score:.1f} meets verification threshold.",
            )
        )

    if glare_ratio > 0.035:
        findings.append(
            Finding(
                layer="quality",
                status="warn",
                title="Specular glare / overexposure over card body",
                detail=f"{glare_ratio * 100:.1f}% of the central card area is clipped/overexposed, which can hide printed tampering.",
                region=[240, 140, 620, 390],
            )
        )

    if brightness_mean < 65.0:
        findings.append(
            Finding(
                layer="quality",
                status="warn",
                title="Low lighting / underexposed scan",
                detail=f"Average card luminance is {brightness_mean:.0f}/255; capture under brighter gate lighting.",
            )
        )

    return PreprocessOutput(
        aligned_bgr=aligned,
        perspective_warped=warped,
        blur_score=round(blur_score, 2),
        glare_ratio=round(glare_ratio, 4),
        brightness_mean=round(brightness_mean, 2),
        findings=findings,
    )
