"""Layer 2: Universal visual & pixel forensics (ELA, splice seams, OCR-box ELA, metadata check)."""

from __future__ import annotations

import io
from dataclasses import dataclass
import cv2
import numpy as np
from PIL import Image, ExifTags

from backend.models import Finding

EDITING_TOOLS = (
    "photoshop",
    "gimp",
    "photopea",
    "picsart",
    "paint.net",
    "pixelmator",
    "affinity",
    "lightroom",
    "snapseed",
    "canva",
    "illustrator",
    "coreldraw",
    "inkscape",
)


@dataclass
class ForensicsOutput:
    ela_heatmap_bgr: np.ndarray
    ela_mean: float
    photo_ela_ratio: float
    text_ela_ratio: float
    global_hotspot_ratio: float
    photo_border_anomaly: float
    face_detected: bool
    detected_photo_box: list[int] | None
    metadata_software: str | None
    findings: list[Finding]


def _inspect_metadata_software(image_bytes: bytes | None) -> str | None:
    if not image_bytes:
        return None
    try:
        img = Image.open(io.BytesIO(image_bytes))
        candidates: list[str] = []
        for k, v in (img.info or {}).items():
            if isinstance(v, (str, bytes)):
                candidates.append(f"{k}: {v}")
        exif = img.getexif()
        if exif:
            for tag_id, val in exif.items():
                tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
                if tag_name in ("Software", "ProcessingSoftware", "Artist", "ImageDescription"):
                    candidates.append(f"{tag_name}: {val}")
        joined = " | ".join(candidates).lower()
        for tool in EDITING_TOOLS:
            if tool in joined:
                return tool.title()
    except Exception:
        return None
    return None


def _compute_ela(bgr: np.ndarray, quality: int = 90) -> tuple[np.ndarray, np.ndarray]:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    resaved_rgb = np.array(Image.open(buf).convert("RGB"), dtype=np.float32)
    diff = np.abs(rgb.astype(np.float32) - resaved_rgb)
    ela_gray = diff.mean(axis=2)
    ela_vis = np.clip(diff * 14.0, 0, 255).astype(np.uint8)
    ela_heat = cv2.applyColorMap(cv2.cvtColor(ela_vis, cv2.COLOR_RGB2GRAY), cv2.COLORMAP_INFERNO)
    return ela_gray, ela_heat


def _boxes_overlap(a: list[int], b: list[int], pad: int = 0) -> bool:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad
    return not (ax2 < bx1 or ax1 > bx2 or ay2 < by1 or ay1 > by2)


def _locate_portrait_box(
    bgr: np.ndarray,
    text_boxes: list[list[int]],
    qr_box: list[int] | None,
    known_photo_box: list[int] | None = None,
) -> tuple[list[int] | None, bool]:
    """Locate portrait box either from known template or dynamically on any ID layout."""
    if known_photo_box is not None:
        x1, y1, x2, y2 = known_photo_box
        photo = bgr[y1:y2, x1:x2]
        if photo.size == 0:
            return None, False
        center = photo[int(photo.shape[0] * 0.18) : int(photo.shape[0] * 0.72), int(photo.shape[1] * 0.22) : int(photo.shape[1] * 0.78)]
        bg = photo[4:28, 4:28]
        ok = float(center.std()) > 16.0 and float(np.linalg.norm(center.mean(axis=(0, 1)) - bg.mean(axis=(0, 1)))) > 12.0
        return known_photo_box, ok

    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    # Try OpenCV CascadeClassifier if available in build
    cascade_cls = getattr(cv2, "CascadeClassifier", None)
    data_mod = getattr(cv2, "data", None)
    if cascade_cls is not None and data_mod is not None:
        fc = cascade_cls(data_mod.haarcascades + "haarcascade_frontalface_default.xml")
        faces = fc.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(45, 45))
        if len(faces) > 0:
            fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])
            px1 = max(0, int(fx - fw * 0.35))
            py1 = max(0, int(fy - fh * 0.35))
            px2 = min(w, int(fx + fw * 1.35))
            py2 = min(h, int(fy + fh * 1.65))
            return [px1, py1, px2, py2], True

    # Method 2: Find rectangular framed portrait contour not overlapping text/QR
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 40, 130)
    edges = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    best_box: list[int] | None = None
    best_score = 0.0
    total_area = float(h * w)

    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        area = bw * bh
        if area < 0.04 * total_area or area > 0.28 * total_area:
            continue
        aspect = bw / max(bh, 1)
        if not (0.58 <= aspect <= 1.15):
            continue
        # Exclude extreme header/footer strips
        if y < 20 or y + bh > h - 15:
            continue
        cand = [x, y, x + bw, y + bh]
        if qr_box and _boxes_overlap(cand, qr_box, pad=8):
            continue
        # Ensure it's not mostly OCR text lines
        text_hits = sum(1 for tb in text_boxes if _boxes_overlap(cand, tb, pad=-6))
        if text_hits > 1:
            continue
        roi = bgr[y : y + bh, x : x + bw]
        # Portraits have rich internal color/intensity structure (vs flat boxes)
        std_val = float(roi.std())
        if std_val > 18.0:
            score = area * min(std_val / 40.0, 1.5)
            if score > best_score:
                best_score = score
                best_box = cand

    if best_box is not None:
        return best_box, True

    # Method 3: Skin-tone cluster in YCrCb outside text/QR boxes
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    skin = cv2.inRange(ycrcb, np.array([40, 132, 77]), np.array([245, 178, 132]))
    for tb in text_boxes:
        tx1, ty1, tx2, ty2 = tb
        skin[max(0, ty1 - 4) : min(h, ty2 + 4), max(0, tx1 - 4) : min(w, tx2 + 4)] = 0
    if qr_box:
        qx1, qy1, qx2, qy2 = qr_box
        skin[max(0, qy1 - 6) : min(h, qy2 + 6), max(0, qx1 - 6) : min(w, qx2 + 6)] = 0

    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    scontours, _ = cv2.findContours(skin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if scontours:
        biggest = max(scontours, key=cv2.contourArea)
        if cv2.contourArea(biggest) > 1200:
            sx, sy, sw, sh = cv2.boundingRect(biggest)
            px1 = max(8, sx - int(sw * 0.45))
            py1 = max(40, sy - int(sh * 0.35))
            px2 = min(w - 8, sx + int(sw * 1.45))
            py2 = min(h - 15, sy + int(sh * 1.75))
            if (px2 - px1) >= 80 and (py2 - py1) >= 95:
                return [px1, py1, px2, py2], True

    return None, False


def _photo_splice_score(bgr: np.ndarray, photo_box: list[int], inset: int = 0) -> float:
    """Measure anomalous sharp interior paste edges and noise discontinuity inside portrait box."""
    x1, y1, x2, y2 = photo_box
    x1, y1 = max(1, x1 + inset), max(1, y1 + inset)
    x2, y2 = min(bgr.shape[1] - 1, x2 - inset), min(bgr.shape[0] - 1, y2 - inset)
    inner_box = bgr[y1:y2, x1:x2]
    if inner_box.shape[0] < 40 or inner_box.shape[1] < 40:
        return 0.0

    gray = cv2.cvtColor(inner_box, cv2.COLOR_BGR2GRAY)
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))

    ring_edges = []
    for offset in range(2, min(10, gray.shape[0] // 4, gray.shape[1] // 4)):
        top_e = float(gy[offset, 8:-8].mean())
        bot_e = float(gy[-offset - 1, 8:-8].mean())
        left_e = float(gx[8:-8, offset].mean())
        right_e = float(gx[8:-8, -offset - 1].mean())
        ring_edges.append(max(top_e, bot_e, left_e, right_e))

    max_ring_edge = max(ring_edges) if ring_edges else 0.0

    patch_h = min(36, gray.shape[0] // 3)
    patch_w = min(36, gray.shape[1] // 3)
    p_noise = float(cv2.Laplacian(gray[4 : 4 + patch_h, 4 : 4 + patch_w], cv2.CV_32F).var())
    card_patch = cv2.cvtColor(bgr[bgr.shape[0] - 95 : bgr.shape[0] - 45, bgr.shape[1] // 2 : bgr.shape[1] // 2 + 90], cv2.COLOR_BGR2GRAY)
    c_noise = float(cv2.Laplacian(card_patch, cv2.CV_32F).var()) if card_patch.size else p_noise
    noise_ratio = abs(p_noise - c_noise) / (c_noise + 20.0)

    score = (max_ring_edge / 65.0) * 0.65 + min(noise_ratio / 6.0, 1.5) * 0.35
    return round(float(score), 3)


def run_forensics(
    aligned_bgr: np.ndarray,
    image_bytes: bytes | None = None,
    text_boxes: list[list[int]] | None = None,
    qr_box: list[int] | None = None,
    known_photo_box: list[int] | None = None,
    known_field_boxes: list[list[int]] | None = None,
    universal_mode: bool = False,
) -> ForensicsOutput:
    ela_gray, ela_heat = _compute_ela(aligned_bgr, quality=90)
    ela_mean = float(ela_gray.mean())
    metadata_software = _inspect_metadata_software(image_bytes)

    h, w = ela_gray.shape
    text_boxes = text_boxes or []

    # Tile-wise ELA (40x40 blocks) excluding QR regions to establish baseline & catch hotspots anywhere
    tile_means: list[float] = []
    hotspot_ratio = 1.0
    worst_tile_box: list[int] | None = None
    worst_tile_val = 0.0

    tile_records: list[tuple[float, list[int]]] = []
    for y in range(40, h - 44, 40):
        for x in range(16, w - 44, 40):
            tbox = [x, y, x + 40, y + 40]
            if qr_box and _boxes_overlap(tbox, qr_box, pad=10):
                continue
            if known_photo_box is not None and 640 <= x <= 830 and 135 <= y <= 320:
                continue
            val = float(ela_gray[y : y + 40, x : x + 40].mean())
            tile_means.append(val)
            # Exclude high-contrast header/logo and legitimate OCR text lines from universal hotspot trigger
            if y >= 100 and not any(_boxes_overlap(tbox, tb, pad=4) for tb in text_boxes):
                tile_records.append((val, tbox))

    baseline_ela = float(np.median(tile_means)) if tile_means else ela_mean
    # Floor denominator to avoid false high ratios on solid/flat digital card backgrounds
    denom = max(baseline_ela, 0.70 if universal_mode else 0.40)

    for val, tbox in tile_records:
        if val > worst_tile_val:
            worst_tile_val = val
            worst_tile_box = tbox
    if tile_records:
        hotspot_ratio = round(worst_tile_val / denom, 3)

    # Locate portrait dynamically (or use known template photo box)
    photo_box, face_detected = _locate_portrait_box(
        aligned_bgr, text_boxes=text_boxes, qr_box=qr_box, known_photo_box=known_photo_box
    )

    photo_ela_ratio = 1.0
    photo_border_anomaly = 0.0
    if photo_box is not None:
        px1, py1, px2, py2 = photo_box
        photo_ela = float(ela_gray[max(0, py1 + 2) : min(h, py2 - 2), max(0, px1 + 2) : min(w, px2 - 2)].mean())
        photo_ela_ratio = round(photo_ela / denom, 3)
        photo_border_anomaly = _photo_splice_score(bgr=aligned_bgr, photo_box=photo_box, inset=0 if known_photo_box is not None else 6)

    # Dynamic text-field ELA comparison using OCR boxes (or known template field boxes)
    field_boxes = known_field_boxes if known_field_boxes else [tb for tb in text_boxes if (tb[2] - tb[0]) > 35 and (tb[3] - tb[1]) >= 10 and tb[1] > 95]
    text_ela_ratio = 1.0
    worst_text_box: list[int] | None = None
    if len(field_boxes) >= 3:
        field_ratios: list[float] = []
        worst_r = 0.0
        for (x1, y1, x2, y2) in field_boxes:
            cx1, cy1 = max(0, x1), max(0, y1)
            cx2, cy2 = min(w, x2), min(h, y2)
            if cx2 <= cx1 or cy2 <= cy1:
                continue
            r = float(ela_gray[cy1:cy2, cx1:cx2].mean()) / denom
            field_ratios.append(r)
            if r > worst_r:
                worst_r = r
                worst_text_box = [cx1, cy1, cx2, cy2]
        if field_ratios:
            med_f = float(np.median(field_ratios))
            text_ela_ratio = round(worst_r / max(med_f, 0.55), 3)

    findings: list[Finding] = []

    # 1. Image editing software signature in EXIF/PNG metadata
    if metadata_software:
        findings.append(
            Finding(
                layer="forensics",
                status="fail",
                title=f"Editing software trace in file metadata ({metadata_software})",
                detail=(
                    f"Image EXIF/metadata indicates processing with {metadata_software}, "
                    "which is abnormal for raw camera or scanner captures."
                ),
            )
        )

    # 2. Portrait checks
    if known_photo_box is not None and not face_detected:
        findings.append(
            Finding(
                layer="forensics",
                status="fail",
                title="Missing or invalid portrait face",
                detail="No valid human portrait detected inside the official photo bounding box.",
                region=known_photo_box,
            )
        )
    elif photo_box is None:
        findings.append(
            Finding(
                layer="forensics",
                status="warn",
                title="Portrait region not automatically isolated",
                detail="Could not isolate a clear rectangular photo region on this card layout; global ELA scan applied.",
            )
        )
    else:
        ela_fail_thr = 3.20 if universal_mode else 3.00
        ela_warn_thr = 2.40 if universal_mode else 2.25
        if (
            photo_ela_ratio >= ela_fail_thr
            or (photo_ela_ratio >= ela_warn_thr and photo_border_anomaly >= 0.72)
            or (photo_border_anomaly >= 0.56 and photo_ela_ratio >= 1.95)
        ):
            findings.append(
                Finding(
                    layer="forensics",
                    status="fail",
                    title="Portrait tampering / photo splice detected",
                    detail=(
                        f"Detected photo box shows {photo_ela_ratio:.2f}x ELA compression discrepancy vs. card baseline "
                        f"and boundary splice score {photo_border_anomaly:.2f}."
                    ),
                    region=photo_box,
                )
            )
        elif photo_ela_ratio >= ela_warn_thr or photo_border_anomaly >= 0.78:
            findings.append(
                Finding(
                    layer="forensics",
                    status="warn",
                    title="Elevated portrait compression/edge artifact",
                    detail=(
                        f"Portrait region differs moderately from card baseline (ELA ratio {photo_ela_ratio:.2f}x, "
                        f"edge score {photo_border_anomaly:.2f})."
                    ),
                    region=photo_box,
                )
            )
        else:
            findings.append(
                Finding(
                    layer="forensics",
                    status="pass",
                    title="Portrait compression & edges consistent",
                    detail=f"Photo box aligns naturally with card substrate (ELA ratio {photo_ela_ratio:.2f}x).",
                    region=photo_box if universal_mode else None,
                )
            )

    # 3. Localized text-box ELA variance
    text_fail_thr = 2.15 if universal_mode else 1.85
    text_warn_thr = 1.70 if universal_mode else 1.50
    if text_ela_ratio >= text_fail_thr:
        findings.append(
            Finding(
                layer="forensics",
                status="fail",
                title="Localized text-region tampering anomaly",
                detail=(
                    f"A text field exhibits {text_ela_ratio:.2f}x ELA error disparity relative to adjacent fields, "
                    "indicating digital overwrite or cut-and-paste editing."
                ),
                region=worst_text_box,
            )
        )
    elif text_ela_ratio >= text_warn_thr:
        findings.append(
            Finding(
                layer="forensics",
                status="warn",
                title="Minor text-field compression variance",
                detail=f"One text region shows {text_ela_ratio:.2f}x relative ELA variance; inspect highlighted field.",
                region=worst_text_box,
            )
        )
    else:
        findings.append(
            Finding(
                layer="forensics",
                status="pass",
                title="Printed text compression uniform",
                detail=f"Detected text fields share uniform JPEG error levels (max variance {text_ela_ratio:.2f}x).",
            )
        )

    # 4. Universal mode global hotspot check (catches edits outside portrait/OCR boxes)
    if universal_mode and hotspot_ratio >= 5.2 and worst_tile_box is not None:
        if not (photo_box and _boxes_overlap(worst_tile_box, photo_box, pad=4)):
            findings.append(
                Finding(
                    layer="forensics",
                    status="warn",
                    title="Localized compression hotspot on card surface",
                    detail=f"Region shows {hotspot_ratio:.2f}x ELA residual vs. median card baseline; inspect ELA heatmap.",
                    region=worst_tile_box,
                )
            )

    return ForensicsOutput(
        ela_heatmap_bgr=ela_heat,
        ela_mean=round(ela_mean, 3),
        photo_ela_ratio=photo_ela_ratio,
        text_ela_ratio=text_ela_ratio,
        global_hotspot_ratio=hotspot_ratio,
        photo_border_anomaly=photo_border_anomaly,
        face_detected=face_detected,
        detected_photo_box=photo_box,
        metadata_software=metadata_software,
        findings=findings,
    )
