"""Layer 4: Layout-agnostic & template-aware QR decoding, RapidOCR parsing, and cross-verification."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from difflib import SequenceMatcher
from functools import lru_cache
import json
from pathlib import Path
import re
from typing import Any

import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR

from backend.models import ExtractedFields, Finding, QRComparison, RegistryMatch

ROOT = Path(__file__).resolve().parent.parent.parent
REGISTRY_PATH = ROOT / "data" / "registry.json"

ISO_DATE_RE = re.compile(r"\b(19\d{2}|20\d{2})[-/](\d{2})[-/](\d{2})\b")
DMY_DATE_RE = re.compile(r"\b(\d{2})[-/](\d{2})[-/](19\d{2}|20\d{2})\b")
OFFICIAL_ID_RE = re.compile(r"\bCIT-\d{4}-\d{4}\b")
GENERIC_ID_RE = re.compile(r"\b[A-Z]{2,6}-\d{2,6}(?:-[A-Z0-9]{1,6})?\b")
ALNUM_ID_RE = re.compile(r"\b(?:[A-Z]{1,5}[-/]?\d{4,10}|\d{6,12})\b")


@dataclass
class RawOcrQrScan:
    items: list[dict[str, Any]]
    avg_conf: float
    text_boxes: list[list[int]]
    raw_lines: list[str]
    qr_raw: str | None
    qr_box: list[int] | None


@dataclass
class OcrBarcodeOutput:
    extracted: ExtractedFields
    qr_comparison: QRComparison
    registry_match: RegistryMatch
    findings: list[Finding]


@lru_cache(maxsize=1)
def _get_ocr() -> RapidOCR:
    return RapidOCR()


def _load_registry() -> dict[str, dict[str, Any]]:
    if not REGISTRY_PATH.exists():
        return {}
    return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))


def _decode_qr_anywhere(aligned_bgr: np.ndarray) -> tuple[str | None, list[int] | None]:
    detector = cv2.QRCodeDetector()
    h, w = aligned_bgr.shape[:2]

    # Try full card, upscaled full card, Otsu thresholded, plus standard right-side crop
    qr_crop = aligned_bgr[136:316, 648:830]
    candidates: list[tuple[np.ndarray, tuple[int, int, float]]] = [
        (aligned_bgr, (0, 0, 1.0)),
        (cv2.resize(aligned_bgr, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC), (0, 0, 1.5)),
        (qr_crop, (648, 136, 1.0)),
        (cv2.resize(qr_crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC), (648, 136, 2.0)),
        (
            cv2.cvtColor(
                cv2.threshold(
                    cv2.cvtColor(cv2.resize(qr_crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2GRAY),
                    0,
                    255,
                    cv2.THRESH_BINARY + cv2.THRESH_OTSU,
                )[1],
                cv2.COLOR_GRAY2BGR,
            ),
            (648, 136, 2.0),
        ),
    ]

    for img, (ox, oy, scale) in candidates:
        data, pts, _ = detector.detectAndDecode(img)
        if data and data.strip():
            box = None
            if pts is not None and len(pts) > 0:
                p = pts.reshape(-1, 2)
                x1 = max(0, int(p[:, 0].min() / scale + ox))
                y1 = max(0, int(p[:, 1].min() / scale + oy))
                x2 = min(w, int(p[:, 0].max() / scale + ox))
                y2 = min(h, int(p[:, 1].max() / scale + oy))
                box = [x1, y1, x2, y2]
            return data.strip(), box
    return None, None


def scan_ocr_and_qr_raw(aligned_bgr: np.ndarray) -> RawOcrQrScan:
    ocr = _get_ocr()
    result, _ = ocr(aligned_bgr)
    items: list[dict[str, Any]] = []
    confs: list[float] = []

    if result:
        for entry in result:
            box, text, conf = entry
            xs = [int(pt[0]) for pt in box]
            ys = [int(pt[1]) for pt in box]
            items.append(
                {
                    "text": str(text).strip(),
                    "conf": float(conf),
                    "x1": min(xs),
                    "y1": min(ys),
                    "x2": max(xs),
                    "y2": max(ys),
                    "cx": sum(xs) / 4.0,
                    "cy": sum(ys) / 4.0,
                }
            )
            confs.append(float(conf))

    items.sort(key=lambda d: (round(d["cy"] / 14.0), d["x1"]))
    avg_conf = round(float(sum(confs) / max(len(confs), 1)), 3) if confs else 0.0
    text_boxes = [[it["x1"], it["y1"], it["x2"], it["y2"]] for it in items]
    raw_lines = [it["text"] for it in items]
    qr_raw, qr_box = _decode_qr_anywhere(aligned_bgr)

    return RawOcrQrScan(
        items=items,
        avg_conf=avg_conf,
        text_boxes=text_boxes,
        raw_lines=raw_lines,
        qr_raw=qr_raw,
        qr_box=qr_box,
    )


def _norm(s: str | None) -> str:
    if not s:
        return ""
    return re.sub(r"[^A-Z0-9]", "", s.upper())


def _similar(a: str | None, b: str | None) -> float:
    na, nb = _norm(a), _norm(b)
    if not na or not nb:
        return 0.0
    return SequenceMatcher(None, na, nb).ratio()


def _parse_any_date(s: str | None) -> date | None:
    if not s:
        return None
    m_iso = ISO_DATE_RE.search(s)
    if m_iso:
        try:
            return date(int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3)))
        except ValueError:
            return None
    m_dmy = DMY_DATE_RE.search(s)
    if m_dmy:
        d, m, y = int(m_dmy.group(1)), int(m_dmy.group(2)), int(m_dmy.group(3))
        try:
            if m > 12:  # MM/DD/YYYY fallback
                return date(y, d, m)
            return date(y, m, d)
        except ValueError:
            return None
    return None


def _extract_all_dates(text: str) -> list[date]:
    found: list[date] = []
    for m in ISO_DATE_RE.finditer(text):
        try:
            found.append(date(int(m.group(1)), int(m.group(2)), int(m.group(3))))
        except ValueError:
            pass
    for m in DMY_DATE_RE.finditer(text):
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        try:
            found.append(date(y, mo, d) if mo <= 12 else date(y, d, mo))
        except ValueError:
            pass
    return found


def _pick_value_near(items: list[dict[str, Any]], label_y_range: tuple[int, int], x_min: int = 250, x_max: int = 650) -> str | None:
    candidates = [
        it
        for it in items
        if label_y_range[0] <= it["cy"] <= label_y_range[1]
        and x_min <= it["cx"] <= x_max
        and it["text"].upper() not in {"FULL NAME", "ID NUMBER", "DEPARTMENT", "ISSUED", "EXPIRES"}
    ]
    if not candidates:
        return None
    candidates.sort(key=lambda d: d["x1"])
    return " ".join(c["text"] for c in candidates).strip()


def _extract_generic_fields(items: list[dict[str, Any]], raw_lines: list[str]) -> ExtractedFields:
    full_upper = " | ".join(raw_lines).upper()
    name: str | None = None
    card_id: str | None = None
    department: str | None = None
    issue_date: str | None = None
    expiry_date: str | None = None

    for idx, line in enumerate(raw_lines):
        up = line.upper()
        next_line = raw_lines[idx + 1] if idx + 1 < len(raw_lines) else None

        if any(k in up for k in ("NAME", "HOLDER", "STUDENT")) and not name:
            after = re.split(r"(?:FULL\s*NAME|NAME)\s*[:\-]?", line, flags=re.I)[-1].strip()
            name = after if len(after) >= 3 and after.upper() != up else next_line

        if any(k in up for k in ("ID NO", "ID NUMBER", "ROLL", "REG", "CARD NO", "EMP")) and not card_id:
            m = ALNUM_ID_RE.search(up)
            if m:
                card_id = m.group(0)
            elif next_line:
                m2 = ALNUM_ID_RE.search(next_line.upper())
                card_id = m2.group(0) if m2 else next_line

        if any(k in up for k in ("DEPT", "DEPARTMENT", "BRANCH", "COURSE", "PROGRAM")) and not department:
            after = re.split(r"(?:DEPARTMENT|DEPT|BRANCH|COURSE)\s*[:\-]?", line, flags=re.I)[-1].strip()
            department = after if len(after) >= 3 else next_line

        if any(k in up for k in ("EXP", "VALID THRU", "VALID UPTO", "VALID UNTIL")) and not expiry_date:
            d = _parse_any_date(line) or _parse_any_date(next_line)
            if d:
                expiry_date = d.isoformat()

        if any(k in up for k in ("ISSUED", "ISSUE", "FROM")) and not issue_date:
            d = _parse_any_date(line) or _parse_any_date(next_line)
            if d:
                issue_date = d.isoformat()

    if not card_id:
        m_gen = GENERIC_ID_RE.search(full_upper) or ALNUM_ID_RE.search(full_upper)
        if m_gen:
            card_id = m_gen.group(0)

    if not issue_date or not expiry_date:
        dates = sorted(_extract_all_dates(full_upper))
        if len(dates) >= 2:
            issue_date = issue_date or dates[0].isoformat()
            expiry_date = expiry_date or dates[-1].isoformat()
        elif len(dates) == 1 and not expiry_date:
            if dates[0] >= date(2020, 1, 1):
                expiry_date = dates[0].isoformat()

    return ExtractedFields(
        name=name,
        card_id=card_id,
        department=department,
        role=None,
        issue_date=issue_date,
        expiry_date=expiry_date,
        ocr_confidence=0.0,
        raw_lines=raw_lines,
    )


def evaluate_ocr_and_barcode(
    scan: RawOcrQrScan,
    verification_mode: str = "universal",
) -> OcrBarcodeOutput:
    findings: list[Finding] = []
    items = scan.items
    raw_lines = scan.raw_lines
    avg_conf = scan.avg_conf
    full_text_upper = " | ".join(raw_lines).upper()

    if verification_mode == "crestwood":
        name = _pick_value_near(items, (154, 200))
        card_id = _pick_value_near(items, (218, 265))
        department = _pick_value_near(items, (282, 330))
        issue_date = _pick_value_near(items, (352, 402), x_min=260, x_max=450)
        expiry_date = _pick_value_near(items, (352, 402), x_min=451, x_max=650)
        role = _pick_value_near(items, (405, 448), x_min=30, x_max=250)

        if card_id:
            m_off = OFFICIAL_ID_RE.search(card_id.upper())
            m_gen = GENERIC_ID_RE.search(card_id.upper())
            if m_off:
                card_id = m_off.group(0)
            elif m_gen:
                card_id = m_gen.group(0)
        else:
            m_off = OFFICIAL_ID_RE.search(full_text_upper)
            m_gen = GENERIC_ID_RE.search(full_text_upper)
            if m_off:
                card_id = m_off.group(0)
            elif m_gen:
                card_id = m_gen.group(0)

        if issue_date:
            m = ISO_DATE_RE.search(issue_date)
            issue_date = f"{m.group(1)}-{m.group(2)}-{m.group(3)}" if m else issue_date
        if expiry_date:
            m = ISO_DATE_RE.search(expiry_date)
            expiry_date = f"{m.group(1)}-{m.group(2)}-{m.group(3)}" if m else expiry_date

        if not issue_date or not expiry_date:
            found_dates = _extract_all_dates(full_text_upper)
            if len(found_dates) >= 2:
                issue_date = issue_date or found_dates[0].isoformat()
                expiry_date = expiry_date or found_dates[1].isoformat()

        extracted = ExtractedFields(
            name=name,
            card_id=card_id,
            department=department,
            role=role,
            issue_date=issue_date,
            expiry_date=expiry_date,
            ocr_confidence=avg_conf,
            raw_lines=raw_lines,
        )
    else:
        extracted = _extract_generic_fields(items, raw_lines)
        extracted.ocr_confidence = avg_conf
        name = extracted.name
        card_id = extracted.card_id
        issue_date = extracted.issue_date
        expiry_date = extracted.expiry_date

    # OCR quality check
    if not items or avg_conf < 0.72:
        findings.append(
            Finding(
                layer="ocr_qr",
                status="warn",
                title="Low OCR readability / text confidence",
                detail=f"Average OCR confidence is {avg_conf:.2f}; blur, glare, or ornate fonts may obscure printed fields.",
            )
        )

    # Crestwood-specific header spelling & ID schema checks
    if verification_mode == "crestwood":
        header_lines = " ".join(it["text"].upper() for it in items if it["cy"] < 110)
        if header_lines and "CRESTWOOD" in header_lines and "INSTITUTE" not in header_lines:
            findings.append(
                Finding(
                    layer="ocr_qr",
                    status="fail",
                    title="Institution header text anomaly / misspelling",
                    detail=f"Extracted header text '{header_lines}' does not match official 'CRESTWOOD INSTITUTE OF TECHNOLOGY'.",
                    region=[110, 14, 735, 96],
                )
            )

        if card_id:
            if not OFFICIAL_ID_RE.fullmatch(card_id.upper()):
                findings.append(
                    Finding(
                        layer="ocr_qr",
                        status="fail",
                        title="Invalid campus ID format",
                        detail=f"Printed ID '{card_id}' violates official Crestwood pattern 'CIT-YYYY-NNNN'.",
                        region=[272, 208, 635, 262],
                    )
                )
            else:
                findings.append(
                    Finding(
                        layer="ocr_qr",
                        status="pass",
                        title="Campus ID syntax valid",
                        detail=f"ID '{card_id}' matches official CIT-YYYY-NNNN schema.",
                    )
                )
        else:
            findings.append(
                Finding(
                    layer="ocr_qr",
                    status="warn",
                    title="ID number could not be read reliably",
                    detail="OCR failed to extract a clear ID number from the card.",
                    region=[272, 208, 635, 262],
                )
            )
    else:
        if card_id:
            findings.append(
                Finding(
                    layer="ocr_qr",
                    status="pass",
                    title="ID identifier extracted",
                    detail=f"Detected identifier '{card_id}' with OCR confidence {avg_conf:.2f}.",
                )
            )
        else:
            findings.append(
                Finding(
                    layer="ocr_qr",
                    status="warn",
                    title="No structured ID number detected",
                    detail="Could not isolate an explicit ID number pattern; inspect extracted OCR lines.",
                )
            )

    # Date validity & expiry check
    d_issue = _parse_any_date(issue_date)
    d_exp = _parse_any_date(expiry_date)
    today = date.today()
    if d_issue and d_exp and d_exp <= d_issue:
        findings.append(
            Finding(
                layer="ocr_qr",
                status="fail",
                title="Impossible issue/expiry date logic",
                detail=f"Expiry date ({d_exp}) is on or before issue date ({d_issue}).",
            )
        )
    elif d_exp:
        if d_exp < today:
            findings.append(
                Finding(
                    layer="ocr_qr",
                    status="warn",
                    title="Card is expired",
                    detail=f"Card expired on {d_exp.isoformat()} (current date {today.isoformat()}). Hold for gate review.",
                )
            )
        else:
            findings.append(
                Finding(
                    layer="ocr_qr",
                    status="pass",
                    title="Validity date active",
                    detail=f"Valid until {d_exp.isoformat()}.",
                )
            )

    # QR decode & cross-check
    qr_raw = scan.qr_raw
    qr_id: str | None = None
    qr_name: str | None = None
    qr_exp: str | None = None
    mismatches: list[str] = []
    matches_printed: bool | None = None

    if qr_raw is None:
        if verification_mode == "crestwood":
            findings.append(
                Finding(
                    layer="ocr_qr",
                    status="warn",
                    title="QR security code unreadable or missing",
                    detail="Could not decode QR code — either damaged/blurry scan or missing digital signature.",
                    region=[654, 140, 824, 312],
                )
            )
        else:
            findings.append(
                Finding(
                    layer="ocr_qr",
                    status="pass",
                    title="No QR code present on card",
                    detail="Many standard ID cards use magnetic strips or barcodes instead of QR; continuing without QR.",
                )
            )
    else:
        try:
            payload = json.loads(qr_raw)
        except json.JSONDecodeError:
            payload = None

        if isinstance(payload, dict):
            qr_id = str(payload.get("id", "")).strip() or None
            qr_name = str(payload.get("name", "")).strip() or None
            qr_exp = str(payload.get("exp", "")).strip() or None

            if card_id and qr_id and _norm(card_id) != _norm(qr_id):
                mismatches.append(f"Printed ID '{card_id}' != QR ID '{qr_id}'")
            if name and qr_name and _similar(name, qr_name) < 0.80:
                mismatches.append(f"Printed Name '{name}' != QR Name '{qr_name}'")
            if expiry_date and qr_exp and _norm(expiry_date) != _norm(qr_exp):
                mismatches.append(f"Printed Expiry '{expiry_date}' != QR Expiry '{qr_exp}'")

            if mismatches:
                matches_printed = False
                findings.append(
                    Finding(
                        layer="ocr_qr",
                        status="fail",
                        title="Printed text contradicts QR security code",
                        detail="; ".join(mismatches) + " — strong indicator of physical/digital text tampering.",
                        region=[272, 208, 635, 396] if verification_mode == "crestwood" else scan.qr_box,
                    )
                )
            else:
                matches_printed = True
                findings.append(
                    Finding(
                        layer="ocr_qr",
                        status="pass",
                        title="QR payload matches printed fields",
                        detail=f"Encoded QR data ({qr_id or 'verified'}) cross-verified cleanly against OCR text.",
                    )
                )
        elif verification_mode == "crestwood":
            matches_printed = False
            mismatches.append("QR payload does not match official JSON schema")
            findings.append(
                Finding(
                    layer="ocr_qr",
                    status="fail",
                    title="Unverified / non-official QR payload",
                    detail=f"Decoded QR '{qr_raw[:64]}' does not conform to signed Crestwood campus QR format.",
                    region=[654, 140, 824, 312],
                )
            )
        else:
            # Generic QR (URL, plain text, or vCard) on an uploaded external ID
            m_qr_id = ALNUM_ID_RE.search(qr_raw.upper())
            if m_qr_id:
                qr_id = m_qr_id.group(0)
            if card_id and qr_id and _norm(card_id) == _norm(qr_id):
                matches_printed = True
                findings.append(
                    Finding(
                        layer="ocr_qr",
                        status="pass",
                        title="QR code matches printed ID",
                        detail=f"Decoded QR contains matching ID '{qr_id}'.",
                    )
                )
            elif card_id and qr_id and _norm(card_id) not in _norm(qr_raw) and not qr_raw.lower().startswith("http"):
                matches_printed = False
                mismatches.append(f"Printed ID '{card_id}' not found in QR text '{qr_id}'")
                findings.append(
                    Finding(
                        layer="ocr_qr",
                        status="fail",
                        title="Printed ID contradicts QR text",
                        detail=f"Printed ID '{card_id}' conflicts with QR code data '{qr_raw[:48]}'.",
                        region=scan.qr_box,
                    )
                )
            else:
                findings.append(
                    Finding(
                        layer="ocr_qr",
                        status="pass",
                        title="QR code decoded",
                        detail=f"Decoded QR payload: {qr_raw[:70]}",
                    )
                )

    qr_comparison = QRComparison(
        qr_found=qr_raw is not None,
        qr_raw=qr_raw,
        qr_id=qr_id,
        qr_name=qr_name,
        qr_exp=qr_exp,
        matches_printed=matches_printed,
        mismatches=mismatches,
    )

    # Campus Registry Cross-Check (only enforced in Crestwood mode)
    if verification_mode != "crestwood":
        registry_match = RegistryMatch(
            checked=False,
            details="Registry cross-check applies to Crestwood Campus IDs; skipped for external/custom layout.",
        )
    else:
        registry = _load_registry()
        lookup_id = card_id.upper() if card_id else (qr_id.upper() if qr_id else None)
        if not registry:
            registry_match = RegistryMatch(checked=False, details="Registry database unavailable.")
        elif not lookup_id:
            registry_match = RegistryMatch(
                checked=True,
                found=False,
                matches_fields=False,
                details="No readable ID available to query campus registry.",
            )
        else:
            rec = registry.get(lookup_id)
            if rec is None:
                registry_match = RegistryMatch(
                    checked=True,
                    found=False,
                    matches_fields=False,
                    details=f"ID '{lookup_id}' does not exist in Crestwood campus registry.",
                )
                findings.append(
                    Finding(
                        layer="registry",
                        status="fail",
                        title="ID not found in campus registry",
                        detail=f"'{lookup_id}' has no active or historical record in the institutional database.",
                        region=[272, 208, 635, 262],
                    )
                )
            else:
                rec_diffs = []
                if name and _similar(name, rec.get("name")) < 0.80:
                    rec_diffs.append(f"Name '{name}' != Registry '{rec.get('name')}'")
                if expiry_date and _norm(expiry_date) != _norm(rec.get("expiry_date")):
                    rec_diffs.append(f"Expiry '{expiry_date}' != Registry '{rec.get('expiry_date')}'")

                reg_status = str(rec.get("status", "UNKNOWN"))
                if rec_diffs:
                    registry_match = RegistryMatch(
                        checked=True,
                        found=True,
                        registry_status=reg_status,
                        matches_fields=False,
                        details="; ".join(rec_diffs),
                    )
                    findings.append(
                        Finding(
                            layer="registry",
                            status="fail",
                            title="Card fields conflict with campus registry",
                            detail="; ".join(rec_diffs),
                            region=[272, 144, 635, 396],
                        )
                    )
                elif reg_status != "ACTIVE":
                    registry_match = RegistryMatch(
                        checked=True,
                        found=True,
                        registry_status=reg_status,
                        matches_fields=True,
                        details=f"Record matched for {rec.get('name')}, but registry status is '{reg_status}'.",
                    )
                    findings.append(
                        Finding(
                            layer="registry",
                            status="warn",
                            title=f"Registry status is {reg_status}",
                            detail=f"Record matches {rec.get('name')} ({lookup_id}), but card status is marked {reg_status}.",
                        )
                    )
                else:
                    registry_match = RegistryMatch(
                        checked=True,
                        found=True,
                        registry_status=reg_status,
                        matches_fields=True,
                        details=f"Verified active member: {rec.get('name')} ({rec.get('department')}).",
                    )
                    findings.append(
                        Finding(
                            layer="registry",
                            status="pass",
                            title="Verified against campus registry",
                            detail=f"Active record confirmed for {rec.get('name')} ({lookup_id}).",
                        )
                    )

    return OcrBarcodeOutput(
        extracted=extracted,
        qr_comparison=qr_comparison,
        registry_match=registry_match,
        findings=findings,
    )
