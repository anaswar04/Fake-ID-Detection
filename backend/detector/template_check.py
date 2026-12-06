"""Layer 3: Multi-template matching, custom template enrollment, and universal fallback."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
import json
from pathlib import Path
import re
from typing import Any

import cv2
import numpy as np

from backend.models import Finding

ROOT = Path(__file__).resolve().parent.parent.parent
REF_TEMPLATE_PATH = ROOT / "data" / "reference_template.png"
CUSTOM_DIR = ROOT / "data" / "custom_templates"
CUSTOM_INDEX_PATH = CUSTOM_DIR / "index.json"


@dataclass
class TemplateOutput:
    verification_mode: str  # "crestwood", "custom:<id>", or "universal"
    matched_template_name: str | None
    template_similarity: float
    header_color_distance: float
    crest_match_score: float
    findings: list[Finding]


@lru_cache(maxsize=1)
def _load_crestwood_template() -> np.ndarray | None:
    if not REF_TEMPLATE_PATH.exists():
        return None
    return cv2.imread(str(REF_TEMPLATE_PATH), cv2.IMREAD_COLOR)


def list_enrolled_templates() -> list[dict[str, Any]]:
    templates: list[dict[str, Any]] = [
        {
            "id": "crestwood",
            "name": "Crestwood Institute (Built-in)",
            "builtin": True,
            "preview_url": "/api/templates/crestwood/preview",
        }
    ]
    if CUSTOM_INDEX_PATH.exists():
        try:
            custom = json.loads(CUSTOM_INDEX_PATH.read_text(encoding="utf-8"))
            for item in custom:
                item_copy = dict(item)
                item_copy["builtin"] = False
                item_copy["preview_url"] = f"/api/templates/{item['id']}/preview"
                templates.append(item_copy)
        except Exception:
            pass
    return templates


def enroll_custom_template(name: str, aligned_bgr: np.ndarray, header_hint: str = "") -> dict[str, Any]:
    CUSTOM_DIR.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "custom-id"
    tid = f"{slug}-{int(datetime.now(timezone.utc).timestamp()) % 100000}"
    img_path = CUSTOM_DIR / f"{tid}.png"
    cv2.imwrite(str(img_path), aligned_bgr)

    existing: list[dict[str, Any]] = []
    if CUSTOM_INDEX_PATH.exists():
        try:
            existing = json.loads(CUSTOM_INDEX_PATH.read_text(encoding="utf-8"))
        except Exception:
            existing = []

    record = {
        "id": tid,
        "name": name.strip(),
        "header_hint": header_hint.strip(),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    existing.append(record)
    CUSTOM_INDEX_PATH.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    return record


def get_template_image_path(template_id: str) -> Path | None:
    if template_id == "crestwood":
        return REF_TEMPLATE_PATH if REF_TEMPLATE_PATH.exists() else None
    safe = re.sub(r"[^a-zA-Z0-9_-]", "", template_id)
    p = CUSTOM_DIR / f"{safe}.png"
    return p if p.exists() else None


def _check_crestwood(aligned_bgr: np.ndarray, ref: np.ndarray | None) -> tuple[float, float, float, list[Finding]]:
    findings: list[Finding] = []
    header_patches = [
        aligned_bgr[14:98, 130:320],
        aligned_bgr[14:98, 340:540],
        aligned_bgr[14:98, 560:720],
    ]
    if ref is not None:
        ref_roi = ref[14:98, 130:720]
        ref_bgr = np.median(ref_roi.reshape(-1, 3), axis=0)
    else:
        ref_bgr = np.array([84.0, 42.0, 15.0], dtype=np.float32)

    color_dist = min(float(np.linalg.norm(np.median(p.reshape(-1, 3), axis=0) - ref_bgr)) for p in header_patches)
    header_bgr = np.median(aligned_bgr[14:98, 130:720].reshape(-1, 3), axis=0)
    cos_sim = float(np.dot(header_bgr, ref_bgr) / (np.linalg.norm(header_bgr) * np.linalg.norm(ref_bgr) + 1e-6))

    crest_match = 0.75
    if ref is not None:
        ref_crest = cv2.cvtColor(ref[16:92, 26:102], cv2.COLOR_BGR2GRAY)
        search_crest = cv2.cvtColor(aligned_bgr[8:102, 18:112], cv2.COLOR_BGR2GRAY)
        res = cv2.matchTemplate(search_crest, ref_crest, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, _ = cv2.minMaxLoc(res)
        crest_match = float(max(0.0, max_val))

    footer_roi = aligned_bgr[508:536, 40:816]
    footer_dark_bgr = np.median(footer_roi.reshape(-1, 3), axis=0)
    footer_dist = float(np.linalg.norm(footer_dark_bgr - ref_bgr))

    color_sim = max(0.0, 1.0 - (color_dist / 160.0))
    footer_sim = max(0.0, 1.0 - (footer_dist / 160.0))
    template_similarity = round(0.45 * crest_match + 0.35 * color_sim + 0.20 * footer_sim, 3)

    if (color_dist > 75.0 or footer_dist > 85.0) and cos_sim < 0.88:
        findings.append(
            Finding(
                layer="template",
                status="fail",
                title="Official campus header/brand colors mismatch",
                detail=(
                    f"Header color distance ({color_dist:.1f}, hue cos {cos_sim:.2f}) deviates sharply from official "
                    "Crestwood Navy template — possible forged or unapproved card template."
                ),
                region=[0, 0, 856, 116],
            )
        )
    elif color_dist > 45.0:
        findings.append(
            Finding(
                layer="template",
                status="warn",
                title="Slight header color / lighting shift",
                detail=f"Header palette distance is {color_dist:.1f}; likely glare, white-balance shift, or reprint variation.",
                region=[0, 0, 856, 116],
            )
        )
    else:
        findings.append(
            Finding(
                layer="template",
                status="pass",
                title="Official template colors verified",
                detail=f"Header & footer match Crestwood Navy/Gold palette (distance {color_dist:.1f}).",
            )
        )

    if crest_match < 0.48:
        findings.append(
            Finding(
                layer="template",
                status="fail",
                title="University crest / security seal mismatch",
                detail=f"Crest structural correlation is low ({crest_match:.2f} < 0.48); emblem appears altered or missing.",
                region=[20, 12, 108, 98],
            )
        )
    elif crest_match < 0.68:
        findings.append(
            Finding(
                layer="template",
                status="warn",
                title="Degraded university crest detail",
                detail=f"Crest correlation is moderate ({crest_match:.2f}), likely due to blur or scan alignment.",
                region=[20, 12, 108, 98],
            )
        )
    else:
        findings.append(
            Finding(
                layer="template",
                status="pass",
                title="University crest & seal verified",
                detail=f"Official Crestwood emblem matched with {crest_match:.2f} correlation.",
            )
        )

    return template_similarity, round(color_dist, 2), round(crest_match, 3), findings


def _compare_custom_template(aligned_bgr: np.ndarray, ref_bgr: np.ndarray) -> tuple[float, float, float]:
    """Compare uploaded ID against a user-enrolled reference card (header strip + structural + color)."""
    # Header/top-20% similarity (less affected by different cardholder photo/name)
    h_card = cv2.cvtColor(aligned_bgr[:115, :], cv2.COLOR_BGR2GRAY)
    h_ref = cv2.cvtColor(ref_bgr[:115, :], cv2.COLOR_BGR2GRAY)
    # Normalized cross-correlation allowing small alignment jitter
    res = cv2.matchTemplate(h_card, h_ref[6:109, 12:844], cv2.TM_CCOEFF_NORMED)
    _, header_corr, _, _ = cv2.minMaxLoc(res)
    header_corr = float(max(0.0, header_corr))

    # Overall card HSV color histogram correlation
    hsv1 = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2HSV)
    hsv2 = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2HSV)
    hist1 = cv2.calcHist([hsv1], [0, 1], None, [24, 24], [0, 180, 0, 256])
    hist2 = cv2.calcHist([hsv2], [0, 1], None, [24, 24], [0, 180, 0, 256])
    cv2.normalize(hist1, hist1)
    cv2.normalize(hist2, hist2)
    hist_sim = float(max(0.0, cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)))

    # Header median RGB distance
    med1 = np.median(aligned_bgr[:100, 40:816].reshape(-1, 3), axis=0)
    med2 = np.median(ref_bgr[:100, 40:816].reshape(-1, 3), axis=0)
    color_dist = float(np.linalg.norm(med1 - med2))

    sim = round(0.60 * header_corr + 0.40 * hist_sim, 3)
    return sim, round(color_dist, 2), round(header_corr, 3)


def run_template_check(
    aligned_bgr: np.ndarray,
    ocr_lines: list[str] | None = None,
    requested_mode: str = "auto",
) -> TemplateOutput:
    joined_ocr = " ".join(ocr_lines or []).upper()
    crestwood_ref = _load_crestwood_template()

    # Check if card looks like Crestwood (text mention or strong emblem/color match)
    crestwood_sim, crestwood_cdist, crest_corr, crestwood_findings = _check_crestwood(aligned_bgr, crestwood_ref)
    mentions_crestwood = any(k in joined_ocr for k in ("CRESTWOOD", "CIT-SEC", "CIT-20"))
    looks_like_crestwood = mentions_crestwood or (crest_corr >= 0.78 and crestwood_cdist < 55.0)

    # Check enrolled custom templates
    custom_templates = [t for t in list_enrolled_templates() if not t.get("builtin")]

    # Explicit mode overrides
    if requested_mode == "universal":
        return TemplateOutput(
            verification_mode="universal",
            matched_template_name=None,
            template_similarity=0.0,
            header_color_distance=0.0,
            crest_match_score=0.0,
            findings=[
                Finding(
                    layer="template",
                    status="pass",
                    title="Universal verification mode active",
                    detail="Evaluating uploaded ID layout without enforcing a fixed institutional template.",
                )
            ],
        )

    if requested_mode == "crestwood" or (requested_mode == "auto" and looks_like_crestwood):
        return TemplateOutput(
            verification_mode="crestwood",
            matched_template_name="Crestwood Institute (Built-in)",
            template_similarity=crestwood_sim,
            header_color_distance=crestwood_cdist,
            crest_match_score=crest_corr,
            findings=crestwood_findings,
        )

    # Check custom enrolled templates (explicit or auto-matched)
    best_custom: tuple[dict[str, Any], float, float, float] | None = None
    for tpl in custom_templates:
        p = get_template_image_path(tpl["id"])
        if not p:
            continue
        ref_img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if ref_img is None:
            continue
        sim, cdist, hcorr = _compare_custom_template(aligned_bgr, ref_img)
        if requested_mode == tpl["id"]:
            best_custom = (tpl, sim, cdist, hcorr)
            break
        if requested_mode == "auto" and (sim >= 0.62 or (tpl.get("header_hint") and tpl["header_hint"].upper() in joined_ocr)):
            if best_custom is None or sim > best_custom[1]:
                best_custom = (tpl, sim, cdist, hcorr)

    if best_custom is not None:
        tpl, sim, cdist, hcorr = best_custom
        c_findings: list[Finding] = []
        if sim < 0.52 or cdist > 75.0:
            c_findings.append(
                Finding(
                    layer="template",
                    status="fail",
                    title=f"Template mismatch vs. '{tpl['name']}'",
                    detail=f"Header/layout similarity ({sim:.2f}) and color distance ({cdist:.1f}) diverge from enrolled reference.",
                    region=[0, 0, 856, 120],
                )
            )
        elif sim < 0.68:
            c_findings.append(
                Finding(
                    layer="template",
                    status="warn",
                    title=f"Moderate layout variance vs. '{tpl['name']}'",
                    detail=f"Template similarity is {sim:.2f}; inspect header branding and lighting.",
                    region=[0, 0, 856, 120],
                )
            )
        else:
            c_findings.append(
                Finding(
                    layer="template",
                    status="pass",
                    title=f"Matched enrolled template '{tpl['name']}'",
                    detail=f"Header structure and palette align cleanly (similarity {sim:.2f}).",
                )
            )
        return TemplateOutput(
            verification_mode=f"custom:{tpl['id']}",
            matched_template_name=tpl["name"],
            template_similarity=sim,
            header_color_distance=cdist,
            crest_match_score=hcorr,
            findings=c_findings,
        )

    # Auto fallback -> Universal Mode for arbitrary uploaded IDs!
    return TemplateOutput(
        verification_mode="universal",
        matched_template_name=None,
        template_similarity=0.0,
        header_color_distance=0.0,
        crest_match_score=0.0,
        findings=[
            Finding(
                layer="template",
                status="pass",
                title="Universal ID mode (unenrolled layout)",
                detail=(
                    "Card does not match an enrolled institution template — running layout-agnostic pixel forensics, "
                    "OCR sanity, and QR cross-verification. Enroll this card if you want strict template checks."
                ),
            )
        ],
    )
