"""Pydantic data models for ID card verification results."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


class Finding(BaseModel):
    layer: Literal["quality", "forensics", "template", "ocr_qr", "registry"]
    status: Literal["pass", "warn", "fail"]
    title: str
    detail: str
    region: list[int] | None = Field(
        default=None,
        description="Optional bounding box [x1, y1, x2, y2] on normalized 856x540 card.",
    )


class ExtractedFields(BaseModel):
    name: str | None = None
    card_id: str | None = None
    department: str | None = None
    role: str | None = None
    issue_date: str | None = None
    expiry_date: str | None = None
    ocr_confidence: float = 0.0
    raw_lines: list[str] = Field(default_factory=list)


class QRComparison(BaseModel):
    qr_found: bool = False
    qr_raw: str | None = None
    qr_id: str | None = None
    qr_name: str | None = None
    qr_exp: str | None = None
    matches_printed: bool | None = None
    mismatches: list[str] = Field(default_factory=list)


class RegistryMatch(BaseModel):
    checked: bool = False
    found: bool = False
    registry_status: str | None = None
    matches_fields: bool | None = None
    details: str = ""


class ForensicMetrics(BaseModel):
    verification_mode: str = "universal"
    matched_template: str | None = None
    perspective_warped: bool = False
    blur_score: float = 0.0
    glare_ratio: float = 0.0
    ela_mean: float = 0.0
    photo_ela_ratio: float = 1.0
    text_ela_ratio: float = 1.0
    global_hotspot_ratio: float = 1.0
    photo_border_anomaly: float = 0.0
    template_similarity: float = 0.0
    header_color_distance: float = 0.0
    metadata_software: str | None = None


class AnalysisResult(BaseModel):
    verdict: Literal["GENUINE", "SUSPICIOUS", "FAKE"]
    trust_score: int = Field(ge=0, le=100)
    scan_time_ms: int
    filename: str
    summary: str
    findings: list[Finding]
    extracted: ExtractedFields
    qr_comparison: QRComparison
    registry_match: RegistryMatch
    metrics: ForensicMetrics
    aligned_image_b64: str
    annotated_image_b64: str
    ela_heatmap_b64: str

