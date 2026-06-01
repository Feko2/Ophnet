"""Structured JSON report generation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass
class AnalysisReport:
    image_id: str
    laterality: str
    onh_detected: bool
    cdr_vertical: float | None
    cdr_horizontal: float | None
    containment_ratio: float | None
    cup_disc_area_ratio: float | None
    confidence_score: float
    quality_flag: str
    image_quality_score: float
    onh_confidence: float
    segmentation_confidence: float
    warnings: list[str] = field(default_factory=list)
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_report(
    image_id: str,
    laterality: str,
    onh_detected: bool,
    cdr_vertical: float | None,
    cdr_horizontal: float | None,
    containment_ratio: float | None,
    cup_disc_area_ratio: float | None,
    confidence_score: float,
    quality_flag: str,
    image_quality_score: float,
    onh_confidence: float,
    segmentation_confidence: float,
    warnings: list[str],
    extra: dict[str, Any] | None = None,
) -> AnalysisReport:
    return AnalysisReport(
        image_id=image_id,
        laterality=laterality,
        onh_detected=onh_detected,
        cdr_vertical=cdr_vertical,
        cdr_horizontal=cdr_horizontal,
        containment_ratio=containment_ratio,
        cup_disc_area_ratio=cup_disc_area_ratio,
        confidence_score=confidence_score,
        quality_flag=quality_flag,
        image_quality_score=image_quality_score,
        onh_confidence=onh_confidence,
        segmentation_confidence=segmentation_confidence,
        warnings=warnings,
        extra=extra or {},
    )


def save_report(report: AnalysisReport, output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(report.to_dict(), f, indent=2)
    return path
