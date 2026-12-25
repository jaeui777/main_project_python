"""Admin 사진 주차면 재분석 API 요청·응답·오류 Pydantic 모델."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class WookSeatPhotoImageSize(BaseModel):
    model_config = ConfigDict(extra="forbid")

    width: int = Field(..., ge=1)
    height: int = Field(..., ge=1)


class WookSeatPhotoSeat(BaseModel):
    model_config = ConfigDict(extra="forbid")

    detected_id: str = Field(..., min_length=1)
    seat_no: str = Field(..., min_length=1)
    row: Literal["left", "right"]
    polygon: list[list[int]] = Field(..., min_length=3)
    occupancy_status: Literal["UNKNOWN"] = "UNKNOWN"
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)


class WookSeatPhotoWarning(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str = Field(..., min_length=1)
    message: str = Field(..., min_length=1)


class WookSeatPhotoAnalyzeResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    analysis_id: str = Field(..., min_length=1)
    zone_id: int = Field(..., ge=1)
    zone_name: str = Field(..., min_length=1)
    image_size: WookSeatPhotoImageSize
    total_bays: int = Field(..., ge=0)
    seats: list[WookSeatPhotoSeat] = Field(default_factory=list)
    warnings: list[WookSeatPhotoWarning] = Field(default_factory=list)


class WookSeatPhotoErrorResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str = Field(..., min_length=1)
    message: str = Field(..., min_length=1)
    details: dict[str, Any] = Field(default_factory=dict)
