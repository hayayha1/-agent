"""视觉相关请求/响应模型。"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class OCRResponse(BaseModel):
    text: str = Field(..., description="OCR 识别出的文字")


class RecognizeResponse(BaseModel):
    matched: bool
    confidence: float
    summary: str
    collectible: dict[str, Any] | None = None


class AnalyzeResponse(BaseModel):
    answer: str
    ocr_text: str
    recognition: dict[str, Any]
