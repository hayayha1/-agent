"""图片接口：OCR、藏品识别、图片综合理解。封装供前端调用。"""
from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, UploadFile
from sqlalchemy.orm import Session

from app.bootstrap import Runtime
from app.db.base import get_db
from app.db.models import User
from app.dependencies import get_runtime
from app.schemas.vision import AnalyzeResponse, OCRResponse, RecognizeResponse
from app.security.auth import get_current_user
from app.vision import analyzer, ocr, recognizer

router = APIRouter(prefix="/vision", tags=["vision"])


@router.post("/ocr", response_model=OCRResponse, summary="海报/截图 OCR 文字识别")
async def ocr_endpoint(
    file: UploadFile = File(..., description="图片文件"),
    runtime: Runtime = Depends(get_runtime),
    user: User = Depends(get_current_user),
) -> OCRResponse:
    image_bytes = await file.read()
    text = ocr.extract_text(image_bytes, runtime.settings)
    return OCRResponse(text=text)


@router.post("/recognize", response_model=RecognizeResponse, summary="藏品图片识别")
async def recognize_endpoint(
    file: UploadFile = File(..., description="藏品图片"),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> RecognizeResponse:
    image_bytes = await file.read()
    result = recognizer.recognize(image_bytes, db)
    return RecognizeResponse(**result)


@router.post("/analyze", response_model=AnalyzeResponse, summary="图片综合理解并回答")
async def analyze_endpoint(
    file: UploadFile = File(..., description="图片文件"),
    question: str | None = Form(default=None, description="可选：针对图片的问题"),
    runtime: Runtime = Depends(get_runtime),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> AnalyzeResponse:
    image_bytes = await file.read()
    mime = file.content_type or "image/png"
    result = analyzer.analyze_image(
        image_bytes=image_bytes,
        db=db,
        settings=runtime.settings,
        llm=runtime.llm,
        question=question,
        mime=mime,
    )
    return AnalyzeResponse(**result)
