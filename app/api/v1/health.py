"""健康检查与服务信息。"""
from __future__ import annotations

from fastapi import APIRouter, Depends

from app.config import Settings, get_settings

router = APIRouter(tags=["health"])


@router.get("/health", summary="健康检查")
def health(settings: Settings = Depends(get_settings)) -> dict:
    return {
        "status": "ok",
        "app": settings.app_name,
        "environment": settings.environment,
        "llm": "openai" if settings.use_openai_llm else "mock",
        "embedding": "openai" if settings.use_openai_embedding else "local",
    }
