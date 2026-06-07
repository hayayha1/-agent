"""聚合 v1 路由。"""
from __future__ import annotations

from fastapi import APIRouter

from app.api.v1 import assets, chat, health, rag, vision, voice

api_router = APIRouter()
api_router.include_router(health.router)
api_router.include_router(chat.router)
api_router.include_router(voice.router)
api_router.include_router(vision.router)
api_router.include_router(assets.router)
api_router.include_router(rag.router)
