"""资产、藏品、活动接口：资产查询、收藏、分享、藏品列表、活动列表。"""
from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.db.base import get_db
from app.db.models import User
from app.schemas.common import (
    AssetModel,
    CollectibleModel,
    EventModel,
    FavoriteRequest,
    MessageResponse,
    ShareRequest,
)
from app.security.auth import get_current_user
from app.services import asset_service, collectible_service
from app.utils.errors import NotFoundError

router = APIRouter(tags=["assets"])


@router.get("/collectibles", response_model=list[CollectibleModel], summary="藏品列表")
def list_collectibles(
    category: str | None = Query(default=None),
    limit: int = Query(default=20, le=100),
    db: Session = Depends(get_db),
) -> list[CollectibleModel]:
    items = collectible_service.list_collectibles(db, category=category, limit=limit)
    return [CollectibleModel.model_validate(c, from_attributes=True) for c in items]


@router.get("/collectibles/{collectible_id}", response_model=CollectibleModel, summary="藏品详情")
def get_collectible(collectible_id: int, db: Session = Depends(get_db)) -> CollectibleModel:
    c = collectible_service.get_by_id(db, collectible_id)
    if not c:
        raise NotFoundError("藏品不存在")
    return CollectibleModel.model_validate(c, from_attributes=True)


@router.get("/assets/me", response_model=list[AssetModel], summary="我的资产")
def my_assets(
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> list[AssetModel]:
    assets = asset_service.get_user_assets(db, user.id)
    return [AssetModel.model_validate(a) for a in assets]


@router.post("/assets/favorite", response_model=MessageResponse, summary="收藏藏品")
def favorite(
    payload: FavoriteRequest,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> MessageResponse:
    asset_service.add_favorite(db, user.id, payload.collectible_id)
    return MessageResponse(message="收藏成功")


@router.post("/assets/share", summary="分享藏品")
def share(
    payload: ShareRequest,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> dict:
    return asset_service.share_collectible(db, user.id, payload.collectible_id, channel=payload.channel)


@router.get("/events", response_model=list[EventModel], summary="活动 / 公告列表")
def list_events(db: Session = Depends(get_db)) -> list[EventModel]:
    events = asset_service.list_events(db)
    return [EventModel.model_validate(e, from_attributes=True) for e in events]
