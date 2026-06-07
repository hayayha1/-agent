"""通用响应模型。"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel


class MessageResponse(BaseModel):
    message: str


class CollectibleModel(BaseModel):
    id: int
    name: str
    category: str
    creator: str
    rarity: str
    total_supply: int
    current_price: float
    currency: str
    tags: list[str] = []
    description: str = ""
    image_url: str = ""


class FavoriteRequest(BaseModel):
    collectible_id: int


class ShareRequest(BaseModel):
    collectible_id: int
    channel: str = "link"


class AssetModel(BaseModel):
    collectible_id: int
    name: str
    quantity: int
    acquired_price: float
    current_price: float
    rarity: str
    profit: float


class EventModel(BaseModel):
    title: str
    type: str
    status: str
    description: str
    starts_at: Any | None = None
