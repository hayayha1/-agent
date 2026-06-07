"""用户资产、收藏、分享业务逻辑。"""
from __future__ import annotations

from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Asset, Collectible, Event, Favorite, ShareRecord
from app.utils.errors import NotFoundError


def get_user_assets(db: Session, user_id: int) -> list[dict[str, Any]]:
    stmt = select(Asset).where(Asset.user_id == user_id)
    result: list[dict[str, Any]] = []
    for asset in db.scalars(stmt).all():
        c = asset.collectible
        result.append(
            {
                "asset_id": asset.id,
                "collectible_id": c.id,
                "name": c.name,
                "quantity": asset.quantity,
                "acquired_price": asset.acquired_price,
                "current_price": c.current_price,
                "rarity": c.rarity,
                "profit": round((c.current_price - asset.acquired_price) * asset.quantity, 2),
            }
        )
    return result


def add_favorite(db: Session, user_id: int, collectible_id: int) -> Favorite:
    if not db.get(Collectible, collectible_id):
        raise NotFoundError("藏品不存在")
    existing = db.scalar(
        select(Favorite).where(Favorite.user_id == user_id, Favorite.collectible_id == collectible_id)
    )
    if existing:
        return existing
    fav = Favorite(user_id=user_id, collectible_id=collectible_id)
    db.add(fav)
    db.commit()
    db.refresh(fav)
    return fav


def list_favorites(db: Session, user_id: int) -> list[Collectible]:
    stmt = (
        select(Collectible)
        .join(Favorite, Favorite.collectible_id == Collectible.id)
        .where(Favorite.user_id == user_id)
    )
    return list(db.scalars(stmt).all())


def share_collectible(db: Session, user_id: int, collectible_id: int, channel: str = "link") -> dict[str, Any]:
    c = db.get(Collectible, collectible_id)
    if not c:
        raise NotFoundError("藏品不存在")
    record = ShareRecord(user_id=user_id, collectible_id=collectible_id, channel=channel)
    db.add(record)
    db.commit()
    share_url = f"https://app.example.com/collectible/{collectible_id}?ref=u{user_id}"
    return {"share_url": share_url, "channel": channel, "collectible_name": c.name}


def list_events(db: Session, limit: int = 10) -> list[Event]:
    stmt = select(Event).order_by(Event.starts_at.desc()).limit(limit)
    return list(db.scalars(stmt).all())
