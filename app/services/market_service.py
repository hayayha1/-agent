"""市场行情与交易历史业务逻辑。"""
from __future__ import annotations

from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import Settings
from app.db.models import Collectible, Trade
from app.services.third_party import MarketDataClient


def get_price_info(db: Session, settings: Settings, collectible: Collectible) -> dict[str, Any]:
    """组合本地底价与第三方实时行情。"""
    client = MarketDataClient(settings)
    realtime = client.get_realtime_price(collectible.name, collectible.current_price)
    return {
        "collectible_id": collectible.id,
        "name": collectible.name,
        "floor_price": collectible.current_price,
        "last_price": realtime.get("last_price", collectible.current_price),
        "change_pct": realtime.get("change_pct", 0.0),
        "currency": collectible.currency,
        "source": realtime.get("source", "local"),
    }


def get_trade_history(db: Session, collectible_id: int, limit: int = 5) -> list[Trade]:
    stmt = (
        select(Trade)
        .where(Trade.collectible_id == collectible_id)
        .order_by(Trade.traded_at.desc())
        .limit(limit)
    )
    return list(db.scalars(stmt).all())
