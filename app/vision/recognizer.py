"""藏品识别：根据上传图片识别最可能匹配的平台藏品。

离线策略：基于图片字节哈希稳定映射到库中某个藏品，并给出置信度（演示用）。
生产可替换为图像 Embedding 检索或专用识别模型。
"""
from __future__ import annotations

import hashlib
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Collectible
from app.utils.logging import get_logger

logger = get_logger(__name__)


def recognize(image_bytes: bytes, db: Session) -> dict[str, Any]:
    collectibles = list(db.scalars(select(Collectible)).all())
    if not collectibles:
        return {"matched": False, "summary": "藏品库为空，无法识别。", "collectible": None, "confidence": 0.0}

    h = int(hashlib.sha256(image_bytes).hexdigest(), 16)
    idx = h % len(collectibles)
    c = collectibles[idx]
    confidence = 0.6 + (h % 35) / 100.0  # 0.60 ~ 0.94，稳定可复现
    logger.info("藏品识别 -> %s (置信度 %.2f)", c.name, confidence)
    return {
        "matched": True,
        "confidence": round(confidence, 2),
        "collectible": {
            "id": c.id,
            "name": c.name,
            "category": c.category,
            "creator": c.creator,
            "rarity": c.rarity,
            "current_price": c.current_price,
        },
        "summary": (
            f"识别结果：这很可能是《{c.name}》（{c.category}/{c.rarity}），"
            f"创作者 {c.creator}，当前价格约 {c.current_price} 元，置信度 {round(confidence, 2)}。"
        ),
    }
