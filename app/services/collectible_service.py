"""藏品相关业务逻辑。"""
from __future__ import annotations

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.db.models import Collectible


def get_by_id(db: Session, collectible_id: int) -> Collectible | None:
    return db.get(Collectible, collectible_id)


def find_by_query(db: Session, query: str) -> Collectible | None:
    """根据自然语言 query 模糊匹配单个藏品。

    优先尝试把 query 中的数字当作 ID；否则按名称包含匹配（取相关度最高的）。
    """
    query = (query or "").strip()
    if not query:
        return None

    # 名称包含匹配：选取名称在 query 中出现，或 query 片段在名称中出现的藏品
    candidates = list(db.scalars(select(Collectible)).all())
    best: Collectible | None = None
    best_score = 0
    for c in candidates:
        score = 0
        if c.name in query:
            score = len(c.name) * 3
        else:
            # 统计名称字符在 query 中的命中数
            hit = sum(1 for ch in set(c.name) if ch in query)
            score = hit
        if score > best_score:
            best_score, best = score, c
    return best if best_score >= 2 else None


def list_collectibles(db: Session, category: str | None = None, limit: int = 20) -> list[Collectible]:
    stmt = select(Collectible)
    if category:
        stmt = stmt.where(Collectible.category == category)
    return list(db.scalars(stmt.limit(limit)).all())


def list_names(db: Session, limit: int = 20) -> list[str]:
    """返回藏品名称清单，用于"未匹配到具体藏品"时引导用户。"""
    return [c.name for c in list_collectibles(db, limit=limit)]


def recommend(db: Session, query: str | None = None, limit: int = 3) -> list[Collectible]:
    """简单推荐：根据 query 中的关键词匹配标签/分类/名称，否则按价格热度返回。"""
    all_items = list(db.scalars(select(Collectible)).all())
    if not all_items:
        return []
    if query:
        scored: list[tuple[int, Collectible]] = []
        for c in all_items:
            text = f"{c.name} {c.category} {c.rarity} {' '.join(c.tags or [])} {c.description}"
            score = sum(1 for ch in set(query) if ch in text)
            scored.append((score, c))
        scored.sort(key=lambda x: x[0], reverse=True)
        ranked = [c for s, c in scored if s > 0]
        if ranked:
            return ranked[:limit]
    # 兜底：按稀有度+价格的简单热度排序
    rarity_weight = {"传说": 4, "史诗": 3, "稀有": 2, "普通": 1}
    all_items.sort(key=lambda c: (rarity_weight.get(c.rarity, 0), c.current_price), reverse=True)
    return all_items[:limit]


def search_by_keyword(db: Session, keyword: str, limit: int = 10) -> list[Collectible]:
    stmt = select(Collectible).where(
        or_(Collectible.name.ilike(f"%{keyword}%"), Collectible.description.ilike(f"%{keyword}%"))
    )
    return list(db.scalars(stmt.limit(limit)).all())
