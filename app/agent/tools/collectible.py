"""藏品信息与推荐工具。"""
from __future__ import annotations

from typing import Any

from app.agent.tools.base import Tool, ToolContext
from app.services import collectible_service

_QUERY_PARAM = {
    "type": "object",
    "properties": {
        "query": {"type": "string", "description": "藏品名称或用户问题中的关键词"},
    },
    "required": ["query"],
}


class GetCollectibleInfoTool(Tool):
    name = "get_collectible_info"
    description = "查询某个数字藏品的详细信息，包括创作者、分类、稀有度、发行量、当前价格与简介。"
    parameters = _QUERY_PARAM

    def run(self, ctx: ToolContext, query: str = "", **_: Any) -> dict[str, Any]:
        c = collectible_service.find_by_query(ctx.db, query)
        if not c:
            names = collectible_service.list_names(ctx.db)
            return {
                "summary": "没有找到你指定的具体藏品。平台目前在售的藏品有：" + "、".join(f"《{n}》" for n in names)
                + "。你可以说出其中某个名称，我来介绍详情。",
                "data": {"available": names},
            }
        data = {
            "id": c.id,
            "name": c.name,
            "category": c.category,
            "creator": c.creator,
            "rarity": c.rarity,
            "total_supply": c.total_supply,
            "current_price": c.current_price,
            "currency": c.currency,
            "tags": c.tags,
            "description": c.description,
        }
        summary = (
            f"《{c.name}》由 {c.creator} 创作，属于「{c.category}」分类，稀有度为「{c.rarity}」，"
            f"发行量 {c.total_supply} 份，当前价格 {c.current_price} {c.currency}。"
            f"简介：{c.description}"
        )
        return {"summary": summary, "data": data}


class ListCollectiblesTool(Tool):
    name = "list_collectibles"
    description = "列出平台上的数字藏品（可按分类过滤）。当用户想浏览、了解『都有哪些/有什么/全部』藏品时使用。"
    parameters = {
        "type": "object",
        "properties": {
            "category": {"type": "string", "description": "可选分类，如 数字绘画/3D模型/数字音乐"},
            "limit": {"type": "integer", "description": "返回数量，默认 10", "default": 10},
        },
    }

    def run(self, ctx: ToolContext, category: str | None = None, limit: int = 10, **_: Any) -> dict[str, Any]:
        items = collectible_service.list_collectibles(ctx.db, category=category, limit=limit)
        if not items:
            return {"summary": "平台暂无藏品。", "data": []}
        data = [
            {"id": c.id, "name": c.name, "category": c.category, "rarity": c.rarity, "price": c.current_price}
            for c in items
        ]
        lines = [
            f"{i+1}. 《{c.name}》（{c.category}/{c.rarity}）— {c.current_price} {c.currency}"
            for i, c in enumerate(items)
        ]
        summary = f"平台目前共有 {len(items)} 款数字藏品：\n" + "\n".join(lines)
        return {"summary": summary, "data": data}


class RecommendCollectiblesTool(Tool):
    name = "recommend_collectibles"
    description = "根据用户兴趣或关键词推荐数字藏品；无明确偏好时返回热门藏品。"
    parameters = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "用户的兴趣描述或关键词，可为空"},
            "limit": {"type": "integer", "description": "推荐数量，默认 3", "default": 3},
        },
    }

    def run(self, ctx: ToolContext, query: str = "", limit: int = 3, **_: Any) -> dict[str, Any]:
        items = collectible_service.recommend(ctx.db, query=query, limit=limit)
        if not items:
            return {"summary": "暂无可推荐的藏品。", "data": []}
        data = [
            {"id": c.id, "name": c.name, "rarity": c.rarity, "price": c.current_price, "category": c.category}
            for c in items
        ]
        lines = [f"{i+1}. 《{c.name}》（{c.category}/{c.rarity}）— {c.current_price} {c.currency}" for i, c in enumerate(items)]
        summary = "为你推荐以下数字藏品：\n" + "\n".join(lines)
        return {"summary": summary, "data": data}
