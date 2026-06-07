"""用户资产查询与辅助操作（收藏、分享）工具。"""
from __future__ import annotations

from typing import Any

from app.agent.tools.base import Tool, ToolContext
from app.services import asset_service, collectible_service


class GetUserAssetsTool(Tool):
    name = "get_user_assets"
    description = "查询当前登录用户持有的数字藏品资产及其盈亏情况。"
    parameters = {"type": "object", "properties": {}}

    def run(self, ctx: ToolContext, **_: Any) -> dict[str, Any]:
        if not ctx.user_id:
            return {"summary": "你尚未登录，无法查询个人资产，请先登录。", "data": None}
        assets = asset_service.get_user_assets(ctx.db, ctx.user_id)
        if not assets:
            return {"summary": "你当前还没有持有任何数字藏品。", "data": []}
        total_value = sum(a["current_price"] * a["quantity"] for a in assets)
        lines = [
            f"- 《{a['name']}》x{a['quantity']}（{a['rarity']}），当前单价 {a['current_price']}，盈亏 {a['profit']}"
            for a in assets
        ]
        summary = f"你共持有 {len(assets)} 种藏品，总估值约 {round(total_value, 2)} 元：\n" + "\n".join(lines)
        return {"summary": summary, "data": assets}


class FavoriteCollectibleTool(Tool):
    name = "favorite_collectible"
    description = "将某个数字藏品加入当前用户的收藏（关注）列表。"
    parameters = {
        "type": "object",
        "properties": {"query": {"type": "string", "description": "要收藏的藏品名称或关键词"}},
        "required": ["query"],
    }

    def run(self, ctx: ToolContext, query: str = "", **_: Any) -> dict[str, Any]:
        if not ctx.user_id:
            return {"summary": "你尚未登录，无法收藏，请先登录。", "data": None}
        c = collectible_service.find_by_query(ctx.db, query)
        if not c:
            return {"summary": f"未找到与「{query}」匹配的藏品，无法收藏。", "data": None}
        asset_service.add_favorite(ctx.db, ctx.user_id, c.id)
        return {"summary": f"已将《{c.name}》加入你的收藏 ❤️。", "data": {"collectible_id": c.id, "name": c.name}}


class ShareCollectibleTool(Tool):
    name = "share_collectible"
    description = "生成某个数字藏品的分享链接，可指定分享渠道（link/wechat/weibo）。"
    parameters = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "要分享的藏品名称或关键词"},
            "channel": {"type": "string", "description": "分享渠道", "enum": ["link", "wechat", "weibo"], "default": "link"},
        },
        "required": ["query"],
    }

    def run(self, ctx: ToolContext, query: str = "", channel: str = "link", **_: Any) -> dict[str, Any]:
        if not ctx.user_id:
            return {"summary": "你尚未登录，无法分享，请先登录。", "data": None}
        c = collectible_service.find_by_query(ctx.db, query)
        if not c:
            return {"summary": f"未找到与「{query}」匹配的藏品，无法分享。", "data": None}
        result = asset_service.share_collectible(ctx.db, ctx.user_id, c.id, channel=channel)
        summary = f"《{c.name}》的分享链接已生成（渠道：{channel}）：{result['share_url']}"
        return {"summary": summary, "data": result}
