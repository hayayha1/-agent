"""市场价格与历史交易工具。"""
from __future__ import annotations

from typing import Any

from app.agent.tools.base import Tool, ToolContext
from app.services import collectible_service, market_service


class GetMarketPriceTool(Tool):
    name = "get_market_price"
    description = "查询某个数字藏品的当前市场价格、底价与涨跌幅（融合本地与第三方实时行情）。"
    parameters = {
        "type": "object",
        "properties": {"query": {"type": "string", "description": "藏品名称或关键词"}},
        "required": ["query"],
    }

    def run(self, ctx: ToolContext, query: str = "", **_: Any) -> dict[str, Any]:
        c = collectible_service.find_by_query(ctx.db, query)
        if not c:
            names = collectible_service.list_names(ctx.db)
            return {
                "summary": "没有识别到你要查询的具体藏品。可查询的藏品有：" + "、".join(f"《{n}》" for n in names)
                + "。请告诉我具体名称。",
                "data": {"available": names},
            }
        info = market_service.get_price_info(ctx.db, ctx.settings, c)
        trend = "上涨" if info["change_pct"] >= 0 else "下跌"
        summary = (
            f"《{c.name}》当前市场价约 {info['last_price']} {info['currency']}，"
            f"底价 {info['floor_price']} {info['currency']}，"
            f"较底价{trend} {abs(info['change_pct'])}%。（数据来源：{info['source']}）"
        )
        return {"summary": summary, "data": info}


class GetTradeHistoryTool(Tool):
    name = "get_trade_history"
    description = "查询某个数字藏品的历史成交记录（最近若干笔）。"
    parameters = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "藏品名称或关键词"},
            "limit": {"type": "integer", "description": "返回笔数，默认 5", "default": 5},
        },
        "required": ["query"],
    }

    def run(self, ctx: ToolContext, query: str = "", limit: int = 5, **_: Any) -> dict[str, Any]:
        c = collectible_service.find_by_query(ctx.db, query)
        if not c:
            names = collectible_service.list_names(ctx.db)
            return {
                "summary": "没有识别到具体藏品。可查询交易记录的藏品有：" + "、".join(f"《{n}》" for n in names)
                + "。请指定名称。",
                "data": {"available": names},
            }
        trades = market_service.get_trade_history(ctx.db, c.id, limit=limit)
        if not trades:
            return {"summary": f"《{c.name}》暂无历史成交记录。", "data": []}
        data = [
            {
                "price": t.price,
                "currency": t.currency,
                "seller": t.seller,
                "buyer": t.buyer,
                "traded_at": t.traded_at.strftime("%Y-%m-%d %H:%M"),
                "tx_hash": t.tx_hash,
            }
            for t in trades
        ]
        lines = [f"- {d['traded_at']}：成交价 {d['price']} {d['currency']}（{d['seller']} → {d['buyer']}）" for d in data]
        summary = f"《{c.name}》最近 {len(trades)} 笔成交记录：\n" + "\n".join(lines)
        return {"summary": summary, "data": data}
