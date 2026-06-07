"""平台活动 / 公告查询工具。"""
from __future__ import annotations

from typing import Any

from app.agent.tools.base import Tool, ToolContext
from app.services import asset_service


class GetEventsTool(Tool):
    name = "get_events"
    description = "查询平台当前的活动、公告与空投信息。"
    parameters = {
        "type": "object",
        "properties": {"query": {"type": "string", "description": "可选的过滤关键词", "default": ""}},
    }

    def run(self, ctx: ToolContext, query: str = "", **_: Any) -> dict[str, Any]:
        events = asset_service.list_events(ctx.db, limit=10)
        if query:
            events = [e for e in events if query in e.title or query in e.description or query in e.type] or events
        if not events:
            return {"summary": "当前暂无进行中的活动或公告。", "data": []}
        data = [
            {
                "title": e.title,
                "type": e.type,
                "status": e.status,
                "description": e.description,
                "starts_at": e.starts_at.strftime("%Y-%m-%d") if e.starts_at else None,
            }
            for e in events
        ]
        lines = [f"- [{d['type']}/{d['status']}] {d['title']}：{d['description']}" for d in data]
        summary = "平台近期活动与公告：\n" + "\n".join(lines)
        return {"summary": summary, "data": data}
