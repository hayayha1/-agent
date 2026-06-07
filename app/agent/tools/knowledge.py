"""知识库检索工具（RAG）：FAQ、平台规则、公告。"""
from __future__ import annotations

from typing import Any

from app.agent.tools.base import Tool, ToolContext


class SearchKnowledgeTool(Tool):
    name = "search_knowledge"
    description = (
        "在平台知识库中检索 FAQ、平台规则、公告等文本，回答用户关于"
        "规则、流程、玩法、安全等问题。涉及『如何/怎么/为什么/规则/手续费/退款/实名』等问题时优先使用。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "用户的问题"},
            "top_k": {"type": "integer", "description": "返回片段数，默认 4", "default": 4},
        },
        "required": ["query"],
    }

    def run(self, ctx: ToolContext, query: str = "", top_k: int = 4, **_: Any) -> dict[str, Any]:
        results = ctx.retriever.retrieve(query, top_k=top_k)
        if not results:
            return {"summary": "知识库中暂时没有找到相关内容。", "data": []}
        data = [
            {
                "title": r.document.metadata.get("title", ""),
                "category": r.document.metadata.get("category", ""),
                "text": r.document.text,
                "score": round(r.score, 4),
            }
            for r in results
        ]
        # 取最相关的若干条作为回答依据
        top = data[: min(3, len(data))]
        summary = "根据平台知识库：\n" + "\n".join(f"· {d['text']}" for d in top)
        return {"summary": summary, "data": data}
