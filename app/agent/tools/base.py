"""工具基类、上下文与注册表（Function Calling 核心）。"""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from sqlalchemy.orm import Session

from app.config import Settings
from app.rag.retriever import Retriever
from app.utils.errors import ToolExecutionError
from app.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ToolContext:
    """工具执行上下文：注入数据库、当前用户、检索器与配置。"""

    db: Session
    settings: Settings
    retriever: Retriever
    user_id: int | None = None
    llm: Any | None = None  # 部分工具（如视觉）可能需要 LLM


class Tool(ABC):
    """工具抽象基类。"""

    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema

    @abstractmethod
    def run(self, ctx: ToolContext, **kwargs: Any) -> dict[str, Any]:
        """执行工具，返回 {"summary": str, "data": Any}。"""

    def schema(self) -> dict[str, Any]:
        """转换为 OpenAI Function Calling 工具 schema。"""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    """工具注册表：统一管理与调度。"""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def schemas(self) -> list[dict[str, Any]]:
        return [t.schema() for t in self._tools.values()]

    def execute(self, name: str, arguments: dict[str, Any], ctx: ToolContext) -> str:
        """执行工具并返回 JSON 字符串（供加入消息流）。"""
        tool = self._tools.get(name)
        if not tool:
            return json.dumps({"summary": f"未知工具: {name}", "data": None}, ensure_ascii=False)
        try:
            result = tool.run(ctx, **(arguments or {}))
        except ToolExecutionError:
            raise
        except Exception as exc:  # noqa: BLE001 - 工具内部异常需兜底，避免中断 Agent
            logger.exception("工具 %s 执行失败", name)
            result = {"summary": f"工具执行出错：{exc}", "data": None}
        return json.dumps(result, ensure_ascii=False, default=str)
