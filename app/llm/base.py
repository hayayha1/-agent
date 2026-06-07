"""LLM 客户端抽象接口与数据结构。

通过统一接口屏蔽底层差异：真实 OpenAI 兼容接口 与 离线 Mock 实现可互换。
Agent 核心只依赖该抽象，从而保证可测试、可替换。
"""
from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolCall:
    """模型发起的一次工具调用请求。"""

    name: str
    arguments: dict[str, Any]
    id: str = field(default_factory=lambda: f"call_{uuid.uuid4().hex[:8]}")


@dataclass
class LLMResponse:
    """模型一次返回：要么是最终回答 content，要么是若干工具调用。"""

    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)

    @property
    def has_tool_calls(self) -> bool:
        return len(self.tool_calls) > 0


class LLMClient(ABC):
    """大模型客户端抽象。"""

    @abstractmethod
    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        """进行一次对话补全。

        Args:
            messages: OpenAI 风格消息列表（system/user/assistant/tool）。
            tools: Function Calling 工具 schema 列表，None 表示不启用工具。
        """

    @abstractmethod
    def vision(self, prompt: str, image_b64: str, mime: str = "image/png") -> str:
        """图像理解：根据 prompt 与图片返回文本回答。"""
