"""聊天相关请求/响应模型。"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(..., description="用户输入的文本", min_length=1, max_length=2000)
    session_id: str | None = Field(default=None, description="会话 ID，留空则新建会话")


class ToolTraceModel(BaseModel):
    name: str
    arguments: dict[str, Any]
    summary: str | None = None


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    tool_trace: list[ToolTraceModel] = Field(default_factory=list)


class HistoryMessage(BaseModel):
    role: str
    content: str


class HistoryResponse(BaseModel):
    session_id: str
    messages: list[HistoryMessage]
