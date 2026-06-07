"""语音相关请求/响应模型。"""
from __future__ import annotations

from pydantic import BaseModel, Field

from app.schemas.chat import ToolTraceModel


class ASRResponse(BaseModel):
    text: str = Field(..., description="语音识别得到的文本")


class TTSRequest(BaseModel):
    text: str = Field(..., description="待合成语音的文本", min_length=1, max_length=2000)


class VoiceChatResponse(BaseModel):
    session_id: str
    transcript: str = Field(..., description="语音识别文本")
    answer: str = Field(..., description="Agent 回答文本")
    tool_trace: list[ToolTraceModel] = Field(default_factory=list)
