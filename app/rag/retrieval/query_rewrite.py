"""Standalone Query 改写：把多轮历史 + 当前提问，重写为一个逻辑独立的查询。

复用现有 LLM 客户端（千问）。离线 Mock 或无 LLM 时直接返回原问题（降级）。
"""
from __future__ import annotations

from typing import Any

from app.rag.config import RagSettings
from app.utils.logging import get_logger

logger = get_logger(__name__)

_REWRITE_SYSTEM = (
    "你是查询改写器。请根据历史对话，把用户最新的问题改写成一个独立、完整、"
    "可脱离上下文单独检索的查询语句（消解指代词，如“它/这个/第几个”）。"
    "只输出改写后的查询本身，不要任何解释或前缀。"
)


def _turn_field(turn: Any, field: str) -> str:
    if isinstance(turn, dict):
        return turn.get(field, "") or ""
    return getattr(turn, field, "") or ""


class QueryRewriter:
    def __init__(self, llm: Any | None, rag_settings: RagSettings):
        self.llm = llm
        self.rs = rag_settings

    def rewrite(self, question: str, history: list[Any] | None) -> str:
        # 无历史 / 关闭 / 无 LLM / 离线 Mock → 不改写，直接用原问题
        if not self.rs.query_rewrite_enabled or not history or self.llm is None:
            return question
        if getattr(self.llm, "is_mock", False):
            return question
        try:
            messages = [{"role": "system", "content": _REWRITE_SYSTEM}]
            for turn in history[-6:]:  # 仅取最近若干轮，控制 token
                messages.append({"role": _turn_field(turn, "role"), "content": _turn_field(turn, "content")})
            messages.append({"role": "user", "content": f"请将这个问题改写为独立查询：{question}"})
            resp = self.llm.chat(messages, tools=None)
            rewritten = (resp.content or "").strip()  # 返回值rewritten是去掉首尾空白字符的字符串
            return rewritten or question
        except Exception as exc:  # noqa: BLE001
            logger.warning("Query 改写失败，使用原问题：%s", exc)
            return question
