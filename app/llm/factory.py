"""LLM 客户端工厂：根据配置选择真实或 Mock 实现。"""
from __future__ import annotations

from app.config import Settings
from app.llm.base import LLMClient
from app.llm.mock_client import MockLLMClient
from app.utils.logging import get_logger

logger = get_logger(__name__)


def build_llm_client(settings: Settings) -> LLMClient:
    if settings.use_openai_llm:
        from app.llm.openai_client import OpenAIClient

        logger.info("使用 OpenAI LLM 客户端，模型=%s", settings.llm_model)
        return OpenAIClient(settings)
    logger.info("使用离线 Mock LLM 客户端（未配置 OPENAI_API_KEY）")
    return MockLLMClient()
