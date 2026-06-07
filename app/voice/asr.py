"""ASR 语音转文字。

- OpenAIASR：调用 Whisper 接口（需 API Key）。
- MockASR：离线占位实现，返回示例转写文本，保证语音链路可端到端演示与测试。
"""
from __future__ import annotations

import io
from abc import ABC, abstractmethod

from app.config import Settings
from app.utils.errors import ExternalServiceError
from app.utils.logging import get_logger

logger = get_logger(__name__)


class ASREngine(ABC):
    @abstractmethod
    def transcribe(self, audio_bytes: bytes, filename: str = "audio.wav") -> str:
        ...


class MockASR(ASREngine):
    """离线占位 ASR。无法真正识别音频，返回示例文本用于联调与测试。"""

    DEFAULT_TRANSCRIPT = "星空漫游者现在的市场价格是多少"

    def transcribe(self, audio_bytes: bytes, filename: str = "audio.wav") -> str:
        if not audio_bytes:
            raise ExternalServiceError("音频数据为空", status_code=400)
        logger.info("MockASR 接收到 %d 字节音频(%s)，返回示例转写", len(audio_bytes), filename)
        return self.DEFAULT_TRANSCRIPT


class OpenAIASR(ASREngine):
    def __init__(self, settings: Settings):
        from openai import OpenAI

        self.client = OpenAI(api_key=settings.openai_api_key, base_url=settings.openai_base_url)
        self.model = settings.asr_model

    def transcribe(self, audio_bytes: bytes, filename: str = "audio.wav") -> str:
        try:
            buf = io.BytesIO(audio_bytes)
            buf.name = filename
            resp = self.client.audio.transcriptions.create(model=self.model, file=buf)
            return resp.text
        except Exception as exc:  # pragma: no cover
            logger.exception("OpenAI ASR 调用失败")
            raise ExternalServiceError(f"语音识别失败: {exc}") from exc


def build_asr(settings: Settings) -> ASREngine:
    if settings.use_dashscope_asr:
        from app.voice.dashscope_engine import DashScopeASR

        logger.info("使用通义 DashScope ASR：%s", settings.asr_model)
        return DashScopeASR(settings)
    if settings.use_openai_asr:
        logger.info("使用 OpenAI ASR：%s", settings.asr_model)
        return OpenAIASR(settings)
    logger.info("使用离线 MockASR")
    return MockASR()
