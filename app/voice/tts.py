"""TTS 文字转语音。

- OpenAITTS：调用 TTS 接口生成 mp3（需 API Key）。
- MockTTS：离线生成合法的 WAV 音频（按文本长度生成静音/正弦波），保证返回真实可播放字节流。
"""
from __future__ import annotations

import io
import struct
import wave
from abc import ABC, abstractmethod

import numpy as np

from app.config import Settings
from app.utils.errors import ExternalServiceError
from app.utils.logging import get_logger

logger = get_logger(__name__)


class TTSEngine(ABC):
    @abstractmethod
    def synthesize(self, text: str) -> tuple[bytes, str]:
        """返回 (音频字节, MIME 类型)。"""


class MockTTS(TTSEngine):
    """离线 TTS：根据文本长度生成一段正弦波 WAV，作为可播放的占位音频。"""

    SAMPLE_RATE = 16000

    def synthesize(self, text: str) -> tuple[bytes, str]:
        if not text:
            raise ExternalServiceError("待合成文本为空", status_code=400)
        # 时长与文本长度相关（每字约 0.12 秒），上限 6 秒。
        duration = min(max(len(text) * 0.12, 0.5), 6.0)
        n = int(self.SAMPLE_RATE * duration)
        t = np.linspace(0, duration, n, endpoint=False)
        # 440Hz 正弦波，幅度较低，作为提示音占位。
        wave_data = (0.2 * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.SAMPLE_RATE)
            wf.writeframes(b"".join(struct.pack("<h", s) for s in wave_data))
        logger.info("MockTTS 生成 %.2f 秒 WAV（文本长度 %d）", duration, len(text))
        return buf.getvalue(), "audio/wav"


class OpenAITTS(TTSEngine):
    def __init__(self, settings: Settings):
        from openai import OpenAI

        self.client = OpenAI(api_key=settings.openai_api_key, base_url=settings.openai_base_url)
        self.model = settings.tts_model
        self.voice = settings.tts_voice

    def synthesize(self, text: str) -> tuple[bytes, str]:
        try:
            resp = self.client.audio.speech.create(model=self.model, voice=self.voice, input=text)
            return resp.read(), "audio/mpeg"
        except Exception as exc:  # pragma: no cover
            logger.exception("OpenAI TTS 调用失败")
            raise ExternalServiceError(f"语音合成失败: {exc}") from exc


def build_tts(settings: Settings) -> TTSEngine:
    if settings.use_dashscope_tts:
        from app.voice.dashscope_engine import DashScopeTTS

        logger.info("使用通义 DashScope TTS：%s", settings.tts_model)
        return DashScopeTTS(settings)
    if settings.use_openai_tts:
        logger.info("使用 OpenAI TTS：%s", settings.tts_model)
        return OpenAITTS(settings)
    logger.info("使用离线 MockTTS")
    return MockTTS()
