"""阿里云通义（DashScope）真实语音引擎。

- DashScopeASR：基于 Paraformer 的语音识别（语音转文字）。
- DashScopeTTS：基于 CosyVoice 的语音合成（文字转语音）。

依赖可选包 `dashscope`，全部懒加载；调用失败抛出 ExternalServiceError 由上层处理。
与千问共用同一个 DASHSCOPE/OPENAI_API_KEY。
"""
from __future__ import annotations

import io
import os
import tempfile
import wave

from app.config import Settings
from app.utils.errors import ExternalServiceError
from app.utils.logging import get_logger
from app.voice.asr import ASREngine
from app.voice.tts import TTSEngine

logger = get_logger(__name__)

# 文件扩展名 -> Paraformer 接受的 format
_FORMAT_MAP = {
    "wav": "wav", "mp3": "mp3", "m4a": "aac", "aac": "aac",
    "amr": "amr", "opus": "opus", "webm": "opus", "flac": "wav", "pcm": "pcm",
}
# 当无法从音频头确定采样率时，依次尝试这些常见采样率
_FALLBACK_RATES = [16000, 22050, 24000, 44100, 48000]


class DashScopeASR(ASREngine):
    """通义 Paraformer 语音识别。"""

    def __init__(self, settings: Settings):
        self.api_key = settings.dashscope_api_key
        self.model = settings.asr_model or "paraformer-realtime-v2"

    def transcribe(self, audio_bytes: bytes, filename: str = "audio.wav") -> str:
        if not audio_bytes:
            raise ExternalServiceError("音频数据为空", status_code=400)
        try:
            import dashscope
            from dashscope.audio.asr import Recognition
        except ImportError as exc:  # pragma: no cover
            raise ExternalServiceError("未安装 dashscope 依赖，无法使用通义语音识别") from exc

        dashscope.api_key = self.api_key
        ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else "wav"
        fmt = _FORMAT_MAP.get(ext, "wav")

        # 写入临时文件（dashscope Recognition 接收文件路径）
        tmp = tempfile.NamedTemporaryFile(suffix=f".{ext}", delete=False)
        try:
            tmp.write(audio_bytes)
            tmp.close()
            for sr in self._candidate_rates(audio_bytes, fmt):
                rec = Recognition(model=self.model, format=fmt, sample_rate=sr, callback=None)
                result = rec.call(tmp.name)
                if result.status_code == 200:
                    sentences = result.get_sentence() or []
                    text = "".join(s.get("text", "") for s in sentences).strip()
                    if text:
                        logger.info("DashScope ASR 识别成功(sr=%d): %s", sr, text)
                        return text
            raise ExternalServiceError("未识别到有效语音内容，请上传清晰的 wav/mp3 音频")
        except ExternalServiceError:
            raise
        except Exception as exc:  # pragma: no cover - 外部网络
            logger.exception("DashScope ASR 调用失败")
            raise ExternalServiceError(f"语音识别失败: {exc}") from exc
        finally:
            try:
                os.unlink(tmp.name)
            except OSError:
                pass

    @staticmethod
    def _candidate_rates(audio_bytes: bytes, fmt: str) -> list[int]:
        if fmt == "wav":
            try:
                with wave.open(io.BytesIO(audio_bytes)) as wf:
                    return [wf.getframerate()]
            except Exception:  # noqa: BLE001 - 非标准 wav，退回重试列表
                pass
        return _FALLBACK_RATES


class DashScopeTTS(TTSEngine):
    """通义 CosyVoice 语音合成。"""

    def __init__(self, settings: Settings):
        self.api_key = settings.dashscope_api_key
        self.model = settings.tts_model or "cosyvoice-v2"
        self.voice = settings.tts_voice or "longxiaochun_v2"

    def synthesize(self, text: str) -> tuple[bytes, str]:
        if not text:
            raise ExternalServiceError("待合成文本为空", status_code=400)
        try:
            import dashscope  # noqa: F401
            from dashscope.audio.tts_v2 import SpeechSynthesizer
        except ImportError as exc:  # pragma: no cover
            raise ExternalServiceError("未安装 dashscope 依赖，无法使用通义语音合成") from exc

        dashscope.api_key = self.api_key
        try:
            synthesizer = SpeechSynthesizer(model=self.model, voice=self.voice)
            audio = synthesizer.call(text)
        except Exception as exc:  # pragma: no cover
            logger.exception("DashScope TTS 调用失败")
            raise ExternalServiceError(f"语音合成失败: {exc}") from exc
        if not audio:
            raise ExternalServiceError("语音合成返回空音频")
        logger.info("DashScope TTS 合成成功，%d 字节", len(audio))
        return audio, "audio/mpeg"
