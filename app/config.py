"""全局配置模块。

使用 pydantic-settings 从环境变量 / .env 加载配置。
所有外部依赖（LLM、ASR、TTS、OCR）均支持 "auto" 模式：
当未配置对应 API Key 时，自动降级到本地 Mock 实现，保证项目离线可运行、可测试。
"""
from __future__ import annotations

from functools import lru_cache
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ---------- 应用 ----------
    app_name: str = "数字藏品智能问答 Agent"
    environment: str = "development"
    debug: bool = True
    api_prefix: str = "/api/v1"

    # ---------- 数据库 ----------
    # 默认使用 SQLite（零依赖，开箱即用）；docker-compose 中切换为 PostgreSQL。
    database_url: str = "sqlite:///./rag_app.db"

    # ---------- 大模型 (LLM) ----------
    llm_provider: str = "auto"  # auto / openai / mock
    openai_api_key: Optional[str] = None
    openai_base_url: Optional[str] = None
    llm_model: str = "gpt-4o-mini"
    vision_model: str = "gpt-4o-mini"

    # ---------- 向量 / RAG ----------
    embedding_provider: str = "auto"  # auto / openai / local
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 256  # 本地降级 embedding 的维度
    rag_top_k: int = 4

    # ---------- 语音 ----------
    asr_provider: str = "auto"  # auto / openai / mock
    tts_provider: str = "auto"  # auto / openai / mock
    asr_model: str = "whisper-1"
    tts_model: str = "tts-1"
    tts_voice: str = "alloy"

    # ---------- 视觉 ----------
    ocr_provider: str = "auto"  # auto / openai / tesseract / mock

    # ---------- 第三方市场 API ----------
    market_api_base: str = "https://api.example-market.com"
    market_api_key: Optional[str] = None

    # ---------- 安全 ----------
    require_auth: bool = True
    demo_token: str = "demo-user-token"  # 演示用静态令牌，对应 seed 中的 demo 用户

    # ---------- Agent ----------
    max_tool_steps: int = 4  # 单轮最多工具调用步数，防止死循环
    memory_max_turns: int = 12  # 多轮记忆最多保留的对话轮数

    # ---------- 便捷判断 ----------
    @property
    def use_openai_llm(self) -> bool:
        return bool(self.openai_api_key) and self.llm_provider in ("auto", "openai")

    @property
    def use_openai_embedding(self) -> bool:
        return bool(self.openai_api_key) and self.embedding_provider in ("auto", "openai")

    @property
    def use_openai_asr(self) -> bool:
        return bool(self.openai_api_key) and self.asr_provider in ("auto", "openai")

    @property
    def use_openai_tts(self) -> bool:
        return bool(self.openai_api_key) and self.tts_provider in ("auto", "openai")

    # 阿里云通义（DashScope）语音：与千问共用同一个 API Key
    @property
    def dashscope_api_key(self) -> Optional[str]:
        return self.openai_api_key

    @property
    def use_dashscope_asr(self) -> bool:
        return bool(self.openai_api_key) and self.asr_provider == "dashscope"

    @property
    def use_dashscope_tts(self) -> bool:
        return bool(self.openai_api_key) and self.tts_provider == "dashscope"


@lru_cache
def get_settings() -> Settings:
    """获取全局单例配置。测试中可通过 get_settings.cache_clear() 重置。"""
    return Settings()
