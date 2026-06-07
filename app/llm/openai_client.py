"""基于 OpenAI 兼容接口的 LLM 客户端（懒加载 openai SDK）。

支持 Function Calling 与多模态视觉。仅在配置了 OPENAI_API_KEY 时实例化。
"""
from __future__ import annotations

import json
from typing import Any

from app.config import Settings
from app.llm.base import LLMClient, LLMResponse, ToolCall
from app.utils.errors import ExternalServiceError
from app.utils.logging import get_logger

logger = get_logger(__name__)


class OpenAIClient(LLMClient):
    def __init__(self, settings: Settings):
        try:
            from openai import OpenAI  # 懒加载，避免无该依赖时报错
        except ImportError as exc:  # pragma: no cover
            raise ExternalServiceError("未安装 openai 依赖，无法使用 OpenAI 客户端") from exc

        self.settings = settings
        self.client = OpenAI(api_key=settings.openai_api_key, base_url=settings.openai_base_url)
        self.model = settings.llm_model
        self.vision_model = settings.vision_model

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> LLMResponse:
        try:
            kwargs: dict[str, Any] = {"model": self.model, "messages": messages, "temperature": 0.3}
            if tools:
                kwargs["tools"] = tools
                kwargs["tool_choice"] = "auto"
            resp = self.client.chat.completions.create(**kwargs)
        except Exception as exc:  # pragma: no cover - 依赖外部网络
            logger.exception("OpenAI chat 调用失败")
            raise ExternalServiceError(f"LLM 调用失败: {exc}") from exc

        msg = resp.choices[0].message
        tool_calls: list[ToolCall] = []
        for tc in msg.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            tool_calls.append(ToolCall(id=tc.id, name=tc.function.name, arguments=args))
        return LLMResponse(content=msg.content, tool_calls=tool_calls)

    def vision(self, prompt: str, image_b64: str, mime: str = "image/png") -> str:
        try:
            resp = self.client.chat.completions.create(
                model=self.vision_model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:{mime};base64,{image_b64}"},
                            },
                        ],
                    }
                ],
                temperature=0.3,
            )
        except Exception as exc:  # pragma: no cover
            logger.exception("OpenAI vision 调用失败")
            raise ExternalServiceError(f"视觉模型调用失败: {exc}") from exc
        return resp.choices[0].message.content or ""
