"""Agent 核心：Function Calling 编排循环。

流程：
  system + 历史记忆 + 当前用户输入 -> LLM
    若返回工具调用 -> 执行工具 -> 把结果回填消息 -> 再次询问 LLM（循环）
    若返回最终回答 -> 结束
最终回答经内容安全过滤后写入记忆并返回。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy.orm import Session

from app.agent.memory import MemoryStore
from app.agent.prompts import SYSTEM_PROMPT
from app.agent.tools.base import ToolContext, ToolRegistry
from app.config import Settings
from app.llm.base import LLMClient
from app.rag.retriever import Retriever
from app.security import content_filter
from app.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ToolTraceItem:
    name: str
    arguments: dict[str, Any]
    result: dict[str, Any]


@dataclass
class AgentResult:
    session_id: str
    answer: str
    tool_trace: list[ToolTraceItem] = field(default_factory=list)


class Agent:
    """智能问答 Agent 编排器。"""

    def __init__(
        self,
        llm: LLMClient,
        registry: ToolRegistry,
        retriever: Retriever,
        memory_store: MemoryStore,
        settings: Settings,
    ):
        self.llm = llm
        self.registry = registry
        self.retriever = retriever
        self.memory_store = memory_store
        self.settings = settings

    def chat(
        self,
        session_id: str,
        user_text: str,
        db: Session,
        user_id: int | None = None,
    ) -> AgentResult:
        # 1) 输入内容安全校验
        content_filter.check_input(user_text)

        memory = self.memory_store.get(session_id)
        ctx = ToolContext(
            db=db,
            settings=self.settings,
            retriever=self.retriever,
            user_id=user_id,
            llm=self.llm,
        )

        messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages.extend(memory.to_messages())
        messages.append({"role": "user", "content": user_text})

        tool_schemas = self.registry.schemas()
        trace: list[ToolTraceItem] = []
        answer = ""

        for step in range(self.settings.max_tool_steps):
            response = self.llm.chat(messages, tools=tool_schemas)

            if response.has_tool_calls:
                # 记录 assistant 的工具调用消息（OpenAI 规范）
                messages.append(
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {"name": tc.name, "arguments": json.dumps(tc.arguments, ensure_ascii=False)},
                            }
                            for tc in response.tool_calls
                        ],
                    }
                )
                # 逐个执行工具，回填 tool 消息
                for tc in response.tool_calls:
                    logger.info("Agent 调用工具: %s args=%s", tc.name, tc.arguments)
                    result_json = self.registry.execute(tc.name, tc.arguments, ctx)
                    messages.append({"role": "tool", "tool_call_id": tc.id, "name": tc.name, "content": result_json})
                    try:
                        result_obj = json.loads(result_json)
                    except json.JSONDecodeError:
                        result_obj = {"summary": result_json, "data": None}
                    trace.append(ToolTraceItem(name=tc.name, arguments=tc.arguments, result=result_obj))
                continue

            # 无工具调用 -> 最终回答
            answer = response.content or ""
            break
        else:
            # 达到最大步数仍未给出最终回答，做一次兜底总结
            logger.warning("达到最大工具步数 %d，触发兜底回答", self.settings.max_tool_steps)
            answer = self._fallback_summary(trace)

        # 2) 输出内容安全过滤
        answer = content_filter.filter_output(answer)

        # 3) 写入记忆
        memory.add("user", user_text)
        memory.add("assistant", answer)

        return AgentResult(session_id=session_id, answer=answer, tool_trace=trace)

    @staticmethod
    def _fallback_summary(trace: list[ToolTraceItem]) -> str:
        summaries = [t.result.get("summary") for t in trace if t.result.get("summary")]
        if summaries:
            return "\n\n".join(summaries)
        return "抱歉，我暂时无法处理该请求，请稍后再试或换个问法。"
