"""实体-关系-三元组抽取器（绑定租户标签）。

复用现有 LLM（千问）异步抽取；离线 Mock 或无 LLM 时诚实降级为空（不杜撰三元组）。
"""
from __future__ import annotations

import asyncio
import json
import re
from typing import Any

from app.rag.knowledge_graph.graph_store import Triplet
from app.utils.logging import get_logger

logger = get_logger(__name__)

_EXTRACT_SYSTEM = (
    "你是知识抽取器。请从给定文本中抽取“实体-关系-实体”三元组，覆盖关键事实。"
    '只输出 JSON 数组，每个元素形如 {"head":"实体A","relation":"关系","tail":"实体B"}，'
    "不要任何解释、前后缀或代码块标记。"
)


class TripletExtractor:
    def __init__(self, llm: Any | None):
        self.llm = llm

    async def extract(self, text: str, tenant_id: str = "default") -> list[Triplet]:
        """异步抽取（内部用线程池包装同步 LLM 调用，避免阻塞事件循环）。"""
        return await asyncio.to_thread(self.extract_sync, text, tenant_id)

    def extract_sync(self, text: str, tenant_id: str = "default") -> list[Triplet]:
        if not text or self.llm is None or getattr(self.llm, "is_mock", False):
            return self._rule_based(text)
        try:
            resp = self.llm.chat(
                [
                    {"role": "system", "content": _EXTRACT_SYSTEM},
                    {"role": "user", "content": text[:4000]},
                ],
                tools=None,
            )
            triplets = self._parse(resp.content)
            for t in triplets:
                t.props["tenant_id"] = tenant_id
            return triplets
        except Exception as exc:  # noqa: BLE001
            logger.warning("LLM 三元组抽取失败，降级为空：%s", exc)
            return self._rule_based(text)

    @staticmethod
    def _parse(content: str | None) -> list[Triplet]:
        if not content:
            return []
        match = re.search(r"\[.*\]", content, re.S)  # 容错：截取 JSON 数组
        raw = match.group(0) if match else content
        try:
            arr = json.loads(raw)
        except Exception:  # noqa: BLE001
            return []
        out: list[Triplet] = []
        for item in arr if isinstance(arr, list) else []:
            if isinstance(item, dict) and item.get("head") and item.get("tail"):
                out.append(
                    Triplet(
                        head=str(item["head"]).strip(),
                        relation=str(item.get("relation", "相关")).strip(),
                        tail=str(item["tail"]).strip(),
                    )
                )
        return out

    @staticmethod
    def _rule_based(text: str) -> list[Triplet]:
        # 诚实降级：无可靠 LLM 时不杜撰三元组，返回空（图谱路将自然退化）。
        return []
