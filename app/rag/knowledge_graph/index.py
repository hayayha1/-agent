"""图谱索引构建：文档 → 三元组抽取 → 写入 graph_store（接口骨架，可用）。"""
from __future__ import annotations

import asyncio
from typing import Any

from app.rag.knowledge_graph.extractor import TripletExtractor
from app.rag.knowledge_graph.graph_store import BaseGraphStore
from app.utils.logging import get_logger

logger = get_logger(__name__)


class GraphIndex:
    def __init__(self, graph_store: BaseGraphStore, extractor: TripletExtractor):
        self.graph_store = graph_store
        self.extractor = extractor

    async def build_from_documents(self, documents: list[Any], tenant_id: str = "default") -> int:
        """对一批文档抽取三元组并写入租户子图，返回新增三元组数。"""
        total = 0
        for doc in documents:
            text = getattr(doc, "text", None) or (doc.get("text") if isinstance(doc, dict) else "")
            triplets = await self.extractor.extract(text, tenant_id)
            if triplets:
                self.graph_store.add_triplets(tenant_id, triplets)
                total += len(triplets)
        if total:
            logger.info("图谱索引完成：tenant=%s 新增三元组=%d", tenant_id, total)
        return total

    def build_from_documents_sync(self, documents: list[Any], tenant_id: str = "default") -> int:
        return asyncio.run(self.build_from_documents(documents, tenant_id))
