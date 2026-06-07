"""Milvus 向量库适配器（骨架）。

懒加载 pymilvus；连接失败由 build_vector_store 工厂捕获并降级。
仅实现核心 add/search/count，生产可按需扩展分区与标量过滤。
"""
from __future__ import annotations

from typing import Any

import numpy as np

from app.rag.vector_store import Document, ScoredDocument, VectorStore
from app.utils.logging import get_logger

logger = get_logger(__name__)


class MilvusVectorStore(VectorStore):  # pragma: no cover - 需要 Milvus 环境
    def __init__(self, uri: str, collection: str, dim: int):
        from pymilvus import MilvusClient

        self.client = MilvusClient(uri=uri)
        self.collection = collection
        self.dim = dim
        if not self.client.has_collection(collection):
            self.client.create_collection(collection_name=collection, dimension=dim, metric_type="COSINE")
            logger.info("Milvus 集合已创建：%s (dim=%d)", collection, dim)

    def add(self, documents: list[Document], vectors: list[np.ndarray]) -> None:
        rows = [
            {
                "id": abs(hash(doc.id)) % (10**18),
                "vector": list(map(float, vec)),
                "chunk_id": doc.id,
                "text": doc.text,
                "metadata": doc.metadata,
            }
            for doc, vec in zip(documents, vectors)
        ]
        if rows:
            self.client.insert(collection_name=self.collection, data=rows)

    def search(self, query_vector: np.ndarray, top_k: int = 4, filters: dict[str, Any] | None = None) -> list[ScoredDocument]:
        res = self.client.search(
            collection_name=self.collection,
            data=[list(map(float, query_vector))],
            limit=top_k,
            output_fields=["chunk_id", "text", "metadata"],
        )
        out: list[ScoredDocument] = []
        for hit in (res[0] if res else []):
            ent = hit.get("entity", {})
            out.append(
                ScoredDocument(
                    Document(id=ent.get("chunk_id", ""), text=ent.get("text", ""), metadata=ent.get("metadata", {})),
                    score=float(hit.get("distance", 0.0)),
                )
            )
        return out

    def count(self) -> int:
        try:
            stats = self.client.get_collection_stats(self.collection)
            return int(stats.get("row_count", 0))
        except Exception:  # noqa: BLE001
            return 0
