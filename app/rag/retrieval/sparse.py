"""稀疏检索路：优先 Qdrant 原生 SPLADE 混合检索，缺失时回退本地 BM25。

设计目标：在 RetrievalPipeline 中替换原 BM25Retriever，使「稀疏路」在
生产（Qdrant + SPLADE）下走服务端学习型稀疏检索，离线/降级下仍由 BM25 兜底，
对外仍产出一路 Candidate，RRF 三路融合（vector / sparse / graph）保持不变。
"""
from __future__ import annotations

from app.rag.retrieval.bm25 import BM25Retriever
from app.rag.retrieval.types import Candidate
from app.rag.sparse import SparseEncoder
from app.rag.vector_store import VectorStore
from app.utils.logging import get_logger

logger = get_logger(__name__)


class SparseRetriever:
    def __init__(self, store: VectorStore, sparse_encoder: SparseEncoder | None = None):
        self.store = store
        self.encoder = sparse_encoder
        self.bm25 = BM25Retriever(store)  # 离线 / 降级回退路

    def _can_splade(self) -> bool:
        return self.encoder is not None and bool(getattr(self.store, "supports_sparse", lambda: False)())

    def search(self, query: str, top_k: int, filters: dict | None = None) -> list[Candidate]:
        if self._can_splade():
            try:
                indices, values = self.encoder.encode_query(query)
                hits = self.store.sparse_search(indices, values, top_k=top_k, filters=filters)
                if hits:
                    return [
                        Candidate(
                            chunk_id=h.document.id,
                            text=h.document.text,
                            metadata=h.document.metadata,
                            source="splade",
                            score=h.score,
                        )
                        for h in hits
                    ]
            except Exception as exc:  # noqa: BLE001 - SPLADE 异常时回退 BM25，不拖垮该路
                logger.warning("SPLADE 稀疏检索失败，回退 BM25：%s", exc)
        return self.bm25.search(query, top_k, filters)
