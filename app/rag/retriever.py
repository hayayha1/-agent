"""RAG 检索器：将 Embedding 与向量库组合，提供 ingest 与 retrieve。"""
from __future__ import annotations

from app.rag.embeddings import Embeddings
from app.rag.vector_store import Document, ScoredDocument, VectorStore
from app.utils.logging import get_logger

logger = get_logger(__name__)


class Retriever:
    def __init__(self, embeddings: Embeddings, store: VectorStore):
        self.embeddings = embeddings
        self.store = store

    def ingest(self, documents: list[Document]) -> None:
        """将文档向量化并写入向量库。"""
        if not documents:
            return
        vectors = self.embeddings.embed_batch([d.text for d in documents])
        self.store.add(documents, vectors)
        logger.info("已向知识库写入 %d 条文档，当前共 %d 条", len(documents), self.store.count())

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        min_score: float = 0.0,
        tenant_id: str | None = None,
        user_id: str | None = None,
        filters: dict | None = None,
    ) -> list[ScoredDocument]:
        """检索与 query 最相关的文档块。

        新增的 tenant_id / user_id / filters 均为可选，默认 None 时行为与原先完全一致，
        因此 agent/tools/knowledge.py 等现有调用无需改动。
        细粒度权限过滤建议由 tenancy.filters 生成 filters 后传入。
        """
        if self.store.count() == 0:
            return []
        qvec = self.embeddings.embed(query)
        merged = dict(filters or {})
        if tenant_id is not None:
            merged["tenant_id"] = tenant_id
        results = self.store.search(qvec, top_k=top_k, filters=(merged or None))
        return [r for r in results if r.score >= min_score]
