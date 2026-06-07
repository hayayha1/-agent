"""稠密向量检索（走 VectorStore：Qdrant，降级 InMemory）。"""
from __future__ import annotations

from app.rag.embeddings import Embeddings
from app.rag.retrieval.types import Candidate
from app.rag.vector_store import VectorStore
from app.utils.logging import get_logger

logger = get_logger(__name__)


class DenseRetriever:
    def __init__(self, embeddings: Embeddings, store: VectorStore):
        self.embeddings = embeddings
        self.store = store

    def search(self, query: str, top_k: int, filters: dict | None = None) -> list[Candidate]:
        try:
            qvec = self.embeddings.embed(query)
            hits = self.store.search(qvec, top_k=top_k, filters=filters)
        except Exception as exc:  # noqa: BLE001 - 向量库异常时该路降级为空
            logger.warning("稠密检索失败，该路降级跳过：%s", exc)
            return []
        return [
            Candidate( 
                chunk_id=h.document.id,
                text=h.document.text,
                metadata=h.document.metadata,
                source="vector",
                score=h.score,
            )
            for h in hits
        ]   # 返回值是根据dense embedding检索到的有可能的docs，要根据三路检索，确定最终的docs
