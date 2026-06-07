"""Qdrant 向量库适配器（默认生产后端）。

支持两种模式：
- 纯稠密（默认 / 未传 sparse_encoder）：单一未命名向量，行为与历史一致。
- 稠密 + SPLADE 稀疏混合（传入 sparse_encoder）：同一集合内存命名稠密向量
  与命名 SPLADE 稀疏向量，稠密走 search，稀疏走 sparse_search，二者在
  RetrievalPipeline 中经 RRF 融合（连同图谱共三路）。

懒加载 qdrant_client；连接失败由 build_vector_store 工厂捕获并降级 InMemory。
SPLADE 稀疏向量在 add() 内部就地编码，因此 ingestion / bootstrap 等入库调用无需改动。
"""
from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from app.rag.vector_store import Document, ScoredDocument, VectorStore, match_filters
from app.utils.logging import get_logger

logger = get_logger(__name__)


def _stable_id(text_id: str) -> int:
    return int(hashlib.md5(text_id.encode("utf-8")).hexdigest()[:15], 16)


class QdrantVectorStore(VectorStore):
    def __init__(
        self,
        url: str,
        collection: str,
        dim: int,
        sparse_encoder: Any | None = None,
        dense_name: str = "dense",
        sparse_name: str = "splade",
    ):
        from qdrant_client import QdrantClient
        from qdrant_client.http import models as qm

        self._qm = qm
        self.client = QdrantClient(url=url, timeout=5.0)
        self.collection = collection
        self.dim = dim
        self.sparse_encoder = sparse_encoder
        self.hybrid = sparse_encoder is not None  # 是否启用 SPLADE 混合
        self.dense_name = dense_name
        self.sparse_name = sparse_name
        self._ensure_collection()

    # ---------- 集合管理 ----------
    def _has_sparse_config(self) -> bool:
        try:
            info = self.client.get_collection(self.collection)
            sparse = getattr(info.config.params, "sparse_vectors", None)
            return bool(sparse) and self.sparse_name in sparse
        except Exception:  # noqa: BLE001 - 无法确认时不破坏既有集合
            return True

    def _ensure_collection(self) -> None:
        existing = {c.name for c in self.client.get_collections().collections}
        if self.collection in existing:
            # 混合模式但旧集合无稀疏字段 → 重建以启用 SPLADE（种子知识每次启动会重新灌入）
            if self.hybrid and not self._has_sparse_config():
                logger.warning("集合 %s 缺少稀疏向量配置，重建以启用 SPLADE 混合检索", self.collection)
                self.client.delete_collection(self.collection)
            else:
                return

        qm = self._qm
        if self.hybrid:
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config={self.dense_name: qm.VectorParams(size=self.dim, distance=qm.Distance.COSINE)},
                sparse_vectors_config={self.sparse_name: qm.SparseVectorParams(index=qm.SparseIndexParams())},
            )
            logger.info("Qdrant 混合集合已创建：%s (dense=%d + sparse=%s)", self.collection, self.dim, self.sparse_name)
        else:
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=qm.VectorParams(size=self.dim, distance=qm.Distance.COSINE),
            )
            logger.info("Qdrant 集合已创建：%s (dim=%d)", self.collection, self.dim)

    # ---------- 写入 ----------
    def add(self, documents: list[Document], vectors: list[np.ndarray]) -> None:
        if not documents:
            return
        qm = self._qm
        sparse_vecs = None
        if self.hybrid:
            try:
                sparse_vecs = self.sparse_encoder.encode_documents([d.text for d in documents])
            except Exception as exc:  # noqa: BLE001 - 稀疏编码失败则仅写稠密，稀疏路回退 BM25
                logger.warning("SPLADE 文档编码失败，仅写入稠密向量：%s", exc)
                sparse_vecs = None

        points = []
        for i, (doc, vec) in enumerate(zip(documents, vectors)):
            payload = {"chunk_id": doc.id, "text": doc.text, "metadata": doc.metadata}
            if self.hybrid:
                named: dict[str, Any] = {self.dense_name: list(map(float, vec))}
                if sparse_vecs is not None:
                    idx, val = sparse_vecs[i]
                    named[self.sparse_name] = qm.SparseVector(indices=idx, values=val)
                vector: Any = named
            else:
                vector = list(map(float, vec))
            points.append(qm.PointStruct(id=_stable_id(doc.id), vector=vector, payload=payload))

        if points:
            self.client.upsert(collection_name=self.collection, points=points)

    # ---------- 稠密检索 ----------
    def search(self, query_vector: np.ndarray, top_k: int = 4, filters: dict[str, Any] | None = None) -> list[ScoredDocument]:
        qm = self._qm
        if self.hybrid:
            query: Any = qm.NamedVector(name=self.dense_name, vector=list(map(float, query_vector)))
        else:
            query = list(map(float, query_vector))
        results = self.client.search(
            collection_name=self.collection,
            query_vector=query,
            limit=top_k,
            query_filter=self._build_filter(filters),
        )
        return self._to_scored(results)

    # ---------- SPLADE 稀疏检索 ----------
    def supports_sparse(self) -> bool:
        return self.hybrid

    def sparse_search(
        self,
        indices: list[int],
        values: list[float],
        top_k: int = 4,
        filters: dict[str, Any] | None = None,
    ) -> list[ScoredDocument]:
        if not self.hybrid:
            return []
        qm = self._qm
        results = self.client.search(
            collection_name=self.collection,
            query_vector=qm.NamedSparseVector(
                name=self.sparse_name,
                vector=qm.SparseVector(indices=indices, values=values),
            ),
            limit=top_k,
            query_filter=self._build_filter(filters),
        )
        return self._to_scored(results)

    # ---------- 公共辅助 ----------
    @staticmethod
    def _to_scored(results) -> list[ScoredDocument]:
        out: list[ScoredDocument] = []
        for r in results:
            payload = r.payload or {}
            out.append(
                ScoredDocument(
                    Document(
                        id=payload.get("chunk_id", str(r.id)),
                        text=payload.get("text", ""),
                        metadata=payload.get("metadata", {}),
                    ),
                    score=float(r.score),
                )
            )
        return out

    def _build_filter(self, filters: dict[str, Any] | None):
        if not filters:
            return None
        conds = [
            self._qm.FieldCondition(key=f"metadata.{k}", match=self._qm.MatchValue(value=v))
            for k, v in filters.items()
            if not isinstance(v, (list, tuple, set))
        ]
        return self._qm.Filter(must=conds) if conds else None

    def count(self) -> int:
        return int(self.client.count(collection_name=self.collection).count)

    def all_documents(self, filters: dict[str, Any] | None = None) -> list[Document]:
        # 全量 scroll 仅适合小库（供 BM25 回退）；大库应接独立倒排索引或用 SPLADE。
        docs: list[Document] = []
        offset = None
        while True:
            records, offset = self.client.scroll(
                collection_name=self.collection, limit=256, offset=offset, with_payload=True
            )
            for rec in records:
                payload = rec.payload or {}
                docs.append(
                    Document(
                        id=payload.get("chunk_id", str(rec.id)),
                        text=payload.get("text", ""),
                        metadata=payload.get("metadata", {}),
                    )
                )
            if offset is None:
                break
        return [d for d in docs if match_filters(d.metadata, filters)] if filters else docs
